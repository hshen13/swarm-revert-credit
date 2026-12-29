"""A60 isolated teacher-forced scoring for final answer aliases."""

import argparse
from math import exp, isfinite, log
from pathlib import Path
from subprocess import STDOUT, run
from sys import executable
from tempfile import TemporaryDirectory
from time import monotonic

from .engine import Request
from .ours_a17 import alias_request_batches
from .ours_v3 import read
from .runtime import guarded, write_json
from .smoke import qualified_engine
from .tasks import stable_seed


CHECK_BOARDS = 20
TOLERANCE = 1e-3
TOKEN_FIELDS = ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")


def logsumexp(values):
    largest = max(values)
    if largest == float("-inf"):
        return largest
    return largest + log(sum(exp(value - largest) for value in values))


def agreement(reference, replayed):
    deltas = [abs(logsumexp(first) - logsumexp(second))
              for first, second in zip(reference, replayed, strict=True)]
    if len(deltas) != CHECK_BOARDS or not all(isfinite(delta) for delta in deltas):
        raise ValueError("A60 requires 20 finite paired board log-likelihood differences")
    return {"boards": len(deltas), "limit": TOLERANCE, "max_abs_board_logp": max(deltas),
            "passed": max(deltas) <= TOLERANCE}


def score_in_engine(engine, boards, offset, checkpoint=None, split_batch=None, split_parts=2):
    def requests():
        for board, aliases in enumerate(boards, offset):
            for index, alias in enumerate(aliases):
                suffix = alias["completion_ids"]
                yield Request(problem=str(board), episode=str(board), action=f"alias:{index}", text="",
                              seed=stable_seed("A60", board, index), cap=1, temperature=0.0,
                              input_ids=alias["prompt_ids"] + suffix,
                              prompt_score_tokens=len(suffix))

    def calls():
        fields = (*TOKEN_FIELDS, "gpu_seconds", "wall_seconds", "prompt_suffix_log_likelihood")
        for index, batch in enumerate(alias_request_batches(engine, requests())):
            saved = checkpoint / f"batch_{index}.json" if checkpoint is not None else None
            result = read(saved) if saved is not None and saved.is_file() else []
            if saved is not None and not saved.is_file():
                write_json(saved, result)
            pending = batch[len(result):]
            if pending:
                parts = 1
                if index == split_batch:
                    parts = max(1, min(split_parts, len(pending) // 2))
                    print(f"A60 retrying scoring batch {index} in {parts} submissions for "
                          f"{len(pending)} remaining aliases", flush=True)
                for part in range(parts):
                    start = part * len(pending) // parts
                    stop = (part + 1) * len(pending) // parts
                    result.extend({field: call[field] for field in fields}
                                  for call in engine.generate(pending[start:stop]))
                    if saved is not None:
                        write_json(saved, result)
            yield from result

    scored = calls()
    return [[next(scored) for _ in aliases] for aliases in boards]


def worker(base, adapter, inputs, reference, output, resume_batches=False, split_batch=None, split_parts=2,
           memory=0.45, split_reference=False):
    boards = read(inputs)
    engine = qualified_engine(base, prefix_cache=False, max_context=40960, memory=memory,
                              enable_lora=True, adapter_path=str(adapter) if adapter else None,
                              enforce_eager=True, async_scheduling=False, logprobs_mode="raw_logprobs")
    try:
        metadata = {"inference_stack": engine.stack, "load_seconds": engine.load_seconds}
        reference_batches = None
        if resume_batches:
            reference_batches = reference.parent / "reference_batches"
            reference_batches.mkdir(exist_ok=True)
            loads = reference.parent / "load_seconds.json"
            if loads.is_file():
                metadata["load_seconds"] += read(loads)
            write_json(loads, metadata["load_seconds"])
        if resume_batches and reference.is_file():
            saved = read(reference)
            assert saved["inference_stack"] == engine.stack
            checked = saved["calls"]
        else:
            checked = score_in_engine(engine, boards[:CHECK_BOARDS], 0, checkpoint=reference_batches,
                                      split_batch=split_batch if split_reference else None, split_parts=split_parts)
        write_json(reference, {"calls": checked, **metadata})
        remaining = score_in_engine(engine, boards[CHECK_BOARDS:], CHECK_BOARDS,
                                    checkpoint=output.parent if resume_batches else None,
                                    split_batch=None if split_reference else split_batch, split_parts=split_parts)
        write_json(output, {"calls": checked + remaining, **metadata})
    finally:
        engine.close()


def summarize(calls):
    return {field: sum(call[field] for board in calls for call in board) for field in TOKEN_FIELDS}


def log_scores(calls):
    return [[call["prompt_suffix_log_likelihood"] for call in board] for board in calls]


def score(base, adapter, boards, dest, training_forward, *, resume_batches=False, memory=0.45):
    """Use training-side scores only after a same-adapter comparison on 20 boards."""
    started = monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    crosscheck = None
    resumed_batches = 0
    split_batch = None
    split_parts = 2
    split_reference = False
    with TemporaryDirectory(dir=dest) as tmp:
        scratch = Path(tmp)
        inputs, reference, output = (scratch / name for name in ("inputs.json", "reference.json", "scores.json"))
        write_json(inputs, boards)
        command = [executable, "-u", "-m", "swarm.alias_scoring"]
        if resume_batches:
            command.append("--resume-batches")
        if memory != 0.45:
            command.extend(["--memory", str(memory)])
        command.extend([base, str(adapter or ""), str(inputs), str(reference), str(output)])
        for attempt in range(5 if resume_batches else 1):
            retry = ["--split-batch", str(split_batch), "--split-parts", str(split_parts)] if split_batch is not None else []
            if split_reference:
                retry.append("--split-reference")
            with (scratch / "scorer.log").open("w+") as log_file:
                process = run(command + retry, stdout=log_file, stderr=STDOUT, check=False)
                log_file.seek(0)
                log_text = log_file.read()
            error_text = log_text.lower()
            illegal_access = "illegal memory access" in error_text
            retryable = (illegal_access or "cuda error: an illegal instruction" in error_text
                         or "cublas_status_execution_failed" in error_text)
            if attempt == 4 or not resume_batches or process.returncode == 0 or not retryable:
                break
            retry_reference = not reference.is_file()
            checkpoint = scratch / "reference_batches" if retry_reference else scratch
            resumed_batches = max((int(path.stem.removeprefix("batch_"))
                                   for path in checkpoint.glob("batch_*.json")), default=0)
            split_parts = 2 * split_parts if (split_reference, split_batch) == (retry_reference, resumed_batches) else 2
            split_reference = retry_reference
            split_batch = resumed_batches
            print(log_text, flush=True)
            phase = "reference" if split_reference else "remaining"
            print(f"A60 restarting eager vLLM at {phase} batch {split_batch}", flush=True)
        if process.returncode == 0:
            method = "eager_vllm"
            result = read(output)
            scores = log_scores(result["calls"])
            accounting = summarize(result["calls"])
        else:
            print(log_text, flush=True)
            if not illegal_access:
                raise RuntimeError(f"A60 alias scorer exited with code {process.returncode}")
            if not reference.is_file():
                write_json(dest / "alias_scoring_failure.json", {"path": "eager_vllm", "paired_boards": 0,
                                                                "reason": "CUDA illegal memory access before reference"})
                raise RuntimeError("A60 fallback requires 20 completed eager vLLM reference boards")
            method = "training_forward"
            result = read(reference)
            expected = log_scores(result["calls"])
            replayed = training_forward(boards[:CHECK_BOARDS])
            crosscheck = {**agreement(expected, replayed), "eager_vllm": expected, "training_forward": replayed}
            write_json(dest / "alias_crosscheck.json", crosscheck)
            if not crosscheck["passed"]:
                raise RuntimeError(f'A60 fallback max board log-probability difference '
                                   f'{crosscheck["max_abs_board_logp"]:.6g} exceeds {TOLERANCE:g}')
            scores = replayed + training_forward(boards[CHECK_BOARDS:])
            accounting = summarize(result["calls"])
            accounting["prompt_tokens"] += sum(len(call["prompt_ids"]) for board in boards for call in board)
            accounting["completion_tokens"] += sum(len(call["completion_ids"]) for board in boards for call in board)
    elapsed = monotonic() - started
    return {"log_scores": scores, "score_paths": [method] * len(boards), **accounting,
            "gpu_seconds": elapsed, "wall_seconds": elapsed, "load_seconds": result["load_seconds"],
            "eager_vllm_resumed_batches": resumed_batches,
            "eager_vllm_retry_batch": split_batch,
            "scorer_stack": result["inference_stack"], "eager_vllm_calls": result["calls"],
            "crosscheck": {key: crosscheck[key] for key in ("boards", "limit", "max_abs_board_logp", "passed")}
            if crosscheck else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("adapter")
    parser.add_argument("inputs", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume-batches", action="store_true")
    parser.add_argument("--split-batch", type=int)
    parser.add_argument("--split-parts", type=int, default=2)
    parser.add_argument("--split-reference", action="store_true")
    parser.add_argument("--memory", type=float, default=0.45)
    args = parser.parse_args()
    worker(args.base, args.adapter, args.inputs, args.reference, args.output,
           args.resume_batches, args.split_batch, args.split_parts, args.memory, args.split_reference)


if __name__ == "__main__":
    guarded(main)
