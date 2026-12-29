"""Measure A22 decode time at fixed widths and prefix lengths."""
import argparse
from itertools import islice
from time import monotonic

from .engine import Request
from .episodes import body, final_instruction
from .runtime import MODELS, ROOT, SEED, guarded, prompt_ids, write_json
from .smoke import qualified_engine
from .speed_smoke import warm
from .tasks import ARXIVMATH_TRAINING, load_problems, stable_seed

OUT = ROOT / "results/width"
WIDTHS = (1, 2, 4, 8, 16, 32, 64)
LENGTHS = (2000, 8000)
TOKENS = 256
WORKER = "swarm.width_decode.WidthWorker"


class WidthWorker:
    def width_memory(self, reset):
        import torch

        if reset:
            torch.cuda.reset_peak_memory_stats()
        return torch.cuda.max_memory_allocated()


def shared_prefix(engine, length):
    prompts = []
    for dataset in ("musique", ARXIVMATH_TRAINING):
        for problem in islice(load_problems(dataset, "dev"), 16):
            task = problem.policy_input()
            ids = prompt_ids(engine.tokenizer, body(task, all_evidence=True) + final_instruction(task))
            prompts.append((problem.id, ids))
    prefix = []
    sources = []
    for qa, math in zip(prompts[:16], prompts[16:], strict=True):
        for problem, ids in (math, qa):
            used = ids[:length - len(prefix)]
            if used:
                prefix.extend(used)
                sources.append({"problem": problem, "tokens": len(used)})
        if len(prefix) == length:
            return prefix, sources
    raise ValueError(f"Development prompts supply only {len(prefix)} of {length} prefix tokens")


def repeat_cell(engine, prefix, width, repeat, mode):
    if mode == "E4":
        assert engine.reset_cache()
    key = f"width:{len(prefix)}:{width}:{repeat}"
    requests = [
        Request(key, key, f"sample:{idx}", "", stable_seed(SEED, engine.key, key, idx),
                TOKENS, input_ids=prefix, min_tokens=TOKENS)
        for idx in range(width)
    ]
    engine.llm.collective_rpc("width_memory", args=(True,))
    rows = engine.generate(requests)
    peak, = engine.llm.collective_rpc("width_memory", args=(False,))
    first = min(row["first_token_time"] for row in rows)
    last = max(row["last_token_time"] for row in rows)
    start = min(row["start"] for row in rows)
    seconds = last - first
    assert all(row["completion_tokens"] == TOKENS for row in rows)
    return {"wall_seconds": max(row["end"] for row in rows) - start,
            "decode_seconds": seconds, "prefill_seconds": max(0, first - start),
            "seconds_per_step": seconds / (TOKENS - 1), "tokens_per_second": width * (TOKENS - 1) / seconds,
            "peak_gpu_bytes": peak, "preemptions": sum(row["preemptions"] for row in rows),
            "calls": [{key: row[key] for key in ("seed", "prompt_tokens", "cached_prompt_tokens", "completion_tokens",
                                                   "first_token_time", "last_token_time", "preemptions", "temperature",
                                                   "wall_seconds", "gpu_seconds")} for row in rows]}


def probe(model, mode, seconds):
    from torch import OutOfMemoryError

    deadline = monotonic() + seconds
    directory = OUT / "decode" / model / mode
    engine = qualified_engine(model, prefix_cache=mode == "E4", max_context=8320,
                              max_num_seqs=64, record_token_timing=True, worker_extension_cls=WORKER)
    try:
        warm(engine, model, mode == "E4")
        prefixes = {length: shared_prefix(engine, length) for length in LENGTHS}
        write_json(directory / "load.json", {"load_seconds": engine.load_seconds, "inference_stack": engine.stack})
        for width in WIDTHS:
            for length in LENGTHS:
                prefix, sources = prefixes[length]
                for repeat in range(3):
                    path = directory / f"l{length}_b{width}_r{repeat}.json"
                    if path.is_file():
                        continue
                    if monotonic() >= deadline:
                        return
                    try:
                        row = repeat_cell(engine, prefix, width, repeat, mode)
                    except OutOfMemoryError:
                        write_json(path, {"model": model, "engine": mode, "prefix_tokens": length,
                                          "width": width, "repeat": repeat, "sources": sources,
                                          "inference_stack": engine.stack, "failure": "out of memory"})
                        return
                    write_json(path, {"model": model, "engine": mode, "prefix_tokens": length, "width": width,
                                      "repeat": repeat, "sources": sources, "inference_stack": engine.stack, **row})
                    print(path.relative_to(ROOT), row["decode_seconds"], row["preemptions"], flush=True)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("engine", choices=("E1", "E4"))
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    probe(args.model, args.engine, args.seconds)


if __name__ == "__main__":
    guarded(main)
