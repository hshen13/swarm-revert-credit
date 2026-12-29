"""Amendment 28 notes and paired teacher-forced token scores."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory
from time import monotonic

from .engine import Request
from .ours_a12 import resident_engine
from .ours_a13 import QWEN, TOKEN_FIELDS
from .ours_a17 import alias_request_batches
from .ours_a19_train import REFERENCE_PLAN, UPDATES, stage_d, task_groups
from .ours_v3 import read, reference_request, reference_result, source
from .runtime import ROOT, guarded, write_json
from .scoring import ANSWER_LINE
from .smoke import qualified_engine

OUT = ROOT / "results/a28"
NOTE_FILE = OUT / "T0/notes.json"
AMENDMENT = ROOT / "amend/AMENDMENT_28_teacher_on_the_whiteboard.md"
NOTE_LIMIT = 8192
NOTE_BATCH = 10
NOTE_HEADER = "Notes from a solver who read every document:\n"
NOTE_FOOTER = "\nEnd of notes.\n\n"
USER_HEADER = "<|im_start|>user\n"


def schedule():
    ids = [task for step in range(1, UPDATES + 1)
           for task in task_groups(stage_d.task_ids(step, "F"), step, 4)]
    assert len(ids) == len(set(ids)) == 128
    return ids


def note_request(item, settings):
    request = reference_request(QWEN, "long_thinking", item, settings)
    assert request.thinking and request.cap == NOTE_LIMIT
    return replace(request, adapter=False)


def note_result(item, call):
    result = reference_result("long_thinking", item, call)
    cut = call["finish"] == "length" or call["completion_tokens"] >= NOTE_LIMIT
    note = None
    if not cut and result["em"]:
        text = call["text"]
        answer_part = text.rsplit("</think>", 1)[-1]
        answer_line = list(ANSWER_LINE.finditer(answer_part))[-1]
        note = text[:len(text) - len(answer_part) + answer_line.end()]
    return {**result, "cut": cut, "note": note}


def generate_notes():
    if NOTE_FILE.is_file():
        return
    items = stage_d.train_items(schedule())
    plan = read(REFERENCE_PLAN)
    started = monotonic()
    engine = resident_engine(QWEN)
    rows = []
    try:
        for offset in range(0, len(items), NOTE_BATCH):
            block = items[offset:offset + NOTE_BATCH]
            folder = NOTE_FILE.parent / "notes"
            pending = [item for item in block if not (folder / f"{item.id}.json").is_file()]
            calls = engine.generate([note_request(item, plan) for item in pending])
            for item, call in zip(pending, calls, strict=True):
                write_json(folder / f"{item.id}.json", note_result(item, call))
            rows.extend(read(folder / f"{item.id}.json") for item in block)
    finally:
        engine.close()
    counts = [row["call"]["completion_tokens"] for row in rows]
    write_json(NOTE_FILE, {"rows": rows, "kept_share": mean(row["note"] is not None for row in rows),
                          "cut_share": mean(row["cut"] for row in rows), "mean_completion_tokens": mean(counts),
                          "median_completion_tokens": median(counts), "gpu_seconds": monotonic() - started,
                          "load_seconds": engine.load_seconds, "inference_stack": engine.stack,
                          "gpu_call_seconds": sum(row["call"]["gpu_seconds"] for row in rows),
                          **{key: sum(row["call"][key] for row in rows) for key in TOKEN_FIELDS},
                          "schedule_source": source(stage_d.PLAN), "settings": source(REFERENCE_PLAN)})


def kept_notes():
    return {row["problem"]: row["note"] for row in read(NOTE_FILE)["rows"] if row["note"] is not None}


def insert_note(tokenizer, original_ids, note):
    original = tokenizer.decode(original_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    before, header, user_and_rest = original.partition(USER_HEADER)
    if not header:
        raise ValueError("The recorded Qwen seat has no user turn")
    return tokenizer.encode(before + header + NOTE_HEADER + note + NOTE_FOOTER + user_and_rest,
                            add_special_tokens=False)


def score_requests(tokenizer, pairs):
    for index, pair in enumerate(pairs):
        prompt, completion = pair["prompt_ids"], pair["completion_ids"]
        teacher_prompt = insert_note(tokenizer, prompt, pair["note"])
        for label, ids in (("old", prompt), ("teacher", teacher_prompt)):
            # a′ is the seeded initial adapter, whose LoRA B tensors are zero.
            # Its effective policy is the base, also BL-1GRPO's start policy.
            yield Request(problem=str(index), episode=str(index), action=label, text="", seed=index,
                          cap=1, adapter=label == "old", temperature=1.0, input_ids=ids + completion,
                          prompt_score_tokens=len(completion), prompt_score_tokenwise=True)


def score_in_engine(engine, pairs):
    scores = {}
    for requests in alias_request_batches(engine, score_requests(engine.tokenizer, pairs)):
        for result in engine.generate(requests):
            fields = (*TOKEN_FIELDS, "prompt_suffix_log_likelihood", "prompt_suffix_logprobs",
                      "gpu_seconds", "wall_seconds")
            scores.setdefault(result["problem"], {})[result["action"]] = {
                key: result[key] for key in fields}
    return [scores[str(index)] for index in range(len(pairs))]


def score_worker(inputs, output):
    data = read(inputs)
    engine = qualified_engine(QWEN, prefix_cache=False, max_context=40960, memory=0.45,
                              enable_lora=True, adapter_path=data["adapter"],
                              enforce_eager=True, async_scheduling=False, logprobs_mode="raw_logprobs")
    try:
        scores = score_in_engine(engine, data["pairs"])
        write_json(output, {"scores": scores, "inference_stack": engine.stack, "load_seconds": engine.load_seconds})
    finally:
        engine.close()


def score_pairs(pairs, export, folder):
    if not pairs:
        return {"scores": [], "gpu_seconds": 0., "wall_seconds": 0., **dict.fromkeys(TOKEN_FIELDS, 0)}
    started = monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temporary:
        inputs, output = (Path(temporary) / name for name in ("inputs.json", "output.json"))
        write_json(inputs, {"adapter": str(export) if export else None, "pairs": pairs})
        run([executable, "-u", "-m", "swarm.ours_a28_teacher", "score", str(inputs), str(output)], check=True)
        result = read(output)
    elapsed = monotonic() - started
    accounting = {key: sum(call[key] for pair in result["scores"] for call in pair.values()) for key in TOKEN_FIELDS}
    return {**result, **accounting, "gpu_seconds": elapsed, "wall_seconds": elapsed}


def token_log_ratios(pair):
    return tuple(teacher - old for teacher, old in zip(pair["teacher"]["prompt_suffix_logprobs"],
                                                       pair["old"]["prompt_suffix_logprobs"], strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("notes", "score"))
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    if args.action == "notes":
        generate_notes()
    else:
        score_worker(*args.paths)


if __name__ == "__main__":
    guarded(main)
