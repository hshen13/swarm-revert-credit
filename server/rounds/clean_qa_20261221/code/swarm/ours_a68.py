"""Re-time Stage D checkpoints in one GPU session under ruling A68."""

import argparse
from os import getloadavg
from random import Random
from shutil import rmtree
from statistics import mean, median
from subprocess import run

from . import ours_a19_train as a19, ours_a22 as a22, ours_a24 as a24
from .engine import Request
from .ours_a12 import resident_engine, select_adapter
from .ours_a13 import QWEN, row_file
from .ours_a13_relay import run_item
from .ours_a15 import OUT as A15_OUT
from .ours_a16 import PROCESSOR
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import compact, read, source
from .runtime import ROOT, SEED, guarded, write_json
from .tasks import stable_seed

OUT = ROOT / "results/a68"
JOB = "timing_a68"
CAP = 1800
BLOCK_SIZE = 10
PROBE_TOKENS = 128
ORDER_SEED = stable_seed(SEED, "A68 checkpoint order")
BASE = "D0′ (a′)"
SINGLE = "BL-1GRPO"


def checkpoint(label, folder, adapters=None, steps=()):
    for step in sorted(steps, reverse=True) if adapters is not None else (0,):
        evaluation = folder / f"evaluation_{step}/ungated" if adapters else folder
        if (summary := evaluation / "summary.json").is_file():
            adapter = adapters / f"update_{step}" if adapters else None
            if adapter and not all((adapter / name).is_file()
                                   for name in ("adapter_model.safetensors", "adapter_config.json")):
                return {"label": label, "step": step, "unavailable": "Saved adapter unavailable"}
            return {"label": label, "step": step, "evaluation": source(summary),
                    "adapter": str(adapter.relative_to(ROOT)) if adapter else None}
    return {"label": label, "step": None, "unavailable": "No completed ungated evaluation"}


def checkpoints():
    entries = [checkpoint(BASE, A15_OUT / QWEN / "D0/a")]
    entries.extend(checkpoint(arm, a22.OUT / arm, a22.ADAPTERS / arm, (8,)) for arm in a22.ARMS)
    entries.extend(checkpoint(arm, a24.OUT / arm, a24.ADAPTERS / arm, a19.EVALUATIONS) for arm in a24.ARMS)
    Random(ORDER_SEED).shuffle(entries)
    return entries


def plan():
    if not all((ROOT / "queue" / f"train_a24_{arm}.done").is_file() for arm in a24.ARMS):
        raise RuntimeError("Amendment 24 must close before timing checkpoints are selected")
    path = OUT / "plan.json"
    if not path.is_file():
        write_json(path, {"order_seed": ORDER_SEED, "hold_cap_seconds": CAP, "block_size": BLOCK_SIZE,
                          "checkpoints": checkpoints()})
    for index, entry in enumerate(read(path)["checkpoints"], 1):
        if "evaluation" in entry:
            print(index)


def task_calls(row):
    if "call" in row:
        return [row["call"]]
    return [write["call"] for write in row["waves"][0]["readers"]]


def first_batch_timing(row):
    calls = task_calls(row)
    ttft = mean(call["first_token_time"] - call["start"] for call in calls)
    tokens = max(call["completion_tokens"] for call in calls)
    span = max(call["end"] for call in calls) - min(call["start"] for call in calls)
    return ttft, span / tokens if tokens else None


def check_seeds(recorded, measured):
    def settings(call):
        return tuple(call[key] for key in ("action", "seed", "cap", "thinking", "temperature"))

    if list(map(settings, task_calls(recorded))) != list(map(settings, task_calls(measured))):
        raise ValueError(f"First-batch request settings differ for {measured['problem']}")
    for old, new in zip(task_calls(recorded), task_calls(measured), strict=True):
        if old["prompt_tokens"] != new["prompt_tokens"] or old.get("prompt_ids") != new.get("prompt_ids"):
            raise ValueError(f"First-batch prompt differs for {measured['problem']} {new['action']}")
    if "waves" in recorded:
        old = {call["action"]: settings(call) for call in a19.stage_d.all_calls(recorded)}
        for call in a19.stage_d.all_calls(measured):
            if call["action"] in old and old[call["action"]] != settings(call):
                raise ValueError(f"Saved request settings differ for {measured['problem']} {call['action']}")


def probe_request(engine):
    text = "Continue this sequence of positive integers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
    prefix = engine.tokenizer.encode("A fixed context for measuring decode speed. " * 180,
                                     add_special_tokens=False)
    suffix = engine.tokenizer.encode(text, add_special_tokens=False)
    ids = prefix[:1024 - len(suffix)] + suffix
    assert len(ids) == 1024
    return Request("A68-probe", "A68-probe", "decode", text, stable_seed(SEED, "A68 probe"),
                   PROBE_TOKENS, adapter=False, input_ids=ids, min_tokens=PROBE_TOKENS, temperature=0.0)


def collect_block(engine, entry, items, recorded_folder, output_folder, probe):
    rows, changed = [], []
    single = entry["label"] == SINGLE
    for item in items:
        recorded = read(row_file(recorded_folder, item))
        if single:
            row, = a19.one_agent_batch(engine, [(item, 0, {"replay": False})], 1)
        else:
            row = run_item(engine, item, a19.stage_d.WIDTH, record_ids=entry["step"] == 0,
                           train_answerer=entry["step"] > 0, triggered_relay=True)
        check_seeds(recorded, row)
        if recorded["answer"] != row["answer"]:
            changed.append(item.id)
        write_json(row_file(output_folder, item), row)
        rows.append(row)
    sample, = engine.generate([probe])
    assert sample["completion_tokens"] == PROBE_TOKENS
    gpu = run(["nvidia-smi", "-q", "-d", "CLOCK,POWER,TEMPERATURE,PERFORMANCE"],
              capture_output=True, text=True, timeout=5, check=True).stdout
    block = {"tasks": [row["problem"] for row in rows], "changed_answers": changed,
             "probe": compact(sample), "probe_decode_seconds_per_step": sample["decode_seconds"] / (PROBE_TOKENS - 1),
             "host_load_average": getloadavg(), "gpu_telemetry": gpu}
    return rows, block


def cell(index):
    folder = OUT / f"checkpoint_{index:02}"
    path = folder / "summary.json"
    if path.is_file():
        return
    entry = read(OUT / "plan.json")["checkpoints"][index - 1]
    original = ROOT / entry["evaluation"]["path"]
    expected = read(original)
    recorded_folder = original.parent
    items = a19.stage_d.problems()
    assert len(items) == expected["tasks"] == 50
    if entry["label"] == SINGLE:
        assert source(a19.REFERENCE_PLAN) == expected["reference_settings"]
    adapter = ROOT / entry["adapter"] if entry["adapter"] else None
    adapter_sources = [source(adapter / name) for name in ("adapter_config.json", "adapter_model.safetensors")] if adapter else []
    remove_export = adapter and not (adapter / "vllm/adapter_model.safetensors").is_file()
    options = {"async_scheduling": False, "logits_processors": [PROCESSOR]} if adapter else {}
    engine = resident_engine(QWEN, **options)
    export = None
    try:
        if engine.stack != expected["inference_stack"]:
            raise ValueError(f"Engine stack differs from the recorded evaluation for {entry['label']}")
        if adapter:
            export = qwen_serving_adapter(adapter)
            select_adapter(engine, export, entry["step"])
        assert engine.reset_cache()
        rows, blocks = [], []
        probe = probe_request(engine)
        for offset in range(0, len(items), BLOCK_SIZE):
            block_rows, block = collect_block(engine, entry, items[offset:offset + BLOCK_SIZE], recorded_folder, folder, probe)
            write_json(folder / f"block_{offset // BLOCK_SIZE + 1}.json", block)
            rows.extend(block_rows)
            blocks.append(block)
        ttfts, steps = zip(*(first_batch_timing(row) for row in rows), strict=True)
        changed = [problem for block in blocks for problem in block["changed_answers"]]
        calls = [call for row in rows for call in a19.stage_d.all_calls(row)]
        write_json(path, {"checkpoint": entry, "tasks": len(rows), "load_seconds": engine.load_seconds,
                          "inference_stack": engine.stack, "mean_task_seconds": mean(row["seconds"] for row in rows),
                          "median_task_seconds": median(row["seconds"] for row in rows),
                          "mean_first_batch_ttft": mean(ttfts),
                          "median_first_batch_seconds_per_step": median(step for step in steps if step is not None),
                          "response_cut_share": mean(call["finish"] == "length" for call in calls),
                          "unparsable_share": mean(not row["parsable"] for row in rows),
                          "answers_changed": len(changed), "changed_problem_ids": changed,
                          "recorded_accuracy": expected["accuracy"], "adapter_sources": adapter_sources,
                          "task_timing": {row["problem"]: {"seconds": row["seconds"], "block": i // BLOCK_SIZE + 1}
                                          for i, row in enumerate(rows)},
                          "probe_seconds_per_step": [block["probe_decode_seconds_per_step"] for block in blocks]})
        print(f"{entry['label']} update {entry['step']}: {len(rows)} tasks, {len(changed)} answers changed", flush=True)
    finally:
        engine.close()
        if export and remove_export:
            rmtree(export, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.index is None:
        plan()
    else:
        cell(args.index)


if __name__ == "__main__":
    guarded(main)
