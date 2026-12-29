"""Run the Amendment 25 H300 and wave-1 readouts with the Stage D evaluator."""

import argparse
from os import getloadavg
from random import Random
from shutil import rmtree
from statistics import mean, median
from subprocess import run

from . import ours_a19_train as a19
from .ours_a12 import resident_engine, select_adapter
from .ours_a13 import QWEN, TOKEN_FIELDS, evaluate_rows, row_file
from .ours_a16 import PROCESSOR
from .ours_a22_report import woken_holder_classes
from .ours_a25_cpu import MANIFEST, OUT, SEED, h300
from .ours_a42 import qwen_serving_adapter
from .ours_a68 import BASE, BLOCK_SIZE, PROBE_TOKENS, SINGLE, checkpoints, first_batch_timing, probe_request
from .ours_v3 import compact, read, reference_request, reference_result, source
from .ours_v4_stage_a import VALUE_A6_PLAN, annotations, hop_fact
from .runtime import ROOT, guarded, write_json

CHECKPOINTS = {BASE: 0, "S": 8, "BL-CCPO": 8, "BL-SHARP": 4, "BL-MAGRPO-8": 8, SINGLE: 8}
WAVE1 = (BASE, "S", "BL-CCPO", "BL-SHARP")
REFERENCES = {"direct": "no_thinking", "default-thinking": "default", "long-thinking": "long_thinking"}


def plan(part):
    path = OUT / part / "plan.json"
    if not path.exists():
        found = {entry["label"]: entry for entry in checkpoints()}
        labels = tuple(CHECKPOINTS) if part == "E1" else WAVE1
        entries = [found[label] for label in labels]
        for entry in entries:
            assert entry["step"] == CHECKPOINTS[entry["label"]] and "evaluation" in entry
        if part == "E1":
            entries.extend({"label": label, "reference": mode, "step": 0, "adapter": None}
                           for label, mode in REFERENCES.items())
            Random(SEED).shuffle(entries)
        write_json(path, {"checkpoints": entries, "h300": source(MANIFEST),
                          "order_seed": SEED if part == "E1" else None, "block_size": BLOCK_SIZE,
                          "bootstrap_seed": SEED, "bootstrap_resamples": 10_000,
                          "reference_settings": source(a19.REFERENCE_PLAN)})
    return read(path)


def reference_settings(base):
    return read(VALUE_A6_PLAN if base == "qwen38" else a19.REFERENCE_PLAN)


def reference_rows(engine, entry, items, folder, after_block, *, base=QWEN, benchmark=a19.stage_d.MUSIQUE,
                   request_builder=None):
    settings = reference_settings(base)
    mode = entry.get("reference")
    assert engine.reset_cache()
    for offset in range(0, len(items), BLOCK_SIZE):
        block = items[offset:offset + BLOCK_SIZE]
        missing = [item for item in block if not row_file(folder, item).is_file()]
        if entry["label"] == SINGLE or entry.get("single_agent"):
            rows = [a19.one_agent_batch(engine, [(item, 0, {"replay": False})], 1)[0] for item in missing]
        else:
            requests = ([request_builder(item) for item in missing] if request_builder is not None else
                        [reference_request(base, mode, item, settings, benchmark=benchmark) for item in missing])
            calls = engine.generate(requests, sequential=mode != "long_thinking") if requests else []
            rows = [reference_result(mode, item, call) for item, call in zip(missing, calls, strict=True)]
            for row, call in zip(rows, calls, strict=True):
                row["seconds"] = call["sequence_end"] - call["start"]
        for item, row in zip(missing, rows, strict=True):
            write_json(row_file(folder, item), row)
        after_block(offset + len(block), block)


def summarize(engine, entry, items, folder, *, full_folder=None, base=QWEN, benchmark=a19.stage_d.MUSIQUE,
              request_builder=None):
    probe = probe_request(engine)

    def after_block(last, block):
        path = folder / f"block_{(last - 1) // BLOCK_SIZE + 1:03}.json"
        if path.is_file():
            return
        sample, = engine.generate([probe])
        assert sample["completion_tokens"] == PROBE_TOKENS
        gpu = run(["nvidia-smi", "-q", "-d", "CLOCK,POWER,TEMPERATURE,PERFORMANCE"],
                  capture_output=True, text=True, timeout=5, check=True).stdout
        write_json(path, {"tasks": [item.id for item in block], "probe": compact(sample),
                          "probe_decode_seconds_per_step": sample["decode_seconds"] / (PROBE_TOKENS - 1),
                          "host_load_average": getloadavg(), "gpu_telemetry": gpu})

    swarm = entry["label"] != SINGLE and not entry.get("single_agent") and "reference" not in entry
    wave1_only = full_folder is not None
    if swarm:
        final_seeds = ({item.id: read(row_file(full_folder, item))["waves"][-1]["answerer"]["seed"]
                        for item in items} if wave1_only else None)
        evaluate_rows(engine, folder, items, benchmark=benchmark, train_answerer=entry["step"] > 0, triggered_relay=True,
                      wave1_only=wave1_only, block_size=BLOCK_SIZE, after_block=after_block, final_seeds=final_seeds)
    else:
        reference_rows(engine, entry, items, folder, after_block, base=base, benchmark=benchmark,
                       request_builder=request_builder)
    rows = [read(row_file(folder, item)) for item in items]
    has_hops = swarm and benchmark == a19.stage_d.MUSIQUE
    gold = dict(annotations({item.id for item in items})) if has_hops else {}
    classes = woken_holder_classes(rows, items, gold) if has_hops and not wave1_only else None
    task_rows = {}
    for index, row in enumerate(rows):
        block = index // BLOCK_SIZE + 1
        calls = a19.stage_d.all_calls(row)
        task_rows[row["problem"]] = {"em": row["em"], "f1": row["f1"], "seconds": row["seconds"],
                                     "parsable": row["parsable"], "block": block,
                                     "cut_calls": sum(call["finish"] == "length" for call in calls),
                                     "calls": len(calls),
                                     "last_hop": any(hop_fact(card, gold[row["problem"]][-1])
                                                     for card in row["waves"][-1]["board"]) if has_hops else None,
                                     **{key: sum(call[key] for call in calls) for key in TOKEN_FIELDS}}
    ttfts, steps = zip(*(first_batch_timing(row) for row in rows), strict=True)
    blocks = sorted(folder.glob("block_*.json"))
    write_json(folder / "a25_summary.json", {"checkpoint": entry, "tasks": task_rows,
               "mean_seconds": mean(row["seconds"] for row in rows), "median_seconds": median(row["seconds"] for row in rows),
               "mean_first_batch_ttft": mean(ttfts),
               "median_first_batch_seconds_per_step": median(step for step in steps if step is not None),
               "load_seconds": engine.load_seconds, "inference_stack": engine.stack, "woken_holder_classes": classes,
               "wave1_only": wave1_only, "serial_tasks": entry.get("reference") != "long_thinking",
               "probe_seconds_per_step": [read(path)["probe_decode_seconds_per_step"] for path in blocks],
               "inputs": [source(row_file(folder, item)) for item in items] + [source(path) for path in blocks]})


def evaluate_checkpoint(entry, folder, runs, *, stack_source=None, base=QWEN, benchmark=a19.stage_d.MUSIQUE,
                        memory=None, request_builder=None):
    expected = read(ROOT / stack_source["path"])["inference_stack"] if stack_source else None
    if all((folder / split / "a25_summary.json").is_file() for split in runs):
        return
    adapter = ROOT / entry["adapter"] if entry["adapter"] else None
    remove_export = adapter and not (adapter / "vllm/adapter_model.safetensors").is_file()
    options = {"async_scheduling": False, "logits_processors": [PROCESSOR]} if adapter else {}
    engine = resident_engine(base, memory=memory, **options)
    export = None
    try:
        if expected is not None and engine.stack != expected:
            raise ValueError(f"Engine stack differs from the recorded evaluation for {entry['label']}")
        if adapter:
            export = qwen_serving_adapter(adapter)
            select_adapter(engine, export, entry["step"])
            write_json(folder / "adapter.json", [source(adapter / name) for name in
                       ("adapter_config.json", "adapter_model.safetensors")])
        for split, (tasks, full) in runs.items():
            dest = folder / split
            if not (dest / "a25_summary.json").is_file():
                summarize(engine, entry, tasks, dest, full_folder=full, base=base, benchmark=benchmark,
                          request_builder=request_builder)
            print(f"{folder.name} {entry['label']} {split}: {len(tasks)} questions saved", flush=True)
    finally:
        engine.close()
        if export and remove_export:
            rmtree(export, ignore_errors=True)


def cell(part, index):
    entry = plan(part)["checkpoints"][index - 1]
    items = h300()
    if entry.get("reference") == "long_thinking":
        items = items[:100]
    runs = {"H300": (items, None)}
    if part == "E2":
        full_index = next(i for i, saved in enumerate(plan("E1")["checkpoints"], 1)
                          if saved["label"] == entry["label"])
        runs = {"dev50": (a19.stage_d.problems(), (ROOT / entry["evaluation"]["path"]).parent),
                "H300": (items, OUT / "E1" / f"checkpoint_{full_index:02}/H300")}
    evaluate_checkpoint(entry, OUT / part / f"checkpoint_{index:02}", runs,
                        stack_source=entry.get("evaluation"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("E1", "E2"))
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    if args.index is None:
        for index, entry in enumerate(plan(args.part)["checkpoints"], 1):
            print(index, entry["label"])
    else:
        cell(args.part, args.index)


if __name__ == "__main__":
    guarded(main)
