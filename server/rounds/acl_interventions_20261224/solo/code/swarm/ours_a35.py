"""Re-evaluate the registered one-agent references with a 4,096-token cap."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from random import Random
from types import SimpleNamespace

from . import ours_a25_eval as e1
from . import ours_v4_train as stage_d
from .engine import Engine
from .ours_a13 import QWEN, row_file
from .ours_a25_train import hold_seconds
from .ours_v3 import read, reference_request, source
from .ours_v4_stage_a import VALUE_A6_PLAN
from .runtime import ROOT, guarded, snapshot, write_json

OUT = ROOT / "results/a35"
AMENDMENT = ROOT / "amend/AMENDMENT_35_reference_cap_4096.md"
CHECK = OUT / "request_check.json"
CAP = 4096
GPU_CAP = 10 * 3600
SEED = 20261207
SPLITS = ("dev50", "H300")
LABELS = {"direct-4096": "direct", "default-4096": "default-thinking", "S u8": "S"}
BLOCKS = {1: (QWEN, stage_d.MUSIQUE), 2: (QWEN, stage_d.HOTPOT), 3: ("qwen38", stage_d.MUSIQUE)}
E1_INDEX = {"direct": 5, "default-thinking": 6, "S": 8}


def folder(block, label):
    return OUT / f"block_{block}" / LABELS[label]


def items_for(benchmark):
    return dict(zip(SPLITS, (stage_d.problems(benchmark), stage_d.heldout_problems(benchmark)), strict=True))


def saved_folder(block, label, split):
    old_label = LABELS[label]
    if block != 1:
        return ROOT / f"results/a33/X{block + 1}/evaluation" / old_label / split
    if split == "H300":
        return e1.OUT / "E1" / f"checkpoint_{E1_INDEX[old_label]:02}" / split
    if old_label == "S":
        return ROOT / "results/train_a22/qwen35_9b/S/evaluation_8/ungated"
    return None


def request_pair(base, benchmark, mode, item, old_settings, new_settings):
    old = reference_request(base, mode, item, old_settings, benchmark=benchmark)
    new = reference_request(base, mode, item, new_settings, benchmark=benchmark)
    if old.cap >= CAP or new != replace(old, cap=CAP):
        raise ValueError(f"{base}/{benchmark}/{mode}/{item.id}: request differs beyond the cap")
    return old, new


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_call(request, tokens, call, tag):
    expected = {"action": request.action, "seed": request.seed, "cap": request.cap,
                "thinking": request.thinking, "temperature": 0.7 if request.temperature is None else request.temperature,
                "prompt_tokens": len(tokens)}
    for key, value in expected.items():
        if call[key] != value:
            raise ValueError(f"{tag}: saved call differs in {key}: {call[key]} != {value}")
    if "prompt_ids" in call and call["prompt_ids"] != tokens:
        raise ValueError(f"{tag}: saved token IDs differ")


def settings_pair(base):
    old = e1.reference_settings(base)
    new = deepcopy(old)
    settings = new["reference_settings"][base]
    settings["no_thinking_cap"] = CAP
    settings["default_cap"] = CAP
    return old, new


def stage():
    from transformers import AutoTokenizer

    rng = Random(SEED)
    blocks, results, estimates = {}, {}, []
    tokenizer = {}
    for block, (base, benchmark) in BLOCKS.items():
        if base not in tokenizer:
            tokenizer[base] = AutoTokenizer.from_pretrained(snapshot(base), local_files_only=True)
        engine = SimpleNamespace(tokenizer=tokenizer[base])
        old_settings, new_settings = settings_pair(base)
        order = list(LABELS)
        rng.shuffle(order)
        splits = items_for(benchmark)
        expected_stack = {}
        results[block] = {}
        for label in order:
            saved = saved_folder(block, label, "H300") / "a25_summary.json"
            summary = read(saved)
            entry = summary["checkpoint"]
            if entry["label"] != LABELS[label] or list(summary["tasks"]) != [item.id for item in splits["H300"]]:
                raise ValueError(f"Saved evaluation order differs for block {block}, {label}")
            expected_stack[label] = source(saved)
            estimated_seconds = summary["load_seconds"] + 350 * summary["mean_seconds"]
            if label != "S u8":
                mode = entry["reference"]
                results[block][label] = {}
                for split, items in splits.items():
                    previous = saved_folder(block, label, split)
                    if previous is not None:
                        saved_split = read(previous / "a25_summary.json")
                        if (list(saved_split["tasks"]) != [item.id for item in items]
                                or saved_split["inference_stack"] != summary["inference_stack"]
                                or not saved_split["serial_tasks"]):
                            raise ValueError(f"Saved request order or engine stack differs for {block}/{label}/{split}")
                    rows = []
                    for item in items:
                        old, new = request_pair(base, benchmark, mode, item, old_settings, new_settings)
                        old_ids, new_ids = (Engine.input_ids(engine, request) for request in (old, new))
                        if old_ids != new_ids:
                            raise ValueError(f"{item.id}: tokenized prompt differs")
                        row = {"problem": item.id, "old_request_sha256": digest(asdict(old)),
                               "new_request_sha256": digest(asdict(new)), "prompt_sha256": digest(old_ids),
                               "old_cap": old.cap, "new_cap": new.cap}
                        if previous is not None:
                            path = row_file(previous, item)
                            call = read(path)["call"]
                            check_call(old, old_ids, call, f"{block}/{label}/{split}/{item.id}")
                            row["saved"] = source(path)
                            if call["finish"] == "length":
                                estimated_seconds += call["decode_seconds"] * (CAP - old.cap) / old.cap
                        rows.append(row)
                    results[block][label][split] = rows
            estimates.append({"block": block, "row": label, "padded_seconds": 1.2 * estimated_seconds})
        blocks[block] = {"base": base, "benchmark": benchmark, "order": order, "saved_summaries": expected_stack,
                         "splits": {key: [item.id for item in items] for key, items in splits.items()}}
    plan = {"amendment": source(AMENDMENT), "order_seed": SEED, "cap": CAP, "gpu_cap_seconds": GPU_CAP,
            "blocks": blocks, "estimates": estimates,
            "estimate_method": "Scale saved H300 mean task time to 350 tasks and add engine load time. "
                               "For saved cut calls, project decode time through token 4096, then pad by 20%."}
    check = {"passed": True, "rows": results, "reference_settings": [source(e1.a19.REFERENCE_PLAN),
                                                                     source(VALUE_A6_PLAN)],
             "method": "Render both requests with the original tokenizer and compare all fields except cap. "
                       "Match surviving call fields and prompt lengths to the saved rows where available."}
    if CHECK.exists() and read(CHECK) != json.loads(json.dumps(check)):
        raise ValueError("The saved A35 request check differs from the current inputs")
    write_json(CHECK, check)
    write_json(OUT / "plan.json", {**plan, "request_check": source(CHECK)})
    print(f"Checked {sum(len(rows) for block in results.values() for splits in block.values() for rows in splits.values())} "
          "reference requests", flush=True)


def budget():
    return max(0, GPU_CAP - hold_seconds("a35_b*_link*.log") - 16)


def evaluate(block, label):
    plan = read(OUT / "plan.json")
    if plan["request_check"] != source(CHECK) or plan["amendment"] != source(AMENDMENT):
        raise ValueError("A35 staged inputs changed")
    cell = plan["blocks"][str(block)]
    original = cell["saved_summaries"][label]
    if source(ROOT / original["path"]) != original:
        raise ValueError(f"Saved evaluation changed for block {block}, {label}")
    base, benchmark = cell["base"], cell["benchmark"]
    summary = read(ROOT / original["path"])
    entry = summary["checkpoint"]
    splits = items_for(benchmark)
    if {key: [item.id for item in items] for key, items in splits.items()} != cell["splits"]:
        raise ValueError(f"Block {block} item order changed")

    build = None
    if label != "S u8":
        old, new = settings_pair(base)
        checked = {row["problem"]: row for rows in read(CHECK)["rows"][str(block)][label].values() for row in rows}

        def build(item):
            _, request = request_pair(base, benchmark, entry["reference"], item, old, new)
            if digest(asdict(request)) != checked[item.id]["new_request_sha256"]:
                raise ValueError(f"{item.id}: runtime request differs from the CPU check")
            return request

    e1.evaluate_checkpoint(entry, folder(block, label), {key: (items, None) for key, items in splits.items()},
                           stack_source=original, base=base, benchmark=benchmark, request_builder=build,
                           memory=summary["inference_stack"]["gpu_memory_utilization"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "budget", "evaluate"))
    parser.add_argument("block", type=int, nargs="?")
    parser.add_argument("label", choices=LABELS, nargs="?")
    args = parser.parse_args()
    if args.action == "stage":
        stage()
    elif args.action == "budget":
        print(budget())
    else:
        evaluate(args.block, args.label)


if __name__ == "__main__":
    guarded(main)
