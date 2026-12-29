"""Amendment 15 inference readouts, rollout counts, and shared cap."""

import argparse
from collections import Counter
from shutil import rmtree

from . import ours_v4_train as stage_c
from .ours_a13 import OUT as D1, QWEN, evaluate_rows
from .ours_a13_credit import task_evidence
from .ours_a13_train import probe
from .ours_v3 import read, source
from .ours_v3_report import matches
from .ours_v4 import repeated_value
from .ours_v4_report import fraction
from .ours_v4_stage_a import hop_fact
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

OUT = ROOT / "results/train_a15"
CAP = 4 * 3600
D0_CELLS = ("a", "b")


def used_seconds():
    return sum(int((stop - start).total_seconds()) + 1 for _, start, stop in
               gpu_holds(ROOT / "logs", f"train_a15_{QWEN}_*.log"))


def update_counts(rows, *, historical=False):
    items = {item.id: item for item in stage_c.train_items(sorted({row["problem"] for row in rows}))}
    dropped, fixed, duplicates = Counter(), Counter(), Counter()
    triggers = Counter()
    observations, excluded_actions = 0, 0
    for row in rows:
        item = items[row["problem"]]
        waves = {wave["wave"]: wave for wave in row["waves"]}
        labels, _ = task_evidence(item, row, triggered_relay=not historical)
        for e in labels:
            observations += 1
            write = e.write
            if e.role == "undetermined":
                excluded_actions += bool(write["call"]["completion_ids"])
                if e.correctness is None and write["call"]["completion_ids"]:
                    dropped[e.wave] += 1
                elif e.correctness is not None:
                    fixed[e.wave] += 1
            if historical:
                card = write["card"]
                duplicate = card and repeated_value(card["value"], waves[e.wave]["board_before"])
            else:
                duplicate = write["check"] == "duplicate_value"
                if write["triggers"]:
                    triggers[write["check"]] += 1
            if duplicate:
                duplicates[e.wave] += 1
    return {
        "rollouts": len(rows), "reader_outputs": observations,
        "undetermined_actions_excluded": excluded_actions,
        "unlabelled_outputs_dropped": dropped.total(), "unlabelled_outputs_dropped_by_wave": dict(dropped),
        "undetermined_fixed_labels": fixed.total(), "undetermined_fixed_labels_by_wave": dict(fixed),
        "duplicate_value": duplicates.total(), "duplicate_value_by_wave": dict(duplicates),
        "triggered_readers": triggers.total(), "triggered_outputs": dict(triggers),
    }


def relay_breakdown(rows, items, gold):
    first_none, first_posted, missing, woken, right, filled = 0, 0, 0, 0, 0, 0
    for row, item in zip(rows, items, strict=True):
        hands = item.policy_input().policy_evidence_indices(row["share_count"])
        owners = {paragraph: reader for reader, hand in enumerate(hands) for paragraph in hand}
        first, *_, last = gold[item.id]
        wave1 = row["waves"][0]
        first_none += any(write["share"] == owners[first["paragraph"]] and write["check"] == "none"
                          for write in wave1["readers"])
        first_posted += any(hop_fact(card, first) for card in wave1["board"])
        if any(hop_fact(card, last) for card in wave1["board"]):
            continue
        missing += 1
        outputs = [write for wave, write in stage_c.reader_writes(row)
                   if wave["wave"] > 1 and write["share"] == owners[last["paragraph"]]]
        woken += bool(outputs)
        right += any(matches(last["aliases"], (write["card"] or {}).get("value", "")) for write in outputs)
        filled += any(hop_fact(card, last) for card in row["waves"][-1]["board"])
    return {"first_hop_holder_none_wave1": fraction(first_none, len(rows)),
            "first_hop_fact_after_wave1": fraction(first_posted, len(rows)),
            "last_hop_holder_woken": fraction(woken, missing),
            "last_hop_holder_right": fraction(right, woken),
            "relay_fill": fraction(filled, missing)}


def historical_counts():
    path = D1 / QWEN / "OA/update_4/rollout.json"
    critic_path = D1 / QWEN / "OA/critic_0.json"
    assert read(critic_path)["model"] is not None
    summary = {**update_counts(read(path)["rows"], historical=True),
               "inputs": [source(path), source(critic_path), source(ROOT / "data/musique/train.jsonl")]}
    write_json(OUT / QWEN / "oa_update4_cpu.json", summary)
    return summary


def d0():
    from .ours_a12 import resident_engine, select_adapter
    from .ours_a42 import qwen_serving_adapter

    dest = OUT / QWEN / "D0"
    if all((dest / name / path).is_file() for name in D0_CELLS
           for path in ("summary.json", "injection_probe/summary.json")):
        return
    items = stage_c.problems()
    engine = resident_engine(QWEN)
    serving = None
    try:
        for name in D0_CELLS:
            folder = dest / name
            if (folder / "summary.json").is_file() and (folder / "injection_probe/summary.json").is_file():
                continue
            adapter_source = None
            if name == "b":
                adapter = ROOT / "adapters/train_a13" / QWEN / "OA/update_4"
                serving = qwen_serving_adapter(adapter)
                select_adapter(engine, serving, 4)
                adapter_source = source(adapter / "adapter_model.safetensors")
            summary = evaluate_rows(engine, folder, items, record_ids=name == "a",
                                    adapter_source=adapter_source, train_answerer=name == "b",
                                    triggered_relay=True)
            probe(engine, QWEN, items, folder / "injection_probe", folder,
                  train_answerer=name == "b", triggered_relay=True)
            print(f"D0′ {name}: EM {summary['accuracy']['em']['mean']:.3f}, "
                  f"mean task seconds {summary['timing']['task']['mean']:.3f}", flush=True)
    finally:
        engine.close()
        if serving and serving.is_dir():
            rmtree(serving)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("d0", "remaining", "historical-counts"))
    args = parser.parse_args()
    if args.action == "remaining":
        print(max(0, CAP - used_seconds() - 16))
    elif args.action == "historical-counts":
        print(historical_counts())
    else:
        d0()


if __name__ == "__main__":
    guarded(main)
