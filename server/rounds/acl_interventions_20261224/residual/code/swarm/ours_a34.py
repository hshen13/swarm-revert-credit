"""Amendment 34 training, frozen rerun sample, and saved-readout measurements."""

import argparse
from functools import partial
from pathlib import Path
from random import Random

from . import ours_a22 as a22, ours_a25_train as a25, ours_a25_eval as evaluation
from .ours_a13 import QWEN, row_file
from .ours_a19_train import CAP, UPDATES, collect, stage_d
from .ours_a21 import cone, trigger_parents
from .ours_a25_cpu import MANIFEST, audit_rollout, card_key, h300
from .ours_a25_replay import AUDIT_FIELDS
from .ours_a25_training_report import held_aliases, is_exact
from .ours_a33 import X2
from .ours_v3 import read, source
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import ROOT, guarded, write_json

OUT = ROOT / "results/a34"
ADAPTERS = ROOT / "adapters/train_a34" / QWEN
REGISTRATION = ROOT / "amend/AMENDMENT_34_cone_onewave_audit.md"
SAMPLE = OUT / "sample.json"
SAMPLE_HASH = SAMPLE.with_suffix(".json.sha256")
SEED = 20261213
TOTAL_CAP = 24 * 3600
ARMS = {"F-CS": ("F-CS", 1), "F-CS-s2": ("F-CS", 2), "F-CS-s3": ("F-CS", 3),
        "F-GS-s2": ("F-GS", 2), "F-GS-s3": ("F-GS", 3),
        "W1-S": ("W1-S", 1), "W1-S-s2": ("W1-S", 2), "W1-S-s3": ("W1-S", 3)}
REFERENCES = ("S", "S-s2", "S-s3", "F-GS")


def splits():
    return {"dev50": stage_d.problems(), "H300": h300()}


def s_reference():
    return next((index, entry) for index, entry in enumerate(evaluation.plan("E1")["checkpoints"], 1)
                if entry["label"] == "S")


def saved_full(label, split):
    if label == "S":
        index, entry = s_reference()
        return ((ROOT / entry["evaluation"]["path"]).parent if split == "dev50" else
                a25.A25 / "E1" / f"checkpoint_{index:02}/H300")
    if label == "S-s3":
        return X2 / "evaluation" / label / split
    return a25.OUT / label / f"evaluation_8/{split}/full"


def select_cards(events):
    rng = Random(SEED)
    groups = {"uniform": rng.sample(events, 300)}
    available = {"uniform": len(events)}
    for field in AUDIT_FIELDS:
        candidates = [card for card in events if card[field]]
        groups[field] = rng.sample(candidates, min(40, len(candidates)))
        available[field] = len(candidates)
    selected = {}
    for group, cards in groups.items():
        for card in cards:
            key = card["problem"], *card_key(card)
            selected.setdefault(key, {**card, "samples": []})["samples"].append(group)
    return {"available": available, "drawn": {group: len(cards) for group, cards in groups.items()},
            "cards": list(selected.values())}


def freeze_sample():
    if SAMPLE.is_file():
        digest = source(SAMPLE)["sha256"]
        if SAMPLE_HASH.is_file() and SAMPLE_HASH.read_text().split() != [digest, SAMPLE.name]:
            raise ValueError("The Amendment 34 card list changed after freezing")
    else:
        parents = saved_full("S", "H300")
        paths, events = [], []
        for item in h300():
            path = row_file(parents, item)
            paths.append(path)
            events.extend(audit_rollout(item, read(path)))
        result = select_cards(events)
        result.update(seed=SEED, inputs=[source(path) for path in (REGISTRATION, MANIFEST, *paths)],
                      scripts=[source(ROOT / "code/swarm/ours_a25_cpu.py"), source(Path(__file__))])
        write_json(SAMPLE, result)
        digest = source(SAMPLE)["sha256"]
    if not SAMPLE_HASH.is_file():
        SAMPLE_HASH.write_text(f"{digest}  {SAMPLE.name}\n")
    return read(SAMPLE)


def bridge_counts(rows, items, gold):
    # Apply the A25 exact-span definition to holders of nonfinal hops only.
    aliases = held_aliases(items, {task: hops[:-1] for task, hops in gold.items()})
    holds = [is_exact(write["call"]["text"], held) for row in rows for write in row["waves"][0]["readers"]
             if (held := aliases[row["problem"]][write["share"]])]
    return {"exact": sum(holds), "holders": len(holds), "share": sum(holds) / len(holds) if holds else None}


def bridge_references():
    path = OUT / "bridge_references.json"
    if path.is_file():
        return read(path)["arms"]
    inputs = [source(ANNOTATION), source(MANIFEST), source(REGISTRATION)]
    arms = {label: {} for label in REFERENCES}
    for split, items in splits().items():
        gold = dict(annotations({item.id for item in items}))
        for label in arms:
            paths = [row_file(saved_full(label, split), item) for item in items]
            arms[label][split] = bridge_counts([read(path) for path in paths], items, gold)
            inputs.extend(map(source, paths))
    write_json(path, {"arms": arms, "inputs": inputs, "scripts": [source(Path(__file__)),
                     source(ROOT / "code/swarm/ours_a25_training_report.py")]})
    return arms


def check_no_wake():
    """Identical deletion boards imply equal scores under the saved S scorer."""
    path = OUT / "no_wake_check.json"
    if path.is_file():
        return read(path)
    verified = 0
    inputs = []
    for step in range(1, UPDATES + 1):
        folder = a22.OUT / "S" / f"update_{step}"
        inputs.extend(source(folder / name) for name in ("removals.json", "rollout.json"))
        saved = read(folder / "removals.json")
        edited = {(edit["episode"], edit["wave"], edit["reader"]): edit["s_sync"] for edit in saved["edits"]}
        for row in read(folder / "rollout.json")["rows"]:
            board = row["waves"][-1]["board"]
            writes = {(wave["wave"], write["reader"]): write for wave, write in stage_d.reader_writes(row)}
            parents = set().union(*(trigger_parents(board, range(len(board)), wave, reader, write["triggers"])
                                    for (wave, reader), write in writes.items()))
            for index, card in enumerate(board):
                if index in parents or card["wave"] == 0:
                    continue
                removed, _ = cone(board, writes, index)
                assert removed == {index}
                assert (row["episode"], *card_key(card)) in edited and row["episode"] in saved["factual"]
                verified += 1
    result = {"identical_deletions": verified, "inputs": inputs, "script": source(Path(__file__))}
    write_json(path, result)
    return result


def update(label):
    folder = OUT / "training" / label
    return max((step for step in range(1, UPDATES + 1) if (folder / f"update_{step}/summary.json").is_file()),
               default=0)


def budget(label, phase):
    total = TOTAL_CAP - a25.hold_seconds("a34_*_link*.log") - 16
    if phase != "train":
        return max(0, total)
    step = update(label)
    if step == UPDATES:
        return 0
    remaining = min(total, CAP - a25.hold_seconds(f"a34_{label}_train_link*.log") - 16)
    if step:
        previous = read(OUT / "training" / label / f"update_{step}/summary.json")
        if remaining < previous["training_gpu_seconds"] + 120:
            return 0
    return max(0, remaining)


def budget_projection():
    path = ROOT / "plan/a34_gpu_budget.json"
    if path.is_file():
        return read(path)
    patterns = ("train_a22_qwen35_9b_S_link*.log", "a25_e4_F-GS_link*.log", "a25_e3.log")
    s, group, audit = map(a25.hold_seconds, patterns)
    folder = a25.OUT / "F-GS/evaluation_8"
    evaluations = [folder / f"{split}/{mode}/summary.json" for split in a25.SPLITS for mode in a25.MODES]
    readouts = [read(entry) for entry in evaluations]
    evaluation_seconds = sum(row["gpu_seconds"] for row in readouts) + 2 * max(row["load_seconds"] for row in readouts)
    audit_draws = len(freeze_sample()["cards"])
    old_audit = a25.A25 / "E3/summary.json"
    old_draws = read(old_audit)["metrics"]["pooled"]["drawn"]
    audit_seconds = audit * audit_draws * 4 / old_draws
    total = 1.2 * (len(ARMS) * (max(s, group) + evaluation_seconds) + audit_seconds + s)
    logs = sorted({entry for pattern in patterns for entry in (ROOT / "logs").glob(pattern)})
    result = {"measured_training_lock_seconds": {"S": s, "F-GS": group},
              "evaluation_seconds_per_arm": evaluation_seconds, "audit_proxy_seconds": audit_seconds,
              "gradient_proxy_seconds": s, "factor": 1.2, "estimated_total_seconds": total, "cap_seconds": TOTAL_CAP,
              "inputs": [source(entry) for entry in (REGISTRATION, SAMPLE, old_audit, *evaluations, *logs)],
              "script": source(Path(__file__))}
    write_json(path, result)
    return result


def train(label):
    arm, seed_index = ARMS[label]
    a22.cell(arm, out=OUT / "training", adapters=ADAPTERS, run_name=label,
             seed_offset=1000 * (seed_index - 1), evaluation_steps=(),
             collect_rollout=partial(collect, wave1_only=arm == "W1-S"),
             prepare_credit=partial(a25.prepare_credit, card_only=arm == "F-CS"), amendment=34)


def evaluate(label, mode):
    step = update(label)
    if not step:
        raise ValueError(f"{label} has no completed update")
    adapter = ADAPTERS / label / f"update_{step}"
    _, reference = s_reference()
    entry = {"label": label, "step": step, "adapter": str(adapter.relative_to(ROOT))}
    folder = OUT / "evaluation" / label
    evaluation.evaluate_checkpoint(entry, folder / mode, {
        split: (items, folder / "full" / split if mode == "wave1" else None)
        for split, items in splits().items()
    }, stack_source=reference["evaluation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cpu", "train", "update", "budget", "evaluate"))
    parser.add_argument("label", nargs="?")
    parser.add_argument("phase", nargs="?")
    args = parser.parse_args()
    if args.action == "cpu":
        print("Sample:", freeze_sample()["drawn"], source(SAMPLE)["sha256"], flush=True)
        print("Bridge-holder counts:", bridge_references(), flush=True)
        print("Saved no-wake cards with identical deletions:", check_no_wake()["identical_deletions"], flush=True)
        print(f'Projected GPU hours with 1.2× reserve: {budget_projection()["estimated_total_seconds"] / 3600:.2f}')
    elif args.action == "train":
        train(args.label)
    elif args.action == "update":
        print(update(args.label))
    elif args.action == "budget":
        print(budget(args.label, args.phase))
    else:
        evaluate(args.label, args.phase)


if __name__ == "__main__":
    guarded(main)
