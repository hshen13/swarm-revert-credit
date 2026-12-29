"""Train S-EC on arm S's rollout and optimizer schedule."""

import argparse
from collections import defaultdict
from functools import partial

from . import ours_a22 as a22, ours_a25_train as a25, ours_a26 as a26
from .ours_v3 import source
from .runtime import ROOT, guarded

ARM = "S-EC"
OUT = a26.OUT / "E5b"
ADAPTERS = ROOT / "adapters/train_a26" / a25.QWEN
CAP_SECONDS = 5 * 3600
LINK_LOGS = "a26_e5b_link*.log"
PREDICTIONS = ROOT / "amend/A26_TRAINING_PREDICTIONS.md"


def expected_advantages(rows, outputs):
    credits = {(row["episode"], row["action"], row["seed"]): row["expected"] for row in outputs}
    assert len(credits) == len(outputs)
    weights = defaultdict(list)
    for row in rows:
        for call in a25.stage_d.all_calls(row):
            key = row["episode"], call["action"], call["seed"]
            weights[row["problem"]].append((call, credits.pop(key)))
    assert not credits
    return weights


def prepare_credit(arm, tokenizer, trainer, rows, items, export, folder):
    assert arm == ARM
    policy = trainer[0]
    was_training = policy.training
    policy.eval()
    try:
        recorded = a25.score_boards(tokenizer, trainer, rows, items, export, folder, include_edits=True)
        measured = a26.measure(tokenizer, trainer, rows, items, export, folder, recorded, check_indicator=False)
    finally:
        policy.train(was_training)
    return expected_advantages(rows, measured["outputs"]), {
        "gpu_seconds": recorded["scoring"]["gpu_seconds"] + measured["gpu_seconds"],
        "scores": source(folder / "scores.json"),
        "advantages": source(folder / "expected_credit.json"),
    }


def completed(arm=ARM):
    return a25.completed(arm, out=OUT)


def remaining():
    return max(0, CAP_SECONDS - a25.hold_seconds(LINK_LOGS) - 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    args = parser.parse_args()
    if args.action == "completed":
        raise SystemExit(0 if completed() else 1)
    if args.action == "remaining":
        print(remaining())
        return
    a22.cell(ARM, out=OUT, adapters=ADAPTERS, is_complete=completed,
             evaluate_checkpoint=partial(a25.evaluate_checkpoint, out=OUT),
             prepare_credit=prepare_credit, amendment=26)


if __name__ == "__main__":
    guarded(main)
