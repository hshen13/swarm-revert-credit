"""Select the next registered stage 2B cell from the completed A13 pilots."""
import argparse

from .baseline_eval import OUT, SUBSETS, UNTRAINED, evaluation_sets, untrained_folder
from .derived_setup import read
from .pilot_seed import PLAN, OUT as SEED_RESULTS
from .pilot_training import BASES, OUT as PILOT_TRAINING, TASKS
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

MATRIX = ROOT / "plan/baseline_matrix.json"
REQUIRED_ARMS = ("R1", "R2", "R3", "R4", "R5", "R7", "R8")
SEED_ZERO_SECONDS = 60 * 3600


def matrix(cells):
    def estimate(rows, arms):
        return 1.2 * len(arms) * sum(row["target_gpu_seconds"] for row in rows)

    arms = (*REQUIRED_ARMS, "R6")
    considered = estimate(cells, arms)
    dropped = []
    if considered > SEED_ZERO_SECONDS:
        arms = REQUIRED_ARMS
        dropped.append("R6")
    if estimate(cells, arms) > SEED_ZERO_SECONDS:
        reduced = [row for row in cells if (row["model"], row["task"]) != ("gemma4_12b", "T4")]
        if len(reduced) < len(cells):
            cells = reduced
            dropped.append("gemma4_12b T4")
    return {"cells": cells, "arms": list(arms), "dropped": dropped, "projection_multiplier": 1.2,
            "initial_seed_zero_estimate_seconds": considered, "seed_zero_estimate_seconds": estimate(cells, arms),
            "seed_zero_cap_seconds": SEED_ZERO_SECONDS}


def freeze_matrix():
    from .smoke_part2 import arm_ready

    cells = []
    for model in BASES:
        if not (SEED_RESULTS / model / "complete.json").is_file():
            raise FileNotFoundError(f"Complete P-1 for {model} before fixing the baseline matrix")
        caps = read(PLAN / "caps" / f"{model}.json")
        for task in TASKS:
            if task not in caps or not caps[task]["eligible"]:
                continue
            projection = PILOT_TRAINING / "P5" / model / task / "R2/summary.json"
            cells.append({"model": model, "task": task, "datasets": evaluation_sets(task, caps[task]),
                          "target_gpu_seconds": read(projection)["equal_run_gpu_seconds"],
                          "r2_pilot": str(projection.relative_to(ROOT))})
    result = matrix(cells)
    unavailable = [arm for arm in result["arms"] if not arm_ready(arm)]
    result["arms"] = [arm for arm in result["arms"] if arm not in unavailable]
    result["unqualified_arms"] = unavailable
    write_json(MATRIX, result)


def missing_training(cell, seed, arms):
    model, task = cell["model"], cell["task"]
    for arm in arms:
        if not (OUT / model / task / f"seed_{seed}" / arm / "summary.json").is_file():
            yield "train", model, task, str(seed), arm


def pending(plan):
    primary = tuple(arm for arm in plan["arms"] if arm != "R6")
    for cell in plan["cells"]:
        model, task = cell["model"], cell["task"]
        for dataset in cell["datasets"]:
            vote = untrained_folder(model, task, dataset, "I1-tok") / "evaluation.json"
            if not vote.is_file():
                yield "untrained", model, task, "0", dataset, "I1-tok"
            if not (SUBSETS / model / task / f"{dataset}.json").is_file():
                yield "freeze", model, task, "0", dataset
            for arm in UNTRAINED:
                if arm == "I1-tok" or (arm == "I0-share" and (task != "T1" or dataset == "hiddenbench")):
                    continue
                if not (untrained_folder(model, task, dataset, arm) / "evaluation.json").is_file():
                    yield "untrained", model, task, "0", dataset, arm
        yield from missing_training(cell, 0, primary)
    if "R6" in plan["arms"]:
        for cell in plan["cells"]:
            yield from missing_training(cell, 0, ("R6",))
    for seed in (1, 2):
        for cell in plan["cells"]:
            if cell["model"] == "qwen35_9b":
                yield from missing_training(cell, seed, plan["arms"])


def seconds_left(seed):
    if seed != 0:
        return 7180
    holds = gpu_holds(ROOT / "logs", "baseline_link_s0_*.log")
    used = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds)
    return min(7180, max(0, SEED_ZERO_SECONDS - used - 16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("next", "remaining"))
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    if args.phase == "remaining":
        print(seconds_left(args.seed))
        return
    if not MATRIX.is_file():
        freeze_matrix()
    print(*next(pending(read(MATRIX)), ()))


if __name__ == "__main__":
    guarded(main)
