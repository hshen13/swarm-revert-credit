"""Stage the registered Amendment 33 checkpoints and training variants."""

import argparse
from functools import partial
from random import Random

from . import ours_a19_train as a19, ours_a22 as a22, ours_a24 as a24, ours_a25_eval as e1
from .ours_a25_cpu import MANIFEST, SEED, h300
from .ours_a25_train import hold_seconds
from .ours_a27_fit import ENGINE_MEMORY as X4_ENGINE_MEMORY, OUT as FIT_OUT, TASKS as FIT_TASKS
from .ours_a68 import BLOCK_SIZE
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

OUT = ROOT / "results/a33"
AMENDMENT = ROOT / "amend/AMENDMENT_33_experiment_volume.md"
X1_CHECKPOINTS = {"BL-MaxRL": 8, "BL-DrMAS-r2": 8, "BL-MAPPO": 8, "BL-ATGRPO-8": 4,
                  "BL-LEAD-8": 8, "BL-COSAC": 3, "BL-C3-8": 1}
PARTIAL = {"BL-COSAC", "BL-C3-8"}
X2_SEEDS = {"S-s3": ("S", 3), "BL-CCPO-s2": ("BL-CCPO", 2), "BL-CCPO-s3": ("BL-CCPO", 3),
            "BL-SHARP-s2": ("BL-SHARP", 2), "BL-SHARP-s3": ("BL-SHARP", 3)}
X2 = OUT / "X2"
X2_ADAPTERS = ROOT / "adapters/train_a33" / a19.QWEN
X3 = OUT / "X3"
X3_ADAPTERS = ROOT / "adapters/train_a33" / a19.stage_d.HOTPOT / a19.QWEN
X3_ARMS = ("S", "BL-CCPO", "BL-MAGRPO-8", "BL-SHARP", "BL-MaxRL")
X3_EVALUATIONS = (*X3_ARMS, e1.BASE, *e1.REFERENCES)
X3_CAP_SECONDS = 24 * 3600
X4 = OUT / "X4"
X4_BASE = "qwen38"
X4_ADAPTERS = ROOT / "adapters/train_a33" / a19.stage_d.MUSIQUE / X4_BASE
X4_ARMS = ("S", "BL-CCPO")
X4_EVALUATIONS = [*X4_ARMS, e1.BASE, *e1.REFERENCES]
Random(SEED).shuffle(X4_EVALUATIONS)
X4_ARM_CAP = 12 * 3600
X4_TOTAL_CAP = 30 * 3600


def x1_plan():
    entries = []
    s_eval = next(entry["evaluation"] for entry in e1.plan("E1")["checkpoints"] if entry["label"] == "S")
    stack = read(ROOT / s_eval["path"])["inference_stack"]
    for arm, step in X1_CHECKPOINTS.items():
        adapter = a24.ADAPTERS / arm / f"update_{step}"
        if not all((adapter / name).is_file() for name in ("adapter_config.json", "adapter_model.safetensors")):
            raise FileNotFoundError(adapter)
        training = a24.OUT / arm / f"update_{step}"
        recorded = (training / "rollout.json" if arm in PARTIAL else
                    a24.OUT / arm / f"evaluation_{step}/ungated/summary.json")
        if read(recorded)["inference_stack"] != stack:
            raise ValueError(f"Inference stack differs for {arm} u{step}")
        entries.append({"label": arm, "step": step, "adapter": str(adapter.relative_to(ROOT)),
                        "stack_source": source(recorded), "splits": ["dev50", "H300"] if arm in PARTIAL else ["H300"]})
    Random(SEED).shuffle(entries)
    return {"checkpoints": entries, "h300": source(MANIFEST), "s_u8": s_eval, "amendment": source(AMENDMENT),
            "order_seed": SEED, "bootstrap_seed": SEED, "bootstrap_resamples": 10_000, "block_size": BLOCK_SIZE,
            "hold_cap_seconds": 9000}


def x1_cell(index):
    entry = read(OUT / "X1/plan.json")["checkpoints"][index - 1]
    folder = OUT / "X1" / f"checkpoint_{index:02}"
    runs = {}
    for split in entry["splits"]:
        items = h300() if split == "H300" else a19.stage_d.problems()
        runs[split] = items, None
        runs[f"{split}_wave1"] = items, folder / split
    e1.evaluate_checkpoint(entry, folder, runs, stack_source=entry["stack_source"])


def x2_plan():
    return {"amendment": source(AMENDMENT), "train_cap_seconds": 14_400, "total_cap_seconds": 93_600,
            "variants": {label: {"arm": arm, "seed_index": index, "seed_offset": 1000 * (index - 1),
                                 "protocol": 22 if arm == "S" else 24}
                         for label, (arm, index) in X2_SEEDS.items()}}


def x2_train(label):
    spec = read(X2 / "plan.json")["variants"][label]
    arm, seed_offset = spec["arm"], spec["seed_offset"]
    out = X2 / "training"
    if arm == "S":
        a22.cell(arm, run_name=label, out=out, adapters=X2_ADAPTERS, seed_offset=seed_offset, amendment=33)
    else:
        a19.cell(a24.ARMS[arm], run_name=label, out=out, adapters=X2_ADAPTERS, seed_offset=seed_offset,
                 complete=partial(a19.completed, out=out), link_env="SWARM_A24_LINK_SECONDS", optimize=a24.optimize)


def x2_update(label):
    out = X2 / "training" / label
    return max((step for step in range(1, a19.UPDATES + 1)
                if (out / f"update_{step}/summary.json").is_file()), default=0)


def x2_hold_seconds(pattern):
    return sum(int((end - start).total_seconds()) + 1 for _, start, end in gpu_holds(ROOT / "logs", pattern))


def x2_budget(label, phase):
    plan = read(X2 / "plan.json")
    total = plan["total_cap_seconds"] - x2_hold_seconds("a33_x2_*_link*.log") - 16
    if phase == "eval":
        return max(0, total)
    training = plan["train_cap_seconds"] - x2_hold_seconds(f"a33_x2_{label}_train_link*.log") - 16
    step = x2_update(label)
    if step == a19.UPDATES:
        return 0
    remaining = min(training, total)
    if step and X2_SEEDS[label][0] != "S":
        previous = read(X2 / "training" / label / f"update_{step}/summary.json")
        if remaining < previous["training_gpu_seconds"] + 120:
            return 0
    return max(0, remaining)


def x2_evaluate(label):
    step = x2_update(label)
    if not step:
        raise ValueError(f"{label} has no completed update")
    adapter = X2_ADAPTERS / label / f"update_{step}"
    reference = next(entry for entry in e1.plan("E1")["checkpoints"] if entry["label"] == X2_SEEDS[label][0])
    entry = {"label": label, "step": step, "adapter": str(adapter.relative_to(ROOT)),
             "evaluation": reference["evaluation"]}
    e1.evaluate_checkpoint(entry, X2 / "evaluation" / label,
                           {"dev50": (a19.stage_d.problems(), None), "H300": (h300(), None)},
                           stack_source=reference["evaluation"])


def x3_train(arm):
    options = {"out": X3 / "training", "adapters": X3_ADAPTERS,
               "benchmark": a19.stage_d.HOTPOT, "evaluation_steps": ()}
    if arm in a22.ARMS:
        a22.cell(arm, amendment=33, **options)
    else:
        a19.cell(arm, link_env="SWARM_A24_LINK_SECONDS", optimize=a24.optimize, **options)


def grid_update(out, arm):
    dest = out / "training" / arm
    return max((step for step in range(1, a19.UPDATES + 1)
                if (dest / f"update_{step}/summary.json").is_file()), default=0)


def x3_update(arm):
    return grid_update(X3, arm)


def x3_budget(label, phase):
    total = X3_CAP_SECONDS - hold_seconds("a33_x3_*_link*.log") - 16
    if phase == "eval":
        return max(0, total)
    training = a19.CAP - hold_seconds(f"a33_x3_{label}_train_link*.log") - 16
    step = x3_update(label)
    if step == a19.UPDATES:
        return 0
    remaining = min(training, total)
    if step:
        previous = read(X3 / "training" / label / f"update_{step}/summary.json")
        if remaining < previous["training_gpu_seconds"] + 120:
            return 0
    return max(0, remaining)


def grid_evaluate(label, out, adapters, arms, benchmark, **options):
    folder = out / "evaluation" / label
    entry = {"label": label, "step": 0, "adapter": None}
    if label in arms:
        step = grid_update(out, label)
        if not step:
            raise ValueError(f"{label} has no completed update")
        adapter = adapters / label / f"update_{step}"
        entry.update(step=step, adapter=str(adapter.relative_to(ROOT)))
    if label in e1.REFERENCES:
        entry["reference"] = e1.REFERENCES[label]
    heldout = a19.stage_d.heldout_problems(benchmark)
    if entry.get("reference") == "long_thinking":
        heldout = heldout[:100]
    runs = {"dev50": (a19.stage_d.problems(benchmark), None), "H300": (heldout, None)}
    if "reference" not in entry:
        for split, (items, _) in tuple(runs.items()):
            runs[f"{split}_wave1"] = items, folder / split
    e1.evaluate_checkpoint(entry, folder, runs, benchmark=benchmark, **options)


def x3_evaluate(label):
    grid_evaluate(label, X3, X3_ADAPTERS, X3_ARMS, a19.stage_d.HOTPOT)


def x4_evaluate(label):
    grid_evaluate(label, X4, X4_ADAPTERS, X4_ARMS, a19.stage_d.MUSIQUE, base=X4_BASE, memory=X4_ENGINE_MEMORY)


def x4_plan():
    path = FIT_OUT / X4_BASE / "summary.json"
    fit = read(path)
    if fit["status"] != "passed":
        raise ValueError(f"{X4_BASE} fit smoke did not pass")
    full_tasks = len(a19.task_groups(a19.stage_d.task_ids(1, "F"), 1, a19.GROUP_SIZE))
    assert len(fit["tasks"]) == FIT_TASKS
    seconds = fit["update_gpu_seconds"] * full_tasks / FIT_TASKS * 1.2
    return {"fit": source(path), "amendment": source(AMENDMENT), "settings": fit["settings"],
            "train_cap_seconds": X4_ARM_CAP, "total_cap_seconds": X4_TOTAL_CAP,
            "projected_seconds_per_update": seconds, "projected_updates_within_cap": int(X4_ARM_CAP // seconds),
            "fit_tasks": FIT_TASKS, "tasks_per_update": full_tasks, "projection_multiplier": 1.2,
            "evaluation_order": X4_EVALUATIONS, "order_seed": SEED}


def x4_budget(label, phase):
    total = X4_TOTAL_CAP - hold_seconds("a27_fit_qwen38*.log") - hold_seconds("a33_x4_*_link*.log") - 16
    if phase == "eval":
        return max(0, total)
    step = grid_update(X4, label)
    if step == a19.UPDATES:
        return 0
    remaining = min(total, X4_ARM_CAP - hold_seconds(f"a33_x4_{label}_train_link*.log") - 16)
    next_rollout = X4 / "training" / label / f"update_{step + 1}/rollout.json"
    if step and not (label == "BL-CCPO" and next_rollout.is_file()):
        previous = read(X4 / "training" / label / f"update_{step}/summary.json")
        if remaining < previous["training_gpu_seconds"] + 120:
            return 0
    return max(0, remaining)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("stage")
    command.add_parser("x1").add_argument("index", type=int, choices=range(1, len(X1_CHECKPOINTS) + 1))
    for action in ("x2-train", "x2-eval", "x2-update", "x2-budget"):
        sub = command.add_parser(action)
        sub.add_argument("label", choices=X2_SEEDS)
        if action == "x2-budget":
            sub.add_argument("phase", choices=("train", "eval"))
    for action in ("x3-train", "x3-eval", "x3-update", "x3-budget"):
        sub = command.add_parser(action)
        sub.add_argument("label", choices=X3_ARMS if action in ("x3-train", "x3-update") else X3_EVALUATIONS)
        if action == "x3-budget":
            sub.add_argument("phase", choices=("train", "eval"))
    command.add_parser("x4-eval").add_argument("label", choices=X4_EVALUATIONS)
    command.add_parser("x4-stage")
    command.add_parser("x4-update").add_argument("label", choices=X4_ARMS)
    x4_train = command.add_parser("x4-train")
    x4_train.add_argument("label", choices=X4_ARMS)
    x4_train.add_argument("seconds", type=int)
    x4_budget_parser = command.add_parser("x4-budget")
    x4_budget_parser.add_argument("label", choices=X4_EVALUATIONS)
    x4_budget_parser.add_argument("phase", choices=("train", "eval"))
    args = parser.parse_args()
    if args.command == "stage":
        for part, plan in (("X1", x1_plan()), ("X2", x2_plan())):
            path = OUT / part / "plan.json"
            if path.is_file():
                if read(path) != plan:
                    raise ValueError(f"Staged plan changed for {part}")
            else:
                write_json(path, plan)
    elif args.command == "x1":
        x1_cell(args.index)
    elif args.command == "x2-train":
        x2_train(args.label)
    elif args.command == "x2-eval":
        x2_evaluate(args.label)
    elif args.command == "x2-update":
        print(x2_update(args.label))
    elif args.command == "x2-budget":
        print(x2_budget(args.label, args.phase))
    elif args.command == "x3-train":
        x3_train(args.label)
    elif args.command == "x3-eval":
        x3_evaluate(args.label)
    elif args.command == "x3-update":
        print(x3_update(args.label))
    elif args.command == "x3-budget":
        print(x3_budget(args.label, args.phase))
    elif args.command == "x4-eval":
        x4_evaluate(args.label)
    elif args.command == "x4-stage":
        plan = x4_plan()
        path = X4 / "plan.json"
        if path.is_file():
            if read(path) != plan:
                raise ValueError("Staged X4 plan changed")
        else:
            write_json(path, plan)
    elif args.command == "x4-update":
        print(grid_update(X4, args.label))
    elif args.command == "x4-budget":
        print(x4_budget(args.label, args.phase))
    else:
        from .ours_a33_x4_train import train

        assert read(X4 / "plan.json")["projected_updates_within_cap"] >= 4
        train(args.label, args.seconds, read(FIT_OUT / X4_BASE / "summary.json"))


if __name__ == "__main__":
    guarded(main)
