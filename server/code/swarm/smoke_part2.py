"""A21 just-in-time qualification, with a separate lock-time allowance."""
import argparse
from itertools import product
from math import ceil
from statistics import mean

from .derived_setup import read
from .episodes import Settings
from .matharena_score import require_gold
from .runtime import MODELS, ROOT, guarded, write_json
from .smoke import TASK_CONTEXT, problems_for, qualified_engine, qualify_caps
from .smoke_budget import gpu_holds
from .smoke_report import inference_row, local, training_row
from .speed_smoke import run_speed
from .train_rollout import STRUCTURES

OUT = ROOT / "results/smoke_part2"
PLAN = ROOT / "plan/smoke_part2"
SMALL = "qwen35_9b"
LIMIT = 6 * 3600


def dataset():
    return read(ROOT / f"results/smoke/inference/{SMALL}/t1_selection.json")["dataset"]


def holds():
    for pattern in ("smoke_part2_*.log", "width_large_*.log"):
        yield from gpu_holds(ROOT / "logs", pattern)


def remaining():
    used = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds())
    return max(0, LIMIT - used - 16)


def arm_ready(arm):
    task = dataset()
    for directory, part2 in (("smoke", False), ("smoke_part2", True)):
        evaluated = ROOT / f"results/{directory}/training/{SMALL}/{task}/{arm}/adapter_eval.json"
        if evaluated.is_file() and training_row(SMALL, task, arm, part2=part2)[0] == "PASS":
            return True
    return False


def arm_duration(arm):
    task = dataset()
    source_arm = arm if arm in ("R1", "R3") else "R2"
    model_path = ROOT / f"results/smoke/training/{SMALL}/{task}"
    _, _, measured, paths = training_row(SMALL, task, source_arm)
    rollout_paths = sorted((model_path / source_arm).glob("update_*/rollouts.json"))
    rollout_load = mean(read(path)["load_seconds"] for path in rollout_paths)
    phases = [read(path) for path in paths if path.name == "step.json"]
    generation = 16 * measured["generation_seconds"] / measured["episodes"]
    updates = 2 * mean(phase["seconds_in_step_process"] for phase in phases)
    auxiliary = 0.0
    if source_arm != arm:
        inference = ROOT / f"results/smoke/inference/{SMALL}/qualified/{task}_{STRUCTURES[arm]}.json"
        inference_data = read(inference)
        paths.append(inference)
        episodes = inference_data["episodes"]
        target_tokens = 16 * inference_data["summary"]["mean_episode_completion_tokens"]
        generation = max(16 * inference_data["summary"]["wall_seconds"] / len(episodes),
                         target_tokens * measured["generation_seconds"] / measured["generation_tokens"])
        work_per_update = 2 * mean(phase["gpu_seconds"] for phase in phases)
        updates += work_per_update * max(0, target_tokens / measured["training_tokens"] - 1)
        if arm == "R8":
            credit = ROOT / f"results/smoke/credit/{SMALL}/counterfactual.json"
            posts = read(credit)["posts"]
            matches = [call for post in posts.values() for branch in post["substitute"] for call in branch["calls"]]
            auxiliary = (max(call["end"] for call in matches) - min(call["start"] for call in matches)) * 16 / len(episodes)
            paths.append(credit)
    eval_reference = model_path / "R2/adapter_eval.json"
    evaluation = rollout_load + read(eval_reference)["summary"]["wall_seconds"]
    link_log = ROOT / f"logs/smoke_train_{SMALL}_{source_arm}.log"
    locked = next((int((b - a).total_seconds()) for _, a, b in gpu_holds(
        link_log.parent, link_log.name)), 0)
    estimate = max(locked, generation + auxiliary + 2 * rollout_load + updates + evaluation)
    seconds = ceil(1.5 * estimate)
    write_json(PLAN / f"{arm}_timeout.json", {
        "arm": arm, "source_arm": source_arm, "episodes": 16, "updates": 2, "multiplier": 1.5,
        "projected_generation_seconds": generation, "projected_update_seconds_with_load": updates,
        "projected_auxiliary_seconds": auxiliary,
        "projected_rollout_load_seconds": 2 * rollout_load, "projected_evaluation_seconds": evaluation,
        "observed_lock_seconds": locked, "timeout_seconds": seconds,
        "sources": [local(path) for path in (*paths, eval_reference)],
    })
    return seconds


def base_ready(model):
    path = PLAN / f"{model}.json"
    return path.is_file() and read(path)["passed"]


def base_smoke(model):
    task = dataset()
    assert model not in (SMALL, "gemma4_12b")
    run_speed(model, task, part2=True)
    require_gold()
    t1_caps = read(ROOT / f"plan/smoke_caps/{SMALL}/{task}.json")
    t2_caps = read(ROOT / f"plan/pilot/caps/{SMALL}.json")["T2"]
    rows = []
    for name, initial, post in ((task, t1_caps["single_final_cap"], t1_caps["swarm_post_cap"]),
                                ("AIME26", t2_caps["single_final_cap"], t2_caps["post_cap"])):
        context = TASK_CONTEXT["T1" if name == task else "T2"]
        engine = qualified_engine(model, prefix_cache=True, max_context=context)
        try:
            problems = problems_for(name, 8)
            for arm in ("I0", "I5"):
                path = OUT / "inference" / model / f"{name}_{arm}.json"
                if not path.is_file():
                    qualify_caps(engine, problems, Settings(arm, final_cap=initial, post_cap=post), path)
                status, _, _ = inference_row(path, arm)
                rows.append({"dataset": name, "arm": arm, "status": status, "source": local(path)})
        finally:
            engine.close()
    speed = OUT / "speed" / model / "summary.json"
    write_json(PLAN / f"{model}.json", {"base": model, "passed": speed.is_file(),
                                       "speed": local(speed), "inference": rows})


def report():
    seconds = {path.stem: (stop - start).total_seconds() for path, start, stop in holds()}
    rows = []
    task = dataset()
    exhausted = (PLAN / "cap_reached.json").is_file()

    def add(cell, status, evidence=(), note="", values=None, timeout=None):
        if exhausted and status == "PENDING":
            status = "BUDGET-LIMITED"
        rows.append({"cell": cell, "status": status, "note": note, "values": values or {},
                     "timeout_seconds": timeout, "paths": [local(path) for path in evidence]})

    for arm in STRUCTURES:
        if arm == "OURS" or training_row(SMALL, task, arm)[0] == "PASS":
            continue
        status, note, values, evidence = training_row(SMALL, task, arm, part2=True)
        target = PLAN / f"{arm}_timeout.json"
        duration = None
        if target.is_file():
            evidence.append(target)
            duration = read(target)["timeout_seconds"]
        add(f"S-D {SMALL} {arm}", status, evidence, note, values, duration)
    for model in list(MODELS)[2:]:
        speed = OUT / "speed" / model / "summary.json"
        cells = {(row["configuration"], row["agents"]): row for row in read(speed)["cells"]} if speed.is_file() else {}
        for config, width in product(("E1", "E4"), (1, 8)):
            values = cells.get((config, width))
            add(f"S-A {model} {config} N={width}", "PASS" if values else "PENDING",
                [speed] if values else (), values=values)
        for name, arm in product((task, "AIME26"), ("I0", "I5")):
            path = OUT / "inference" / model / f"{name}_{arm}.json"
            label = f"S-B {model} {name} {arm}"
            if path.is_file():
                status, note, values = inference_row(path, arm)
                add(label, status, [path], note, values)
            else:
                add(label, "PENDING")
    return {"gpu_seconds": sum(seconds.values()), "cap_seconds": LIMIT, "holds": seconds, "cells": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("base", "base-ready", "arm-ready", "arm-duration", "remaining", "dataset"))
    parser.add_argument("cell", nargs="?")
    args = parser.parse_args()
    if args.phase == "base":
        base_smoke(args.cell)
    elif args.phase == "base-ready":
        raise SystemExit(not base_ready(args.cell))
    elif args.phase == "arm-ready":
        raise SystemExit(not arm_ready(args.cell))
    elif args.phase == "arm-duration":
        print(arm_duration(args.cell))
    elif args.phase == "dataset":
        print(dataset())
    else:
        print(remaining())


if __name__ == "__main__":
    guarded(main)
