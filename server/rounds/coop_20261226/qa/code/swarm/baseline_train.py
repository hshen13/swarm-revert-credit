"""Resume one equal-time baseline training run and its evaluations."""
import argparse
from random import Random
from time import monotonic

from .baseline_eval import OUT, SUBSETS, evaluation, evaluation_sets
from .derived_setup import read
from .pilot_seed import PLAN
from .pilot_training import (ARMS, BASES, BASELINE_PROBLEMS_PER_UPDATE, OUT as PILOT_TRAINING, TASKS,
                             structure_settings, update_batch)
from .runtime import ROOT, SEED, guarded, write_json
from .tasks import load_problems, stable_seed
from .train_rollout import STRUCTURES

CHECKPOINTS = (0, 25, 50, 75, 100)
ADAPTERS = ROOT / "adapters/baselines"
COUNTED_PHASES = ("generation", "judges", "reruns", "training")


def train_link(model, task, arm, seed, time_slice):
    deadline = monotonic() + time_slice
    assert (ROOT / "results/preflight" / f"{model}.json").is_file()
    caps = read(PLAN / "caps" / f"{model}.json")[task]
    if not caps["eligible"] or (seed != 0 and model != BASES[0]):
        raise ValueError(f"Ineligible baseline run {model} {task} {arm} seed={seed}")
    for dataset in evaluation_sets(task, caps):
        subset = SUBSETS / model / task / f"{dataset}.json"
        if not subset.is_file():
            raise FileNotFoundError(f"Freeze untrained I1-tok misses before trained evaluation: {subset}")

    target = read(PILOT_TRAINING / "P5" / model / task / "R2/summary.json")["equal_run_gpu_seconds"]
    rate = read(PLAN / "learning_rate.json")["learning_rate"]
    relative = model, task, f"seed_{seed}", arm
    folder = OUT.joinpath(*relative)
    adapters = ADAPTERS.joinpath(*relative)
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        return True

    progress_path = folder / "progress.json"
    run = {"model": model, "task": task, "arm": arm, "seed": seed, "learning_rate": rate,
           "target_gpu_seconds": target, "dataset": caps["dataset"], "structure": STRUCTURES[arm]}
    if progress_path.is_file():
        state = read(progress_path)
        assert state["run"] == run
    else:
        state = {"run": run, "counted_gpu_seconds": 0.0, "training_problems": 0, "training_episodes": 0,
                 "trained_actions": 0, "nonzero_trained_actions": 0, "peak_training_gpu_bytes": 0,
                 "peak_serving_gpu_bytes": 0, "phase_seconds": dict.fromkeys((*COUNTED_PHASES, "loading",
                                                                            "checkpoint_io"), 0.0),
                 "checkpoints": [], "updates": []}

    problems = list(load_problems(caps["dataset"], "train"))
    training_seed = stable_seed(SEED, task, seed, "baseline-train")
    Random(training_seed).shuffle(problems)
    structure = run["structure"]
    train_settings = structure_settings(caps, structure, training_seed)
    dev_settings = structure_settings(caps, structure, stable_seed(SEED, task, "baseline-development"))
    previous = adapters / state["updates"][-1]["name"] if state["updates"] else None
    for mark in CHECKPOINTS[len(state["checkpoints"]):]:
        boundary = target * mark / 100
        while state["counted_gpu_seconds"] < boundary:
            if monotonic() >= deadline:
                return False
            index = state["training_problems"]
            batch = [problems[i % len(problems)] for i in range(index, index + BASELINE_PROBLEMS_PER_UPDATE)]
            name = f"update_{len(state['updates']) + 1:04d}"
            adapter = adapters / name
            rollout_file, step_file = update_batch(model, arm, batch, train_settings,
                                                  state["counted_gpu_seconds"] / target, rate,
                                                  stable_seed(training_seed, name), folder / name, adapter, previous)
            record, step = read(rollout_file), read(step_file)
            phases = state["phase_seconds"]
            for phase, cost in record["cost"].items():
                phases[phase] += cost["gpu_seconds"]
            phases["training"] += step["gpu_seconds"]
            phases["loading"] += record["load_seconds"] + step["load_seconds"]
            phases["checkpoint_io"] += max(0.0, step["seconds_in_step_process"] - step["load_seconds"]
                                          - step["gpu_seconds"])
            state["counted_gpu_seconds"] = sum(phases[phase] for phase in COUNTED_PHASES)
            state["training_problems"] += len(batch)
            state["training_episodes"] += len(record["episodes"])
            state["trained_actions"] += step["actions"]
            state["nonzero_trained_actions"] += step["nonzero_trained_actions"]
            state["peak_training_gpu_bytes"] = max(state["peak_training_gpu_bytes"], step["peak_gpu_bytes"])
            state["peak_serving_gpu_bytes"] = max(state["peak_serving_gpu_bytes"], record["serving_gpu_bytes"])
            state["updates"].append({"name": name, "rollout": str(rollout_file.relative_to(ROOT)),
                                     "step": str(step_file.relative_to(ROOT)),
                                     "counted_gpu_seconds": state["counted_gpu_seconds"],
                                     "training_episodes": state["training_episodes"],
                                     "trained_actions": state["trained_actions"]})
            write_json(progress_path, state)
            previous = adapter

        destination = folder / "development" / f"{mark:03d}"
        result = evaluation(model, caps["dataset"], "dev", dev_settings, destination, adapter=previous,
                            frozen_workers=arm == "R3", deadline=deadline)
        if result is None:
            return False
        assert result["problems"] == 200
        state["checkpoints"].append({"percent": mark, "target_gpu_seconds": boundary,
                                     "counted_gpu_seconds": state["counted_gpu_seconds"],
                                     "training_episodes": state["training_episodes"],
                                     "trained_actions": state["trained_actions"],
                                     "adapter": str(previous.relative_to(ROOT)) if previous else None,
                                     "evaluation": str((destination / "evaluation.json").relative_to(ROOT))})
        write_json(progress_path, state)

    tests = {}
    for dataset in evaluation_sets(task, caps):
        settings = structure_settings(caps, structure, stable_seed(SEED, task, dataset, "baseline-test"))
        destination = folder / "test" / dataset
        result = evaluation(model, dataset, "test", settings, destination, adapter=previous,
                            frozen_workers=arm == "R3", deadline=deadline)
        if result is None:
            return False
        tests[dataset] = str((destination / "evaluation.json").relative_to(ROOT))
    write_json(summary_path, {**state, "tests": tests})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=BASES)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--time-slice", type=int, required=True, choices=range(1, 6601), metavar="SECONDS")
    args = parser.parse_args()
    complete = train_link(args.model, args.task, args.arm, args.seed, args.time_slice)
    print("complete" if complete else "resume", flush=True)


if __name__ == "__main__":
    guarded(main)
