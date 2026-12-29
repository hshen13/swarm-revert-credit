"""Run the baseline learning-rate and cost pilots authorized by A13."""
import argparse
from dataclasses import asdict, replace
from itertools import islice
from math import ceil
import subprocess
import sys
from time import monotonic

from .derived_setup import read
from .episodes import Settings
from .pilot_seed import PLAN, dev
from .runtime import ROOT, SEED, guarded, write_json
from .smoke import TASK_CONTEXT, collect, qualified_engine
from .tasks import load_problems, stable_seed
from .train_rollout import STRUCTURES, rollout

OUT = ROOT / "results/pilot/training"
ADAPTERS = ROOT / "adapters/pilot/training"
BASES = ("qwen35_9b", "gemma4_12b")
TASKS = ("T1", "T2", "T4")
ARMS = tuple(arm for arm in STRUCTURES if arm != "OURS")
RATES = (1e-5, 2e-5, 5e-5)
EPISODES_PER_PROBLEM = 4
PROBLEMS_PER_UPDATE = 6
BASELINE_PROBLEMS_PER_UPDATE = 8


def project_run_seconds(counted, training, episodes, updates):
    updates_per_run = 800 // (BASELINE_PROBLEMS_PER_UPDATE * EPISODES_PER_PROBLEM)
    projected = 800 * (counted - training) / episodes + updates_per_run * training / updates
    return projected, min(10800, 1800 * ceil(projected / 1800))


def structure_settings(caps, arm, seed):
    post_cap = caps["post_cap"]
    final_cap = caps["final_cap"]
    if arm in caps["baselines"]:
        baseline = caps["baselines"][arm]
        post_cap = baseline["post_cap"]
        final_cap = baseline["final_cap"]
    if arm in ("I0", "I0-share", "I0-think", "I0-think-long", "I1", "I1-tok"):
        final_cap = caps["single_final_cap"]
    final_cap = caps["readout_caps"].get(arm, final_cap)
    return Settings(arm, post_cap=post_cap, final_cap=final_cap, seed=seed,
                    placement=caps["placement"], vote_samples=caps["vote_samples"],
                    think_cap=caps["think_cap"])


def call_usage(calls):
    return {name: sum(call[name] for call in calls)
            for name in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}


def call_span(calls):
    return max(call["end"] for call in calls) - min(call["start"] for call in calls) if calls else 0.0


def rollout_record(episodes, extra, engine, peak):
    rows = []
    for episode in episodes:
        calls = episode.calls
        elapsed = call_span(calls)
        rows.append({"episode": episode.key, "problem": episode.task.id,
                     "score": extra["episode_scores"][episode.key], "answer": episode.answer,
                     "distinct_vote_outputs": episode.vote_distinct, "calls": calls, **call_usage(calls),
                     "wall_seconds": elapsed, "gpu_seconds": elapsed})
    policy = [call for row in rows for call in row["calls"]]
    judges = extra.get("judge_calls", [])
    reruns = list(extra.get("masked_calls", []))
    for counterfactual in extra.get("counterfactuals", {}).values():
        for branch in ("with", "substitute"):
            reruns.extend(call for replay in counterfactual[branch] for call in replay["calls"])
    calls = policy + judges + reruns
    assert len({call["seed"] for call in calls}) == len(calls)
    stages = {"generation": policy, "judges": judges, "reruns": reruns}
    return {"episodes": rows, "extras": extra, "load_seconds": engine.load_seconds,
            "inference_stack": engine.stack, "serving_gpu_bytes": peak,
            "cost": {name: {"gpu_seconds": call_span(calls), **call_usage(calls)}
                     for name, calls in stages.items()}}


def update_batch(model, arm, problems, settings, progress, rate, seed, folder, adapter, previous):
    rollout_file = folder / "rollout.json"
    actions_file = folder / "actions.json"
    step_file = adapter / "step.json"
    if not rollout_file.is_file():
        import torch

        context = TASK_CONTEXT[problems[0].task]
        engine = qualified_engine(model, prefix_cache=True, max_context=context, adapter_path=previous)
        try:
            episodes, actions, extra = rollout(engine, problems, settings, arm, progress, seed,
                                               counterfactual_repeats=4)
            available, total = torch.cuda.mem_get_info()
            record = rollout_record(episodes, extra, engine, total - available)
            write_json(actions_file, [asdict(action) for action in actions])
            write_json(rollout_file, record)
        finally:
            engine.close()
    if not step_file.is_file():
        command = [sys.executable, "-m", "swarm.train_step", model, str(actions_file), str(adapter),
                   "--learning-rate", str(rate), "--seed", str(stable_seed(seed, "update"))]
        if previous is not None:
            command.extend(("--previous", str(previous)))
        started = monotonic()
        subprocess.run(command, check=True)
        step = read(step_file)
        step["subprocess_seconds"] = monotonic() - started
        write_json(step_file, step)
    return rollout_file, step_file


def evaluate(model, arm, problems, settings, path, adapter):
    if path.is_file():
        return read(path)["summary"]
    context = TASK_CONTEXT[problems[0].task]
    engine = qualified_engine(model, prefix_cache=True, max_context=context, adapter_path=adapter)
    try:
        return collect(engine, problems, settings, path, frozen_workers=arm == "R3",
                       job_load_seconds=engine.load_seconds)
    finally:
        engine.close()


def totals(model, arm, source_pairs):
    phases = {name: 0.0 for name in ("generation", "judges", "reruns", "training", "loading", "checkpoint_io")}
    paths, episodes, actions, signal_actions = [], 0, 0, 0
    peak_train, peak_serve = 0, 0
    for rollout_file, step_file in source_pairs:
        record, step = read(rollout_file), read(step_file)
        paths.extend((str(rollout_file.relative_to(ROOT)), str(step_file.relative_to(ROOT))))
        for name, cost in record["cost"].items():
            phases[name] += cost["gpu_seconds"]
        phases["training"] += step["gpu_seconds"]
        phases["loading"] += record["load_seconds"] + step["load_seconds"]
        phases["checkpoint_io"] += max(0.0, step["seconds_in_step_process"] - step["load_seconds"] - step["gpu_seconds"])
        episodes += len(record["episodes"])
        actions += step["actions"]
        signal_actions += step["nonzero_trained_actions"]
        peak_train = max(peak_train, step["peak_gpu_bytes"])
        peak_serve = max(peak_serve, record["serving_gpu_bytes"])
    counted = sum(phases[name] for name in ("generation", "judges", "reruns", "training"))
    measured = sum(phases.values())
    result = {"episodes": episodes, "actions": actions, "nonzero_advantage_actions": signal_actions,
              "counted_gpu_seconds": counted, "phase_seconds": phases,
              "phase_shares": {name: value / measured for name, value in phases.items()},
              "signal_actions_per_gpu_hour": 3600 * signal_actions / measured,
              "peak_training_gpu_bytes": peak_train, "peak_serving_gpu_bytes": peak_serve, "sources": paths}
    if arm == "R4":
        model_bytes = read(ROOT / "results/pilot/speed" / model / "model_constants.json")["weight_bytes"]
        from safetensors import safe_open

        with safe_open(source_pairs[-1][1].parent / "adapter_model.safetensors", framework="pt") as tensors:
            parameters = (tensors.get_tensor(key) for key in tensors.keys())
            parameter_bytes = sum(tensor.numel() * tensor.element_size() for tensor in parameters)
        result["mappa_weights"] = {"agents": 4, "independent_adapter_bytes": 4 * parameter_bytes,
                                   "shared_base_and_independent_adapters_bytes": model_bytes + 4 * parameter_bytes,
                                   "independent_base_weight_bytes": 4 * model_bytes, "card_bytes": 80_000_000_000}
    return result


def pilot(phase, model, task, arm, rate):
    assert (ROOT / "results/preflight" / f"{model}.json").is_file()
    caps = read(PLAN / "caps" / f"{model}.json")[task]
    if not caps["eligible"]:
        raise ValueError(f"{model} {task} did not pass the P-1 seed and cap rules")
    dataset = caps["dataset"]
    slug = f"{rate:.0e}" if phase == "P4" else arm
    folder = OUT / phase / model / task / slug
    adapters = ADAPTERS / phase / model / task / slug
    summary = folder / "summary.json"
    if summary.is_file():
        return

    count = 200 if phase == "P4" else 48
    problem_count = count // EPISODES_PER_PROBLEM
    problems = list(islice(load_problems(dataset, "train"), problem_count))
    assert len(problems) == problem_count
    seed = stable_seed(SEED, dataset, phase)
    settings = structure_settings(caps, STRUCTURES[arm], seed)
    if phase == "P4":
        development = dev(dataset)
        eval_settings = replace(settings, seed=stable_seed(seed, "development"))
        before = evaluate(model, arm, development, eval_settings, folder / "before.json", None)
    previous = None
    inputs = []
    for index in range(0, problem_count, PROBLEMS_PER_UPDATE):
        step_name = f"update_{index // PROBLEMS_PER_UPDATE + 1:04d}"
        adapter = adapters / step_name
        batch_seed = stable_seed(seed, step_name)
        inputs.append(update_batch(model, arm, problems[index:index + PROBLEMS_PER_UPDATE], settings,
                                   index / problem_count, rate, batch_seed, folder / step_name, adapter, previous))
        previous = adapter
    result = {"phase": phase, "model": model, "task": task, "dataset": dataset, "arm": arm,
              "learning_rate": rate, **totals(model, arm, inputs)}
    assert result["episodes"] == count
    if phase == "P4":
        after = evaluate(model, arm, development, eval_settings, folder / "after.json", previous)
        result.update(before=before, after=after)
    elif arm == "R2":
        projected, equal_run = project_run_seconds(result["counted_gpu_seconds"], result["phase_seconds"]["training"],
                                                   count, len(inputs))
        result.update(projected_800_episode_gpu_seconds=projected,
                      equal_run_gpu_seconds=equal_run)
    write_json(summary, result)


def cost_cells(model):
    from .smoke_part2 import PLAN as SMOKE_PLAN, arm_ready

    caps = read(PLAN / "caps" / f"{model}.json")
    for task in TASKS:
        if task in caps and caps[task]["eligible"]:
            # A04's full arm comparison is on Qwen T1. A13 also needs an R2
            # calibration for each other eligible base and task.
            arms = ("R2", *(arm for arm in ARMS if arm != "R2")) if (model, task) == (BASES[0], TASKS[0]) else ("R2",)
            for arm in arms:
                if ((SMOKE_PLAN / f"{arm}.exit").is_file() or (SMOKE_PLAN / "cap_reached.json").is_file()) and not arm_ready(arm):
                    continue
                if not (OUT / "P5" / model / task / arm / "summary.json").is_file():
                    yield task, arm


def select_rate():
    paths = [OUT / "P4/qwen35_9b/T1" / f"{rate:.0e}" / "summary.json" for rate in RATES]
    runs = [read(path) for path in paths]
    chosen = min(runs, key=lambda row: (-row["after"]["em"], row["learning_rate"]))
    write_json(PLAN / "learning_rate.json", {
        "learning_rate": chosen["learning_rate"],
        "development_em": {str(row["learning_rate"]): row["after"]["em"] for row in runs},
        "sources": [str(path.relative_to(ROOT)) for path in paths],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("P4", "P5", "select-rate", "next-cost-cell"))
    parser.add_argument("--model", choices=BASES, default=BASES[0])
    parser.add_argument("--task", choices=TASKS, default=TASKS[0])
    parser.add_argument("--arm", choices=ARMS, default="R2")
    parser.add_argument("--learning-rate", type=float, choices=RATES)
    args = parser.parse_args()
    if args.phase == "select-rate":
        select_rate()
        return
    if args.phase == "next-cost-cell":
        candidate = next(cost_cells(args.model), ())
        print(*candidate)
        return
    if args.phase == "P4":
        if (args.model, args.task, args.arm) != (BASES[0], TASKS[0], "R2") or args.learning_rate is None:
            parser.error("P-4 requires qwen35_9b T1 R2 and one registered learning rate")
        rate = args.learning_rate
    else:
        if args.learning_rate is not None:
            parser.error("P-5 uses the P-4 learning rate")
        rate = read(PLAN / "learning_rate.json")["learning_rate"]
    pilot(args.phase, args.model, args.task, args.arm, rate)


if __name__ == "__main__":
    guarded(main)
