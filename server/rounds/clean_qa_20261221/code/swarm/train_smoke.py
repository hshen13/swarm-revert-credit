"""Stage 0 rollout, PPO updates, vLLM reload, and development replay."""
import argparse
from dataclasses import asdict, replace
from itertools import islice
import json
import subprocess
import sys

from .episodes import Settings
from .derived_credit import CreditFeatures
from .derived_setup import setup_record, smoke_setup
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .smoke import TASK_CONTEXT, collect, problems_for, qualified_engine
from .tasks import load_problems, stable_seed
from .token_match import plan_path
from .train_rollout import DERIVED_VARIANTS, STRUCTURES, finish_score, rollout, runtime_rubric

RESULTS = ROOT / "results/smoke/training"
ADAPTERS = ROOT / "adapters/smoke"


def load_calibration(record, calibration):
    outcomes = record.get("counterfactuals", {})
    vectors = record["vectors"]
    calibration.observe([CreditFeatures(**vectors[key]) if vectors[key] is not None else None for key in outcomes],
                        [row["c_sub"] for row in outcomes.values()])
    if record["calibration_sample"]["refit"]:
        calibration.refit()


def smoke_training(model, dataset, arm, rate, baseline_cap, variant, part2=False):
    assert (ROOT / "results/preflight" / f"{model}.json").is_file()
    root = (ROOT / "results/smoke_part2/training" if part2 else RESULTS) / model / dataset / arm
    adapter_root = (ROOT / "adapters/smoke_part2" if part2 else ADAPTERS) / model / dataset / arm
    toy_variant = arm == "OURS" and variant != "full"
    context = TASK_CONTEXT["T1"] if part2 else 16384
    if arm == "OURS":
        root /= variant
        adapter_root /= variant
    tasks = list(islice(load_problems(dataset, "train"), 1 if toy_variant else 4))
    dev = problems_for(dataset, 2 if toy_variant else 8)
    seed = stable_seed(SEED, model, dataset, "training-smoke")
    caps = json.loads((ROOT / "plan/smoke_caps" / model / f"{dataset}.json").read_text())
    vote_samples = None
    final_cap = caps["swarm_final_cap"]
    post_cap = caps["swarm_post_cap"]
    if STRUCTURES[arm] in caps["baselines"]:
        baseline = caps["baselines"][STRUCTURES[arm]]
        final_cap = baseline["final_cap"]
        post_cap = baseline["post_cap"] if baseline_cap is None else baseline_cap
    if arm == "R1":
        plan = json.loads(plan_path(model, dataset, provisional=True).read_text())
        vote_samples = plan["samples"]
        final_cap = plan["i0_completion_cap"]
    base = Settings("I5", post_cap=post_cap, final_cap=final_cap, seed=seed, vote_samples=vote_samples)
    calibration = costs = weights = None
    if arm == "OURS":
        calibration, costs, weights = smoke_setup(model, dataset, variant)
        write_json(root / "provisional_settings.json", setup_record(calibration, costs, weights))
    previous = None
    prior_posts, prior_measured = 0, 0
    steps = 1 if toy_variant else 2
    for step in range(steps):
        run_dir = root / f"update_{step + 1}"
        adapter = adapter_root / f"update_{step + 1}"
        action_file = run_dir / "actions.json"
        rollout_file = run_dir / "rollouts.json"
        supervised_file = run_dir / "supervised_judge.json"
        if not rollout_file.is_file():
            problems = tasks[step * 2 : (step + 1) * 2]
            lookup = {p.id: p for p in problems}
            rollout_seed = stable_seed(seed, "rollout", step)
            engine = qualified_engine(model, prefix_cache=True, adapter_path=previous, max_context=context)
            try:
                episodes, actions, extra = rollout(
                    engine, problems, base, arm, step / 2, rollout_seed,
                    calibration=calibration, costs=costs, round_weights=weights, variant=variant,
                    counterfactual_repeats=4 if arm == "OURS" else 1,
                    prior_posts=prior_posts, prior_measured=prior_measured,
                )
                rows = []
                for episode in episodes:
                    calls = episode.calls
                    start, end = min(c["start"] for c in calls), max(c["end"] for c in calls)
                    rows.append({
                        "episode": episode.key, "problem": episode.task.id, "layout": episode.settings.engine,
                        "score": finish_score(lookup[episode.task.id], episode), "answer": episode.answer,
                        "distinct_vote_outputs": episode.vote_distinct, "calls": calls,
                        "stopped_round": episode.stopped_round, "board_probabilities": episode.board_probabilities,
                        "kept_posts": [post[:2] for post in episode.kept_posts] if arm == "OURS" else None,
                        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                        "cached_prompt_tokens": sum(c["cached_prompt_tokens"] for c in calls),
                        "completion_tokens": sum(c["completion_tokens"] for c in calls),
                        "wall_seconds": end - start, "gpu_seconds": end - start,
                    })
                write_json(action_file, [asdict(action) for action in actions])
                if "supervised_judge_calls" in extra:
                    write_json(supervised_file, extra.pop("supervised_judge_calls"))
                write_json(rollout_file, {"episodes": rows, "extras": extra, "vote_samples": vote_samples,
                                          "load_seconds": engine.load_seconds, "inference_stack": engine.stack})
            finally:
                engine.close()
        elif arm == "OURS":
            extra = json.loads(rollout_file.read_text())["extras"]
            load_calibration(extra, calibration)
        if arm == "OURS":
            prior_posts += extra["calibration_sample"]["eligible_posts"]
            prior_measured += extra["calibration_sample"]["sampled_posts"]
        if not (adapter / "step.json").is_file():
            command = [sys.executable, "-m", "swarm.train_step", model, str(action_file), str(adapter),
                       "--learning-rate", str(rate), "--seed", str(stable_seed(seed, step, "update"))]
            if previous is not None:
                command.extend(("--previous", str(previous)))
            if step == steps - 1:
                command.append("--skip-optimizer-state")
            if supervised_file.is_file():
                command.extend(("--judge-targets", str(supervised_file)))
            subprocess.run(command, check=True)
        previous = adapter
    evaluation = root / "adapter_eval.json"
    if not evaluation.is_file():
        engine = qualified_engine(model, prefix_cache=True, adapter_path=previous, max_context=context)
        try:
            layout = "E2" if arm == "OURS" and variant == "baseline-layout" else base.engine
            collect(engine, dev, replace(base, arm=STRUCTURES[arm], engine=layout, seed=stable_seed(seed, "smoke-eval")),
                    evaluation, frozen_workers=arm == "R3",
                    rubric_policy=runtime_rubric(arm, variant, calibration, costs, weights))
        finally:
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("dataset", choices=("musique", "hotpot", "math"))
    parser.add_argument("arm", choices=STRUCTURES)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--baseline-cap", type=int)
    parser.add_argument("--variant", choices=DERIVED_VARIANTS, default="full")
    parser.add_argument("--part2", action="store_true")
    args = parser.parse_args()
    smoke_training(args.model, args.dataset, args.arm, args.learning_rate, args.baseline_cap, args.variant, args.part2)



if __name__ == "__main__":
    guarded(main)
