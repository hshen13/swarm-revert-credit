"""Run completed portions of stage 0 on the locked GPU."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import islice
import json
from statistics import mean
from time import monotonic

from .engine import Engine, Request
from .episodes import Settings, distinct_outputs, run
from .matharena_score import FAILURES, ScoringHold, enforce_failure_limit, is_matharena, record_timeouts, require_gold, score_answer
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .scoring import parse, score_problem
from .tasks import ARXIVMATH_TRAINING, T2_TEST_SETS, TEST_ONLY, load_problems, stable_seed
from .token_match import freeze_token_match


BASELINE_TURN_LIMITS = {"I2": 1024, "I3": 2048, "I4": 4096}
# T1 and T4 orchestrators can exceed 16K with their accumulated worker findings.
TASK_CONTEXT = {"T1": 40960, "T2": 40960, "T3": 16384, "T4": 40960}


def collect(engine, problems, settings, result_path, samples=1, measure_auxiliary=None, frozen_workers=False,
            rubric_policy=None, board_prefixes=None, job_load_seconds=None):
    started = monotonic()
    by_id = {problem.id: problem for problem in problems}
    engine.prefix_warmups.clear()
    episodes = run(engine, [p.policy_input() for p in problems], settings, samples=samples,
                   frozen_workers=frozen_workers, rubric_policy=rubric_policy, board_prefixes=board_prefixes)
    auxiliary, extra_calls = measure_auxiliary(engine, episodes, by_id) if measure_auxiliary else (None, [])
    distinct = distinct_outputs(episodes)
    episode_rows = []
    checker_counts = Counter()
    matharena = is_matharena(problems[0])
    scoring_started = monotonic()
    for episode in episodes:
        item = by_id[episode.task.id]
        answers = episode.share_answers or episode.tied_answers or (episode.answer,)
        sample_correct = None
        if matharena:
            answer_counts = Counter()
            candidates = answers
            if settings.arm == "I1-tok":
                candidates = [parse(call["text"], item.task) for call in episode.calls]
                sample_scores = [score_answer(answer, item, answer_counts) for answer in candidates]
                sample_correct = [result.equal for result in sample_scores]
                comparisons = [sample_scores[candidates.index(answer)] for answer in answers]
            else:
                comparisons = [score_answer(answer, item, answer_counts) for answer in answers]
                sample_scores = comparisons
            failed = [(result.failure, answer) for answer, result in zip(candidates, sample_scores, strict=True)
                      if result.failure]
            if failed:
                record_timeouts(result_path, engine.key, item.id, settings.arm, episode.key,
                                [answer for failure, answer in failed if failure == "timeout"],
                                other_failures=[event for event in failed if event[0] != "timeout"])
            checker_counts.update(answer_counts)
            exact = f1 = mean(result.equal for result in comparisons)
            parsable = mean(result.parsed for result in comparisons)
        else:
            scores = [score_problem(answer, item) for answer in answers]
            exact, f1 = (mean(values) for values in zip(*scores, strict=True))
            parsable = mean(answer is not None for answer in answers)
        row = {
            "problem": item.id, "episode": episode.key, "answer": episode.answer,
            "tied_answers": episode.tied_answers,
            "share_answers": episode.share_answers,
            "distinct_vote_outputs": episode.vote_distinct,
            "em": exact, "f1": f1, "parsable": parsable,
            "prompt_tokens": sum(c["prompt_tokens"] for c in episode.calls),
            "cached_prompt_tokens": sum(c["cached_prompt_tokens"] for c in episode.calls),
            "completion_tokens": sum(c["completion_tokens"] for c in episode.calls),
            "wall_seconds": max(c["end"] for c in episode.calls) - min(c["start"] for c in episode.calls),
            "gpu_seconds": max(c["end"] for c in episode.calls) - min(c["start"] for c in episode.calls),
            "distinct_outputs": distinct[item.id], "calls": episode.calls,
            "kept_posts": [post[:2] for post in episode.kept_posts] if rubric_policy else None,
            "board_probabilities": episode.board_probabilities if rubric_policy else None,
            "stopped_round": episode.stopped_round,
        }
        if sample_correct is not None:
            row["vote_sample_correct"] = sample_correct
        if matharena:
            row["matharena"] = dict(answer_counts)
        episode_rows.append(row)
    prefix_warmups = engine.prefix_warmups.copy()
    extra_calls.extend(prefix_warmups)
    scoring_seconds = monotonic() - scoring_started
    digest = summarize(episode_rows, extra_calls)
    if matharena:
        digest["matharena"] = {key: checker_counts[key] for key in ("answers", *FAILURES)}
        digest["checker_wall_seconds"] = scoring_seconds
    if job_load_seconds is not None:
        digest.update(load_seconds=job_load_seconds, evaluation_seconds=monotonic() - started)
    write_json(result_path, {
        "settings": settings.__dict__, "summary": digest, "episodes": episode_rows,
        "runtime_rubric": rubric_policy.rubric if rubric_policy else None,
        "inference_stack": engine.stack, "auxiliary": auxiliary, "prefix_warmups": prefix_warmups,
    })
    print(result_path.relative_to(ROOT), digest, flush=True)
    return digest


def summarize(episode_rows, extra_calls, wall_seconds=None):
    policy_calls = [call for row in episode_rows for call in row["calls"]]
    calls = policy_calls + extra_calls
    assert len({call["seed"] for call in calls}) == len(calls)
    if wall_seconds is None:
        wall_seconds = max(c["end"] for c in calls) - min(c["start"] for c in calls)
    digest = {
        "em": mean(row["em"] for row in episode_rows),
        "f1": mean(row["f1"] for row in episode_rows),
        "parsable": mean(row["parsable"] for row in episode_rows),
        "cut": mean(call["finish"] == "length" for call in calls),
        "mean_episode_completion_tokens": mean(row["completion_tokens"] for row in episode_rows),
        "prompt_tokens": sum(call["prompt_tokens"] for call in calls),
        "cached_prompt_tokens": sum(call["cached_prompt_tokens"] for call in calls),
        "completion_tokens": sum(call["completion_tokens"] for call in calls),
        "policy_completion_tokens": sum(call["completion_tokens"] for call in policy_calls),
        "auxiliary_completion_tokens": sum(call["completion_tokens"] for call in extra_calls),
        "wall_seconds": wall_seconds,
    }
    def is_readout(call):
        action = call["action"]
        return action.startswith(("sample:", "share:")) or action in ("aggregate", "planner:final", "pipeline:2")

    categories = {
        "post_cut": [c for c in policy_calls if c["action"].startswith("post:")],
        "readout_cut": [c for c in policy_calls if is_readout(c)],
        "baseline_turn_cut": [c for c in policy_calls if not is_readout(c)],
    }
    for field, rows in categories.items():
        digest[field] = mean(c["finish"] == "length" for c in rows) if rows else None
    digest["gpu_seconds"] = digest["wall_seconds"]
    digest["tokens_per_second"] = digest["completion_tokens"] / digest["wall_seconds"]
    return digest


def problems_for(dataset, count):
    split = "smoke" if dataset in TEST_ONLY else "dev"
    return list(islice(load_problems(dataset, split), count))


def qualified_engine(key, prefix_cache, **options):
    from gc import collect as collect_garbage
    import torch

    for attempt in range(1, 4):
        try:
            return Engine(key, prefix_cache=prefix_cache, **options)
        except RuntimeError as error:
            if "memory profiling" not in str(error).lower() or attempt == 3:
                raise
            print(f"vLLM memory profiling failed on attempt {attempt}", flush=True)
        collect_garbage()
        torch.cuda.empty_cache()


def measured(engine, problems, settings, path):
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved["settings"] != settings.__dict__:
            raise ValueError(f"Saved smoke settings differ at {path}")
        summary = saved["summary"]
    else:
        summary = collect(engine, problems, settings, path)
    if "matharena" in summary:
        enforce_failure_limit(summary["matharena"], path)
    return summary


def matched_vote(engine, key, dataset, output):
    single_path = output / f"{dataset}_I0.json"
    swarm_path = output / f"{dataset}_I5.json"
    count = freeze_token_match(key, dataset, single_path, swarm_path, provisional=True)
    settings = Settings(**json.loads(single_path.read_text())["settings"])
    measured(engine, problems_for(dataset, 8), replace(settings, arm="I1-tok", vote_samples=count),
             output / f"{dataset}_I1-tok.json")


def qualify_caps(engine, problems, settings, output, *, swarm_posts=False, baseline_turns=False,
                 baseline_turn_limit=None, measure=measured):
    attempts = []
    while True:
        path = output.parent / "cap_trials" / f"{output.stem}_post{settings.post_cap}_final{settings.final_cap}.json"
        summary = measure(engine, problems, settings, path)
        attempts.append(str(path.relative_to(ROOT)))
        turn_failed = baseline_turns and summary["baseline_turn_cut"] >= 0.05
        post_failed = swarm_posts and summary["post_cut"] >= 0.10
        readout = summary["readout_cut"]
        readout_failed = readout is not None and readout >= 0.05
        if swarm_posts:
            post_limit = 2048 if problems[0].task == "T2" else 512
        else:
            post_limit = baseline_turn_limit or BASELINE_TURN_LIMITS.get(settings.arm, settings.post_cap)
        new_post = min(post_limit, 2 * settings.post_cap) if turn_failed or post_failed else settings.post_cap
        new_final = min(8192, 2 * settings.final_cap) if readout_failed else settings.final_cap
        if (new_post, new_final) == (settings.post_cap, settings.final_cap):
            write_json(output, json.loads(path.read_text()))
            return settings, summary, attempts
        settings = replace(settings, post_cap=new_post, final_cap=new_final)


def qualified_dataset(engine, key, dataset, output, t1, legacy_output):
    problems = problems_for(dataset, 8)
    def path_for(arm):
        return output / f"{dataset}_{arm}.json"

    plan_directory = ROOT / "plan/smoke_caps" / key
    plan_path = plan_directory / f"{dataset}.json"
    final_cap = 1024 if problems[0].task in ("T2", "T4") else 512
    base = Settings("I0", final_cap=final_cap)
    hard_math = dataset in T2_TEST_SETS
    test_only = dataset in TEST_ONLY
    if test_only:
        if hard_math:
            source_dataset = ARXIVMATH_TRAINING
        elif dataset == "livecodebench":
            source_dataset = "apps"
        else:
            source_dataset = t1
        source = json.loads((plan_directory / f"{source_dataset}.json").read_text())
        base = replace(base, post_cap=source["swarm_post_cap"], final_cap=source["single_final_cap"])
        measured(engine, problems, base, path_for("I0"))
        swarm = replace(base, arm="I5", final_cap=source["swarm_final_cap"])
        board = measured(engine, problems, swarm, path_for("I5"))
    else:
        legacy_seed = legacy_output / f"{dataset}_seed.json"
        n_seed = 50 if legacy_seed.is_file() or (dataset == ARXIVMATH_TRAINING and key in (
            "qwen35_9b", "gemma4_12b")) else len(problems)
        seed, _, seed_attempts = qualify_caps(engine, problems_for(dataset, n_seed), base, path_for("seed"))
        base, _, single_attempts = qualify_caps(engine, problems, replace(base, final_cap=seed.final_cap),
                                               path_for("I0"))
        if key != "qwen35_9b":
            source = json.loads((plan_directory.parent / "qwen35_9b" / f"{dataset}.json").read_text())
            base = replace(base, post_cap=source["swarm_post_cap"])
        swarm, board, swarm_attempts = qualify_caps(engine, problems, replace(base, arm="I5"),
                                                    path_for("I5"), swarm_posts=key == "qwen35_9b")
        plan = {
            "provisional": True, "problems": len(problems), "swarm_post_cap": swarm.post_cap,
            "swarm_post_cut": board["post_cut"], "swarm_final_cap": swarm.final_cap,
            "single_final_cap": base.final_cap, "seed_attempts": seed_attempts,
            "single_attempts": single_attempts, "swarm_attempts": swarm_attempts, "baselines": {},
        }
        write_json(plan_path, plan)

    if problems[0].task == "T1":
        qualify_caps(engine, problems, replace(base, arm="I0-share"), path_for("I0-share"))
    if not hard_math:
        think_cap = max(1, round(board["mean_episode_completion_tokens"]))
        for arm in ("I0-think", "I0-think-long", "I1", "I2", "I3", "I4", "I5-nc"):
            settings = replace(base, arm=arm, think_cap=think_cap if arm == "I0-think" else None)
            baseline = arm in ("I2", "I3", "I4")
            if arm == "I5-nc":
                settings = replace(swarm, arm=arm)
            if baseline:
                if test_only:
                    caps = source["baselines"][arm]
                    settings = replace(settings, post_cap=caps["post_cap"], final_cap=caps["final_cap"])
                else:
                    settings = replace(settings, post_cap=128)
            if not test_only and arm not in ("I0-think", "I0-think-long"):
                actual, summary, attempts = qualify_caps(engine, problems, settings, path_for(arm),
                                                          baseline_turns=baseline)
                if baseline:
                    plan["baselines"][arm] = {
                        "post_cap": actual.post_cap, "final_cap": actual.final_cap,
                        "turn_cut": summary["baseline_turn_cut"], "readout_cut": summary["readout_cut"],
                        "attempts": attempts,
                    }
                    write_json(plan_path, plan)
            else:
                measured(engine, problems, settings, path_for(arm))
    matched_vote(engine, key, dataset, output)


def inference_followup(key, legacy_output):
    assert (ROOT / "results/preflight" / f"{key}.json").is_file()
    selection = legacy_output / "t1_selection.json"
    if not selection.is_file():
        qwen_selection = legacy_output.parent / "qwen35_9b" / selection.name
        write_json(selection, json.loads(qwen_selection.read_text()))
    t1 = json.loads(selection.read_text())["dataset"]
    output = legacy_output / "qualified"
    suites = [("T1", "load.json", (t1, "hiddenbench"))]
    if (ROOT / "data/livecodebench/manifest.json").is_file():
        suites.append(("T4", "coding_load.json", ("apps", "livecodebench")))
    for task, load_file, datasets in suites:
        engine = qualified_engine(key, prefix_cache=True, max_context=TASK_CONTEXT[task])
        try:
            write_json(output / load_file, {"load_seconds": engine.load_seconds, "inference_stack": engine.stack})
            for dataset in datasets:
                qualified_dataset(engine, key, dataset, output, t1, legacy_output)
        finally:
            engine.close()


def matharena_smoke(key, home, hard_only=False):
    require_gold()
    output = home / "qualified"
    caps = ROOT / "plan/smoke_caps" / key / f"{ARXIVMATH_TRAINING}.json"
    datasets = ("AIME26", "HMMT26") if hard_only else (ARXIVMATH_TRAINING, "AIME26", "HMMT26")
    engine = qualified_engine(key, prefix_cache=True, max_context=TASK_CONTEXT["T2"])
    try:
        load_file = "matharena_hard_load.json" if hard_only else "matharena_load.json"
        write_json(output / load_file, {"load_seconds": engine.load_seconds, "inference_stack": engine.stack})
        for dataset in datasets:
            try:
                qualified_dataset(engine, key, dataset, output, None, home)
            except ScoringHold as error:
                print(error, flush=True)
                if dataset == ARXIVMATH_TRAINING and not caps.is_file():
                    break
    finally:
        engine.close()


def retry_t1_pipeline(key, legacy_output):
    dataset = json.loads((legacy_output / "t1_selection.json").read_text())["dataset"]
    plan_path = ROOT / "plan/smoke_caps" / key / f"{dataset}.json"
    plan = json.loads(plan_path.read_text())
    record = plan["baselines"]["I4"]
    if record["turn_cut"] < 0.05 or record["post_cap"] != 4096:
        return
    output = legacy_output / "qualified" / f"{dataset}_I4.json"
    settings = Settings(**json.loads(output.read_text())["settings"])
    # Leave room in the 16K context for two upstream turns, the task, and the readout.
    engine = qualified_engine(key, prefix_cache=True, max_context=16384)
    try:
        actual, summary, attempts = qualify_caps(engine, problems_for(dataset, 8), settings, output,
                                                 baseline_turns=True, baseline_turn_limit=6144)
        record.update(post_cap=actual.post_cap, final_cap=actual.final_cap, turn_cut=summary["baseline_turn_cut"],
                      readout_cut=summary["readout_cut"], attempts=list(dict.fromkeys(record["attempts"] + attempts)))
        write_json(plan_path, plan)
    finally:
        engine.close()


def inference_slice(key, output):
    if not (ROOT / "results/preflight" / f"{key}.json").is_file():
        raise RuntimeError(f"{key} needs a successful CPU preflight")
    engine = qualified_engine(key, prefix_cache=True)
    try:
        warmup = monotonic()
        engine.generate([Request("warmup", "warmup", "warmup", "What is two plus two?",
                                 stable_seed(SEED, key, "warmup"), 16)], temperature=0)
        write_json(output / "load.json", {
            "load_seconds": engine.load_seconds, "warmup_seconds": monotonic() - warmup,
            "inference_stack": engine.stack,
        })
        settings = Settings(arm="I0", final_cap=1024)
        t1 = "musique"
        if key != "qwen35_9b":
            first_base = output.parent / "qwen35_9b" / "t1_selection.json"
            t1 = json.loads(first_base.read_text())["dataset"]
        if key in ("qwen35_9b", "gemma4_12b"):
            seed_result = collect(engine, problems_for("musique", 50), settings, output / "musique_seed.json")
            if key == "qwen35_9b" and not 0.20 <= seed_result["em"] <= 0.80:
                t1 = "hotpot"
                collect(engine, problems_for(t1, 50), settings, output / "hotpot_seed.json")
            elif key == "gemma4_12b":
                if t1 == "hotpot":
                    collect(engine, problems_for(t1, 50), settings, output / "hotpot_seed.json")
        write_json(output / "t1_selection.json", {"dataset": t1})
        for dataset in (t1, "hiddenbench"):
            problems = problems_for(dataset, 8)
            task_settings = replace(settings, final_cap=512)
            board = collect(engine, problems, replace(task_settings, arm="I5"), output / f"{dataset}_I5.json")
            for arm in ("I0", "I0-think", "I1", "I2", "I3", "I4", "I5-nc"):
                measure = replace(task_settings, arm=arm, think_cap=round(board["mean_episode_completion_tokens"]))
                collect(engine, problems, measure, output / f"{dataset}_{arm}.json")
            matched_vote(engine, key, dataset, output)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--follow-up", action="store_true")
    phase.add_argument("--matharena", action="store_true")
    phase.add_argument("--matharena-hard", action="store_true")
    phase.add_argument("--retry-t1-pipeline", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results/smoke/inference" / args.model
    if args.retry_t1_pipeline:
        retry_t1_pipeline(args.model, output)
    elif args.matharena or args.matharena_hard:
        matharena_smoke(args.model, output, hard_only=args.matharena_hard)
    elif args.follow_up:
        inference_followup(args.model, output)
    else:
        inference_slice(args.model, output)


if __name__ == "__main__":
    guarded(main)
