"""P-1 development seed, cap and token-match qualification."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import islice

from .derived_setup import read
from .episodes import Settings
from .matharena_score import FAILURES, ScoringHold, enforce_failure_limit, gold_ready
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .smoke import TASK_CONTEXT, collect, measured, qualified_engine, qualify_caps, summarize
from .tasks import ARXIVMATH_TRAINING, load_problems, scorable_t2_tests, stable_seed, t2_exclusions
from .token_match import freeze_token_match

PLAN = ROOT / "plan/pilot"
OUT = ROOT / "results/pilot/seed"
QWEN_T1_RETRY_LIMITS = {"I3": 4096, "I4": 6144}


def dev(dataset):
    problems = list(islice(load_problems(dataset, "dev"), 200))
    excluded = t2_exclusions()["sets"][f"{dataset}/dev"]["excluded"] if dataset == ARXIVMATH_TRAINING else 0
    assert len(problems) == 200 - excluded
    return problems


def eligible(summary, task=None, final_cap=None):
    within_cap_rule = summary["readout_cut"] < 0.05 or (task == "T2" and final_cap == 8192)
    lower = 0.05 if task == "T2" else 0.20
    return lower <= summary["em"] <= 0.80 and within_cap_rule


def single(engine, dataset, directory):
    problems = dev(dataset)
    cap = 512 if problems[0].task == "T1" else 1024
    base = Settings("I0", final_cap=cap, seed=stable_seed(SEED, dataset, "P-1"))
    path = directory / dataset / "I0.json"
    settings, summary, attempts = qualify_caps(engine, problems, base, path)
    return path, settings, summary, attempts


def choose_dataset(engine, directory, task, scores):
    if task == "T1":
        scores["musique"] = single(engine, "musique", directory)[2]["em"]
        return "musique" if 0.20 <= scores["musique"] <= 0.80 else "hotpot"
    scores["apps"] = single(engine, "apps", directory)[2]["em"]
    if not 0.20 <= scores["apps"] <= 0.80:
        scores["apps_intro"] = single(engine, "apps_intro", directory)[2]["em"]
        if 0.20 <= scores["apps_intro"] <= 0.80:
            return "apps_intro"
    return "apps"


def measure_math_row(engine, problems, settings, path):
    if path.is_file():
        return measured(engine, problems, settings, path)

    # Keep every problem's requests together and retain completed batches across GPU holds.
    samples = settings.agents * settings.rounds + 1 if settings.arm == "I1" else settings.vote_samples or 1
    batch_size = max(16, (64 + samples - 1) // samples)
    directory = path.parent / f"{path.stem}_batches"
    episodes, warmups, batches = [], [], []
    counts = Counter()
    wall_seconds = checker_seconds = 0.0
    for first in range(0, len(problems), batch_size):
        group = problems[first:first + batch_size]
        batch = directory / f"{first:04d}.json"
        if not batch.is_file():
            collect(engine, group, settings, batch)
        saved = read(batch)
        if (saved["settings"] != settings.__dict__ or saved["inference_stack"] != engine.stack
                or [row["problem"] for row in saved["episodes"]] != [problem.id for problem in group]):
            raise ValueError(f"Saved P-1 batch differs at {batch}")
        batches.append(batch)
        episodes.extend(saved["episodes"])
        warmups.extend(saved["prefix_warmups"])
        counts.update(saved["summary"]["matharena"])
        wall_seconds += saved["summary"]["wall_seconds"]
        checker_seconds += saved["summary"]["checker_wall_seconds"]

    summary = summarize(episodes, warmups, wall_seconds=wall_seconds)
    summary["matharena"] = {key: counts[key] for key in ("answers", *FAILURES)}
    summary["checker_wall_seconds"] = checker_seconds
    write_json(path, {"settings": settings.__dict__, "summary": summary, "episodes": episodes,
                      "runtime_rubric": None, "inference_stack": engine.stack, "auxiliary": None,
                      "prefix_warmups": warmups, "problem_batch_size": batch_size})
    for batch in batches:
        batch.unlink()
    directory.rmdir()
    print(path.relative_to(ROOT), summary, flush=True)
    enforce_failure_limit(summary["matharena"], path)
    return summary


def screen_dataset(engine, model, dataset, task, datasets, directory):
    folder = directory / dataset
    problems = dev(dataset)
    single_path, base, seed_summary, final_attempts = single(engine, dataset, directory)
    configured = model != "qwen35_9b"
    post_cap = datasets["post_caps"][task] if configured else 128
    board_a = replace(base, arm="I5", post_cap=post_cap)
    board_paths = {"a": folder / "I5_a.json"}
    board_a, summary_a, attempts_a = qualify_caps(engine, problems, board_a, board_paths["a"],
                                                  swarm_posts=not configured)
    if not configured:
        datasets.setdefault("post_caps", {})[task] = board_a.post_cap
    board_settings = {"a": board_a}
    placement = "a"
    attempts = {"a": attempts_a}
    readout_caps = {}
    if task == "T1":
        board_paths["b"] = folder / "I5_b.json"
        alternative = replace(board_a, placement="b")
        alternative, summary_b, attempts["b"] = qualify_caps(engine, problems, alternative, board_paths["b"])
        board_settings["b"] = alternative
        if not configured:
            datasets["T1_placement"] = "b" if summary_b["em"] >= summary_a["em"] - 0.02 else "a"
            datasets["T1_placement_dev_em"] = {"a": summary_a["em"], "b": summary_b["em"]}
        placement = datasets["T1_placement"]
        share, _, _ = qualify_caps(engine, problems, replace(base, arm="I0-share"), folder / "I0-share.json")
        readout_caps["I0-share"] = share.final_cap
    samples = freeze_token_match(model, dataset, single_path, board_paths[placement], provisional=False)
    matched = read(board_paths[placement])["summary"]["mean_episode_completion_tokens"]
    measure = measure_math_row if task == "T2" else measured
    controls = (replace(base, arm="I0-think", think_cap=max(1, round(matched))),
                replace(base, arm="I0-think-long"), replace(base, arm="I1"),
                replace(base, arm="I1-tok", vote_samples=samples))
    for current in controls:
        try:
            measure(engine, problems, current, folder / f"{current.arm}.json")
        except ScoringHold as error:
            print(error, flush=True)
    for key, board in board_settings.items():
        try:
            other, _, _ = qualify_caps(engine, problems, replace(board, arm="I5-nc"), folder / f"I5-nc_{key}.json")
        except ScoringHold as error:
            print(error, flush=True)
            continue
        if key == placement:
            readout_caps["I5-nc"] = other.final_cap

    baselines = {}
    held_baselines = {}
    if model in ("qwen35_9b", "gemma4_12b") or task == "T1":
        for arm in ("I2", "I3", "I4"):
            try:
                cap, result, cap_attempts = qualify_caps(engine, problems, replace(base, arm=arm, post_cap=128),
                                                         folder / f"{arm}_cap.json", baseline_turns=True,
                                                         measure=measure)
            except ScoringHold as error:
                held_baselines[arm] = str(error)
                print(error, flush=True)
                continue
            baselines[arm] = {"post_cap": cap.post_cap, "final_cap": cap.final_cap, "attempts": cap_attempts,
                              "turn_cut": result["baseline_turn_cut"], "readout_cut": result["readout_cut"]}
    chosen = board_settings[placement]
    return {"dataset": dataset, "problems": len(problems),
            "eligible": eligible(seed_summary, task, base.final_cap),
            "seed_em": seed_summary["em"], "seed_cut": seed_summary["readout_cut"],
            "post_cap": chosen.post_cap, "final_cap": chosen.final_cap, "placement": placement,
            "single_final_cap": base.final_cap, "vote_samples": samples, "baselines": baselines,
            "held_baselines": held_baselines,
            "think_cap": max(1, round(matched)), "readout_caps": readout_caps,
            "single_attempts": final_attempts, "swarm_attempts": attempts}


def matharena_tests(engine, directory, caps):
    for dataset in scorable_t2_tests():
        problems = list(load_problems(dataset, "test"))
        base = Settings("I0", final_cap=caps["single_final_cap"], seed=stable_seed(SEED, dataset, "P-1"))
        settings = (base, replace(base, arm="I1-tok", vote_samples=caps["vote_samples"]),
                    replace(base, arm="I5", post_cap=caps["post_cap"], final_cap=caps["final_cap"]))
        for current in settings:
            try:
                measure_math_row(engine, problems, current, directory / dataset / f"{current.arm}.json")
            except ScoringHold as error:
                print(error, flush=True)


def retry_qwen_t1_turn_caps():
    model = "qwen35_9b"
    path = PLAN / "caps" / f"{model}.json"
    caps = read(path)
    t1 = caps["T1"]
    baselines = t1["baselines"]
    pending = [arm for arm, limit in QWEN_T1_RETRY_LIMITS.items()
               if baselines[arm]["turn_cut"] >= 0.05 and baselines[arm]["post_cap"] < limit]
    if not pending:
        return
    problems = dev(t1["dataset"])
    directory = OUT / model / t1["dataset"]
    engine = qualified_engine(model, prefix_cache=True, max_context=TASK_CONTEXT["T1"])
    try:
        for arm in pending:
            output = directory / f"{arm}_cap.json"
            old_settings = Settings(**read(output)["settings"])
            settings, summary, attempts = qualify_caps(
                engine, problems, old_settings, output, baseline_turns=True,
                baseline_turn_limit=QWEN_T1_RETRY_LIMITS[arm])
            row = baselines[arm]
            row.update(post_cap=settings.post_cap, final_cap=settings.final_cap,
                       attempts=list(dict.fromkeys(row["attempts"] + attempts)),
                       turn_cut=summary["baseline_turn_cut"], readout_cut=summary["readout_cut"])
            write_json(path, caps)
    finally:
        engine.close()


def run_seed(model):
    assert (ROOT / "results/preflight" / f"{model}.json").is_file()
    directory = OUT / model
    selection = PLAN / "datasets.json"
    first_base = model == "qwen35_9b"
    checkpoint = directory / "progress.json"
    progress = read(checkpoint) if checkpoint.is_file() else {}
    if progress:
        datasets = progress["datasets"]
    elif first_base:
        datasets = {"T2": ARXIVMATH_TRAINING, "screen_scores": {},
                    "apps_interview_screen": "200-item split unavailable"}
    else:
        datasets = read(selection)
    caps = progress.get("caps", {})
    engines = progress.get("engines", {})
    held = progress.get("held_tasks", {})
    completed = progress.get("completed", [])
    for task in ("T1", "T2", "T4"):
        if task in completed:
            continue
        if task == "T2" and not gold_ready():
            held[task] = "A18 frozen gold exclusions"
            continue
        engine = qualified_engine(model, prefix_cache=True, max_context=TASK_CONTEXT[task])
        try:
            if first_base and task != "T2":
                datasets[task] = choose_dataset(engine, directory, task, datasets["screen_scores"])
            caps[task] = screen_dataset(engine, model, datasets[task], task, datasets, directory)
            write_json(PLAN / "caps" / f"{model}.json", caps)
            engines[task] = {"load_seconds": engine.load_seconds, "inference_stack": engine.stack}
            if task == "T2":
                matharena_tests(engine, directory, caps[task])
        except ScoringHold as error:
            held[task] = str(error)
            print(error, flush=True)
        finally:
            engine.close()
        completed.append(task)
        write_json(checkpoint, {"datasets": datasets, "caps": caps, "engines": engines,
                                "held_tasks": held, "completed": completed})
    if first_base:
        write_json(selection, datasets)
    write_json(directory / "complete.json", {"model": model, "engines": engines, "tasks": list(caps),
                                             "held_tasks": held})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--retry-t1-turn-caps", action="store_true")
    args = parser.parse_args()
    if args.retry_t1_turn_caps:
        if args.model != "qwen35_9b":
            parser.error("The T1 cap retry is for qwen35_9b")
        retry_qwen_t1_turn_caps()
    else:
        run_seed(args.model)


if __name__ == "__main__":
    guarded(main)
