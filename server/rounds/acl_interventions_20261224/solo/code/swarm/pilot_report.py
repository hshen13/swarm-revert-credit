"""Report the A13 baseline pilots from completed artifacts."""
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from .derived_setup import read
from .information import Bootstrap
from .matharena_score import (FAILURES, TIMEOUTS, ScoringHold, checker_question, enforce_failure_limit,
                              failure_concentration, failure_limit_crossed, failure_problem_counts)
from .pilot_seed import OUT as SEED_RESULTS, PLAN
from .pilot_speed import ENGINES, ROOT_SPEED, STRUCTURES
from .pilot_training import BASES, OUT as TRAINING_RESULTS
from .runtime import ROOT, write_json
from .smoke_budget import gpu_holds
from .smoke_report import hash_file, local, matharena_exclusion_lines
from .tasks import ARXIVMATH_MONTHS, ARXIVMATH_TRAINING, T2_EXCLUSIONS, load_problems


MATH_ARMS = ("I0", "I1-tok", "I5")


def arxivmath_groups(spec, exclusions):
    eligible = [month for month in ARXIVMATH_MONTHS if exclusions[f"{month}/test"]["scorable"]]
    after_release = [month for month in eligible if f"2026-{month[-4:-2]}" > spec["release_date"][:7]]
    return {"ArXivMath pooled": eligible, "ArXivMath after release month": after_release}


def math_groups(model_specs, evaluations, smallmath_levels, exclusions):
    groups = []
    excluded_levels = Counter(smallmath_levels[problem] for problem in exclusions["smallmath/test"]["excluded_ids"])
    for model, spec in model_specs.items():
        for arm in MATH_ARMS:
            def append(name, rows, excluded):
                counts = Counter()
                for row in rows:
                    counts.update(row["matharena"])
                groups.append({"model": model, "arm": arm, "group": name, "problems": len(rows),
                               "excluded": excluded,
                               "em": mean(row["em"] for row in rows),
                               "parsable": mean(row["parsable"] for row in rows),
                               "matharena": {key: counts[key] for key in ("answers", *FAILURES)},
                               "checker_concentration": failure_concentration(counts, failure_problem_counts(rows))})

            for label, months in arxivmath_groups(spec, exclusions).items():
                if months and all((model, month, arm) in evaluations for month in months):
                    append(label, [row for month in months for row in evaluations[model, month, arm]],
                           sum(exclusions[f"{month}/test"]["excluded"] for month in months))
            if (model, "smallmath", arm) in evaluations:
                smallmath = evaluations[model, "smallmath", arm]
                for level in sorted(set(smallmath_levels.values())):
                    rows = [row for row in smallmath if smallmath_levels[row["problem"]] == level]
                    if rows:
                        append(f"SmallMath level {level}", rows, excluded_levels[level])
    return groups


def vote_miss_groups(model_specs, evaluations, smallmath_levels, exclusions):
    def interval(values, bootstrap):
        draws = values[bootstrap.draws].mean(axis=1)
        return {"mean": float(values.mean()), "ci95": np.quantile(draws, (0.025, 0.975)).tolist()}

    groups = []
    test_sets = (*ARXIVMATH_MONTHS, "AIME26", "HMMT26", "smallmath")
    levels = sorted(set(smallmath_levels.values()))
    for model, spec in model_specs.items():
        cohorts = {dataset: [dataset] for dataset in test_sets if exclusions[f"{dataset}/test"]["scorable"]}
        cohorts.update(arxivmath_groups(spec, exclusions))
        cohorts.update({f"SmallMath level {level}": ["smallmath"] for level in levels})
        level_by_group = {f"SmallMath level {level}": level for level in levels}
        for label, datasets in cohorts.items():
            if not datasets or not all((model, dataset, "I1-tok") in evaluations for dataset in datasets):
                continue
            level = level_by_group.get(label)
            rows_by_arm = {
                arm: {row["problem"]: row for dataset in datasets for row in evaluations[model, dataset, arm]
                      if level is None or smallmath_levels[row["problem"]] == level}
                for arm in MATH_ARMS if all((model, dataset, arm) in evaluations for dataset in datasets)
            }
            vote = rows_by_arm["I1-tok"]
            misses = [problem for problem, row in vote.items() if row["vote_miss"]]
            group = {"model": model, "group": label, "problems": len(vote), "vote_misses": len(misses),
                     "em": {}}
            if misses:
                bootstrap = Bootstrap.create(misses)
                scores = {}
                for arm, rows in rows_by_arm.items():
                    assert rows.keys() == vote.keys()
                    scores[arm] = np.asarray([rows[problem]["em"] for problem in bootstrap.problems])
                    group["em"][arm] = interval(scores[arm], bootstrap)
                if "I0" in scores and "I5" in scores:
                    group["I5_minus_I0"] = interval(scores["I5"] - scores["I0"], bootstrap)
            groups.append(group)
    return groups


def results():
    inputs = {}

    def load(path):
        if not path.is_file():
            return None
        inputs[local(path)] = hash_file(path)
        return read(path)

    qualification = {
        file.stem: load(file) for file in sorted((PLAN / "caps").glob("*.json"))
    }
    held_tasks = {file.parent.name: load(file).get("held_tasks", {})
                  for file in sorted(SEED_RESULTS.glob("*/complete.json"))}
    exclusions = load(T2_EXCLUSIONS)
    excluded_sets = exclusions["sets"] if exclusions else {}
    seed, math_tests, cap_holds = [], {}, []
    for path in sorted(SEED_RESULTS.glob("*/*/*.json")):
        model, dataset, _ = path.relative_to(SEED_RESULTS).parts
        run = load(path)
        split = "dev" if dataset == ARXIVMATH_TRAINING else "test"
        excluded = excluded_sets.get(f"{dataset}/{split}", {}).get("excluded")
        ruling = failure_concentration(run["summary"].get("matharena"), failure_problem_counts(run["episodes"]))
        seed.append({"model": model, "dataset": dataset, "row": path.stem, "settings": run["settings"],
                     "summary": run["summary"], "source": local(path), "excluded": excluded,
                     "problem_batch_size": run.get("problem_batch_size"), "checker_concentration": ruling})
        if (dataset in (*ARXIVMATH_MONTHS, "AIME26", "HMMT26", "smallmath") and path.stem in MATH_ARMS
                and (ruling is None or ruling["status"] != "held")):
            episodes = [{key: row[key] for key in ("problem", "em", "parsable", "matharena")}
                        for row in run["episodes"]]
            if path.stem == "I1-tok":
                for episode, row in zip(episodes, run["episodes"], strict=True):
                    assert len(row["vote_sample_correct"]) == run["settings"]["vote_samples"]
                    episode["vote_miss"] = not any(row["vote_sample_correct"])
            math_tests[model, dataset, path.stem] = episodes
        del run
    for path in sorted(SEED_RESULTS.glob(f"*/{ARXIVMATH_TRAINING}/cap_trials/*.json")):
        run = read(path)
        counts = run["summary"].get("matharena")
        if failure_limit_crossed(counts):
            inputs[local(path)] = hash_file(path)
            cap_holds.append({"source": local(path), "counts": counts,
                              "ruling": failure_concentration(counts, failure_problem_counts(run["episodes"]))})
    math_test_groups, math_vote_misses = [], []
    models = load(ROOT / "plan/models.json") or {}
    if math_tests:
        levels_path = ROOT / "data/smallmath/test.jsonl"
        inputs[local(levels_path)] = hash_file(levels_path)
        levels = {problem.id: problem.difficulty for problem in load_problems("smallmath", "test", for_gold_check=True)}
        math_test_groups = math_groups(models, math_tests, levels, excluded_sets)
        math_vote_misses = vote_miss_groups(models, math_tests, levels, excluded_sets)
    ladder = [
        load(path) for path in sorted(ROOT_SPEED.glob("*/ladder/*_summary.json"))
    ]
    scaling = [load(path) for path in sorted(ROOT_SPEED.glob("*/scaling_summary.json"))]
    fanout = []
    for sweep in scaling:
        for cell in sweep["cells"]:
            for source in cell["sources"]:
                inputs[source] = hash_file(ROOT / source)
        for path in sorted((ROOT_SPEED / sweep["model"]).glob("fanout_n*.json")):
            run = load(path)
            modes = {}
            for mode, repeats in run["repeats"].items():
                wall = [row["wall_seconds"] for row in repeats]
                cached = [mean(row["cached_prompt_tokens_per_request"]) for row in repeats]
                modes[mode] = {"median_wall_seconds": median(wall), "wall_seconds_range": [min(wall), max(wall)],
                               "median_cached_tokens_per_request": median(cached)}
            fanout.append({"model": sweep["model"], "agents": run["agents"], "prefix_tokens": run["prefix_tokens"],
                           "selected": run["selected"], "modes": modes, "source": local(path)})
    fanout.sort(key=lambda row: (row["model"], row["agents"]))
    pilot_holds = []
    for path, start, stop in gpu_holds(ROOT / "logs", "pilot_*.log"):
        source = local(path)
        inputs[source] = hash_file(path)
        pilot_holds.append({"source": source, "start": start.isoformat(), "stop": stop.isoformat(),
                            "seconds": int((stop - start).total_seconds())})
    elapsed = sum(hold["seconds"] for hold in pilot_holds)
    charged = elapsed + len(pilot_holds)
    cap = 40 * 3600
    budget = {"cap_seconds": cap, "elapsed_seconds": elapsed, "charged_seconds": charged,
              "available_seconds": max(0, cap - charged - 16), "holds": pilot_holds}
    attempted_ladder = []
    for path in sorted((ROOT / "queue").glob("pilot_ladder_*.exit")):
        model, arm, engine = path.stem.removeprefix("pilot_ladder_").rsplit("_", 2)
        inputs[local(path)] = hash_file(path)
        attempted_ladder.append({"model": model, "structure": arm, "engine": engine,
                                 "exit_code": int(path.read_text()), "log": f"logs/{path.stem}.log"})
    ladder_total = sum(len(ENGINES) if arm == "I5" else 3 for arm in STRUCTURES) * 3
    calibration = {
        local(path): load(path) for pattern in ("card_constants.json", "*/model_constants.json", "*/single_stream_1k.json")
        for path in sorted(ROOT_SPEED.glob(pattern))
    }
    training = {
        phase: [load(path) for path in sorted(TRAINING_RESULTS.glob(f"{phase}/*/*/*/summary.json"))]
        for phase in ("P4", "P5")
    }
    selected_rate = load(PLAN / "learning_rate.json")
    datasets = load(PLAN / "datasets.json")
    problems = defaultdict(lambda: defaultdict(int))
    for path in sorted(TIMEOUTS.glob("*.json")):
        event = load(path)
        problems[event["problem_id"]][event["row"]] += event["timeouts"] + len(event.get("other_failures", ()))
    timeouts = [{"problem_id": problem, "rows": dict(rows), "total": sum(rows.values())}
                for problem, rows in sorted(problems.items())]
    scripts = [ROOT / name for name in ("code/swarm/pilot_report.py", "code/swarm/pilot_speed.py",
                                        "code/swarm/speed_probes.py", "queue/pilot_independent.sh")]
    script = scripts[0]
    closed = any(line.startswith("## A49 ") for line in (ROOT / "ANSWERS.md").read_text().splitlines())
    closeout = {"ruling": "A49", "reason": "pilot cap reached",
                "P1_unmeasured_bases": sorted(set(models) - set(qualification)),
                "P2_unmeasured_ladder_cells": ladder_total - len(ladder),
                "P2_unmeasured_scaling_bases": sorted(set(models) - {sweep["model"] for sweep in scaling}),
                "P2_unmeasured_fanout_bases": sorted(set(models) - {row["model"] for row in fanout}),
                "P4": "not measured", "P5": "not measured", "stage_2B": "held"} if closed else None
    return {"seed": seed, "math_test_groups": math_test_groups, "math_vote_misses": math_vote_misses,
            "qualification": qualification,
            "datasets": datasets, "held_tasks": held_tasks, "matharena_exclusions": exclusions,
            "engine_ladder": ladder, "engine_ladder_total": ladder_total, "attempted_ladder": attempted_ladder,
            "scaling": scaling, "fanout": fanout, "speed_constants": calibration, "gpu_budget": budget,
            "learning_rate": selected_rate, "training": training, "checker_timeouts": timeouts,
            "checker_cap_trials": cap_holds, "closeout": closeout, "script": local(script),
            "script_sha256": hash_file(script), "script_hashes": {local(path): hash_file(path) for path in scripts},
            "input_sha256": inputs}


def render(data):
    def checker_counts(counts, ruling=None):
        if not counts:
            return ""
        totals = ", ".join(f"{counts[key]} {key}" for key in FAILURES)
        status = ""
        if ruling:
            reasons = ", ".join(f"`{problem}` ({num})" for problem, num in ruling["top_three"].items())
            status = f" (A24 {ruling['status']}, top three account for {ruling['top_three_failures']}: {reasons})"
        return f'{totals} / {counts["answers"]} answers{status}'

    budget = data["gpu_budget"]
    lines = ["# A13 baseline pilot report", "",
             f'The pilot measured {budget["elapsed_seconds"]:,} of {budget["cap_seconds"]:,} GPU-lock seconds '
             f'({budget["elapsed_seconds"] / 3600:.3f} GPU-hours).']
    if closeout := data.get("closeout"):
        lines += ["", "A49 closed the baseline pilot at its current cap. Stage 2B is held because the "
                  "required small-base P-1 screens and measured R2 projections from P-5 are incomplete.",
                  "", "| Registration | Status |", "|---|---|",
                  f'| P-1 on {", ".join(closeout["P1_unmeasured_bases"])} | Not measured. Pilot cap reached. |',
                  f'| P-2 remaining {closeout["P2_unmeasured_ladder_cells"]} engine-ladder cells | '
                  'Not measured. Pilot cap reached. |',
                  f'| P-2 scaling on {", ".join(closeout["P2_unmeasured_scaling_bases"])} | '
                  'Not measured. Pilot cap reached. |',
                  f'| P-2 shared-prefix fan-out on {", ".join(closeout["P2_unmeasured_fanout_bases"])} | '
                  'Not measured. Pilot cap reached. |',
                  "| P-4 learning-rate selection | Not measured. Pilot cap reached. |",
                  "| P-5 baseline cost | Not measured. Pilot cap reached. |"]
    elif budget["available_seconds"] == 0:
        qualified = ", ".join(data["qualification"])
        lines.extend(("", "The remaining allocation is exhausted after the timeout and timestamp reserves. "
                      f"P-1 qualification exists for {qualified}. The other bases' P-1 screens, remaining P-2 "
                      "cells, P-4 learning-rate selection and P-5 cost estimates are budget-limited. "
                      "The Stage 2B matrix requires both small-base P-1 screens and measured R2 projections from P-5."))
    lines += ["", "## P-1 development screens", "",
             "| Base | Task | Dataset | Seed EM | Seed cut | Eligible | Post cap | Vote samples | Placement |",
             "|---|---|---|---|---|---|---|---|---|"]
    for model, tasks in data["qualification"].items():
        for task, row in tasks.items():
            lines.append(f'| {model} | {task} | {row["dataset"]} | {row["seed_em"]:.1%} | {row["seed_cut"]:.1%} | '
                         f'{row["eligible"]} | {row["post_cap"]} | {row["vote_samples"]} | {row["placement"]} |')
    for task, question in sorted({(task, reason) for tasks in data["held_tasks"].values()
                                  for task, reason in tasks.items()}):
        lines.extend(("", f"{task} is held under {question}."))
    lines += ["", "| Base | Dataset | Row | EM | F1 | Parsable | All cuts | Post cuts | Readout cuts | Baseline turn cuts | Mean completion tokens | Checker failures | Gold exclusions |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in data["seed"]:
        score = row["summary"]
        checker = checker_counts(score.get("matharena"), row["checker_concentration"])
        excluded = row["excluded"] if row["excluded"] is not None else ""
        turn_cut = score.get("baseline_turn_cut") if row["settings"]["arm"] in ("I2", "I3", "I4") else None
        cuts = (score.get("post_cut"), score.get("readout_cut"), turn_cut)
        post, readout, turns = (f"{cut:.1%}" if cut is not None else "" for cut in cuts)
        lines.append(f'| {row["model"]} | {row["dataset"]} | {row["row"]} | {score["em"]:.1%} | {score["f1"]:.1%} | '
                     f'{score["parsable"]:.1%} | {score["cut"]:.1%} | {post} | {readout} | {turns} | '
                     f'{score["mean_episode_completion_tokens"]:.1f} | {checker} | {excluded} |')
    if data["math_test_groups"]:
        lines += ["", "| Base | Test group | Structure | Problems | EM | Parsable | Checker failures | Gold exclusions |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in data["math_test_groups"]:
            lines.append(f'| {row["model"]} | {row["group"]} | {row["arm"]} | {row["problems"]} | '
                         f'{row["em"]:.1%} | {row["parsable"]:.1%} | '
                         f'{checker_counts(row["matharena"], row["checker_concentration"])} | {row["excluded"]} |')
    if data["math_vote_misses"]:
        def score(metric):
            if metric is None:
                return "—"
            lower, upper = metric["ci95"]
            return f'{metric["mean"]:.1%} [{lower:.1%}, {upper:.1%}]'

        lines += ["", "## Math exact match on token-matched vote misses", "",
                  "The subset contains problems for which every saved I1-tok sample was incorrect. "
                  "Intervals use 10,000 problem-level resamples shared across arms within each row.", "",
                  "| Base | Test group | Scorable problems | Vote misses | I0 EM | I1-tok EM | I5 EM | I5 − I0 (percentage points) |",
                  "|---|---|---:|---:|---|---|---|---|"]
        for row in data["math_vote_misses"]:
            scores = " | ".join(score(row["em"].get(arm)) for arm in MATH_ARMS)
            difference = row.get("I5_minus_I0")
            paired = "—"
            if difference is not None:
                lower, upper = difference["ci95"]
                paired = f'{100 * difference["mean"]:+.1f} [{100 * lower:+.1f}, {100 * upper:+.1f}]'
            lines.append(f'| {row["model"]} | {row["group"]} | {row["problems"]} | {row["vote_misses"]} | '
                         f'{scores} | {paired} |')
    if data["checker_cap_trials"]:
        lines += ["", "| Cap trial above the A16 threshold | Checker failures and A24 ruling |", "|---|---|"]
        for row in data["checker_cap_trials"]:
            lines.append(f'| [{row["source"].split("/")[-1]}]({row["source"]}) | '
                         f'{checker_counts(row["counts"], row["ruling"])} |')
    if exclusions := data["matharena_exclusions"]:
        lines += matharena_exclusion_lines(exclusions, data["input_sha256"][local(T2_EXCLUSIONS)])
    lines += ["", "## MathArena checker failures by problem", "",
              "| Problem ID | Checker failures | Distinct rows | Row counts |",
              "|---|---:|---:|---|"]
    for row in data["checker_timeouts"]:
        counts = ", ".join(f'`{name}` ({count})' for name, count in row["rows"].items())
        lines.append(f'| `{row["problem_id"]}` | {row["total"]} | {len(row["rows"])} | {counts} |')
    if not data["checker_timeouts"]:
        lines.append("| No recorded checker failures | 0 | 0 | |")
    lines += ["", "## P-2 engine ladder", "",
              "| Base | Structure | Engine | Median completion tokens/s | Range |",
              "|---|---|---|---|---|"]
    for row in data["engine_ladder"]:
        label = "I5, engine ablation" if row["structure"] == "I5" else row["structure"]
        lines.append(f'| {row["model"]} | {label} | {row["engine"]} | {row["median_tok_s"]:.1f} | '
                     f'{row["min_tok_s"]:.1f} to {row["max_tok_s"]:.1f} |')
    lines.extend(("", f'{len(data["engine_ladder"])} of {data["engine_ladder_total"]} registered ladder cells '
                  "have all three repeats."))
    for row in data["attempted_ladder"]:
        if row["exit_code"] == 124:
            lines.append(f'{row["model"]} {row["structure"]}/{row["engine"]} timed out. '
                         f'[Job log]({row["log"]})')
    if data["scaling"]:
        constants = data["speed_constants"]["results/pilot/speed/card_constants.json"]
        lines += ["", "## P-2 I5 context-length scaling under E4", "",
                  f'Measured BF16 bandwidth was {constants["median_B"] / 1e12:.3f} TB/s and '
                  f'matmul throughput was {constants["median_F"] / 1e12:.1f} TFLOP/s. '
                  "Each throughput and speedup reports the median and range of three repeats. "
                  "Speedup divides each repeat by its matched N=1 E4 repeat at the same board length."]
        for sweep in data["scaling"]:
            model = sweep["model"]
            model_dir = f"results/pilot/speed/{model}"
            weights = data["speed_constants"][f"{model_dir}/model_constants.json"]
            stream = data["speed_constants"][f"{model_dir}/single_stream_1k.json"]
            rates = stream["tokens_per_second"]
            lines += ["", f'{model} used {weights["parameters"]:,} total parameters, '
                      f'{weights["weight_bytes"] / 1e9:.3f} GB of weights and '
                      f'{weights["kv_bytes_per_token"]:,.0f} KV bytes/token. Its 1,024-token single-stream '
                      f'decode rate was {stream["median_tokens_per_second"]:.1f} tok/s '
                      f'[{min(rates):.1f}, {max(rates):.1f}].', "",
                      "| Board target (tokens) | Median reader prompt (tokens) | N | Completion tok/s [range] | "
                      "Speedup [range] | Bound weights | Bandwidth bound (tok/s) | Compute bound (tok/s) |",
                      "|---:|---:|---:|---:|---:|---|---:|---:|"]
            for cell in sweep["cells"]:
                speedup = cell["speedup"]
                for kind, bound in cell["bounds"].items():
                    lines.append(f'| {cell["requested_board_tokens"]:,} | {cell["actual_prompt_tokens"]:,.0f} | '
                                 f'{cell["agents"]} | {cell["median_tok_s"]:.1f} '
                                 f'[{cell["min_tok_s"]:.1f}, {cell["max_tok_s"]:.1f}] | '
                                 f'{speedup["median"]:.2f}× [{speedup["min"]:.2f}, {speedup["max"]:.2f}] | '
                                 f'{kind} | {bound["bandwidth_tokens_per_second"]:.1f} | '
                                 f'{bound["compute_tokens_per_second"]:.1f} |')
    if data["fanout"]:
        lines += ["", "## P-2 shared-prefix fan-out", "",
                  "Wall time includes the warm-up request in the primed runs. Cache counts are per fan-out request.", "",
                  "| Base | N | Prefix tokens | Cold seconds [range] | Primed seconds [range] | "
                  "Cold cached tokens | Primed cached tokens | Selected |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for row in data["fanout"]:
            cold, primed = (row["modes"][mode] for mode in ("cold", "primed"))
            seconds = []
            for mode in (cold, primed):
                lower, upper = mode["wall_seconds_range"]
                seconds.append(f'{mode["median_wall_seconds"]:.3f} [{lower:.3f}, {upper:.3f}]')
            lines.append(f'| {row["model"]} | {row["agents"]} | {row["prefix_tokens"]:,} | '
                         f'{seconds[0]} | {seconds[1]} | {cold["median_cached_tokens_per_request"]:.1f} | '
                         f'{primed["median_cached_tokens_per_request"]:.1f} | {row["selected"]} |')
    lines += ["", "## P-4 learning rate", "",
              "| Rate | Development EM before | Development EM after | Counted GPU hours |",
              "|---|---|---|---|"]
    for row in data["training"]["P4"]:
        lines.append(f'| {row["learning_rate"]:.0e} | {row["before"]["em"]:.1%} | {row["after"]["em"]:.1%} | '
                     f'{row["counted_gpu_seconds"] / 3600:.2f} |')
    if data["learning_rate"]:
        lines.extend(("", f'The selected rate is {data["learning_rate"]["learning_rate"]:.0e}.'))
    lines += ["", "## P-5 baseline cost", "",
              "| Base | Task | Arm | Episodes | Generation s | Judge s | Rerun s | Training s | Loading s | "
              "Signal actions/GPU-h | Training peak GB | Serving GPU GB | Projected equal hours |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    notes = []
    for row in data["training"]["P5"]:
        times = row["phase_seconds"]
        hours = row.get("equal_run_gpu_seconds")
        a13_hours = f"{hours / 3600:.1f}" if hours is not None else ""
        lines.append(f'| {row["model"]} | {row["task"]} | {row["arm"]} | {row["episodes"]} | '
                     f'{times["generation"]:.1f} | {times["judges"]:.1f} | {times["reruns"]:.1f} | '
                     f'{times["training"]:.1f} | {times["loading"]:.1f} | {row["signal_actions_per_gpu_hour"]:.1f} | '
                     f'{row["peak_training_gpu_bytes"] / 1e9:.2f} | {row["peak_serving_gpu_bytes"] / 1e9:.2f} | {a13_hours} |')
        if "mappa_weights" in row:
            weights = row["mappa_weights"]
            notes.append(f'Four MAPPA adapters for {row["model"]} total {weights["independent_adapter_bytes"] / 1e9:.3f} GB. '
                         f'Four independent base weight copies total {weights["independent_base_weight_bytes"] / 1e9:.2f} GB '
                         f'against the {weights["card_bytes"] / 1e9:.0f} GB card.')
    for note in notes:
        lines.extend(("", note))
    lines.append("")
    return "\n".join(lines)


def main():
    pilot = results()
    if not pilot["input_sha256"]:
        return
    path = ROOT / "results/report_data.json"
    existing = read(path) if path.is_file() else {}
    if existing.get("pilot") == pilot:
        return
    existing["pilot"] = pilot
    write_json(path, existing)
    (ROOT / "PILOT_REPORT.md").write_text(render(pilot))
    for row in pilot["checker_cap_trials"]:
        if row["ruling"]["status"] == "held":
            try:
                enforce_failure_limit(row["counts"], ROOT / row["source"], row["ruling"]["by_problem"])
            except ScoringHold:
                pass
    for row in pilot["checker_timeouts"]:
        if (rows := len(row["rows"])) >= 3:
            checker_question(f'A20 recurring checker failure: {row["problem_id"]}',
                             f"The pinned checker failed on this problem in {rows} distinct rows. "
                             "The counts are in PILOT_REPORT.md and the answer strings are in "
                             "results/runner/t2/checker_timeouts/. I would keep the registered scoring rule. "
                             "Should the main line keep that rule for this problem or register a change?")


if __name__ == "__main__":
    main()
