"""Summarize completed A13 baseline cells and their matched evaluations."""
from collections import defaultdict

import numpy as np

from .baseline_dispatch import MATRIX
from .baseline_eval import OUT, SUBSETS
from .derived_setup import read
from .information import Bootstrap
from .matharena_score import FAILURES
from .runtime import ROOT, guarded, write_json
from .smoke_report import hash_file, local, matharena_exclusion_lines
from .tasks import T2_EXCLUSIONS


def interval(values, bootstrap):
    draws = values[bootstrap.draws].mean(axis=1)
    return {"mean": float(values.mean()), "ci95": np.quantile(draws, (0.025, 0.975)).tolist()}


def matched_scores(rows, reference, misses):
    problems = set(rows)
    assert misses <= problems and (reference is None or problems == set(reference))
    full = Bootstrap.create(problems)
    subset = Bootstrap.create(misses) if misses else None

    def vector(records, metric, plan):
        return np.asarray([records[problem][metric] for problem in plan.problems])

    results = {}
    for name, metric, plan in (("em", "em", full), ("f1", "f1", full), ("out_of_reach_em", "em", subset)):
        if plan is None:
            continue
        scores = vector(rows, metric, plan)
        results[name] = interval(scores, plan)
        if reference is not None:
            results[name]["difference_from_R2"] = interval(scores - vector(reference, metric, plan), plan)
    return results


def results():
    inputs = {}

    def load(path):
        inputs[local(path)] = hash_file(path)
        return read(path)

    def evaluations(path):
        record = load(path)
        rows = {}
        for source in record["parts"]:
            run = load(ROOT / source)
            for row in run["episodes"]:
                assert row["problem"] not in rows
                rows[row["problem"]] = {"em": row["em"], "f1": row["f1"]}
        assert len(rows) == record["problems"]
        return record["summary"], rows

    exclusions = load(T2_EXCLUSIONS) if T2_EXCLUSIONS.is_file() else None
    groups = defaultdict(list)
    for path in sorted(OUT.glob("*/*/seed_*/*/summary.json")):
        model, task, seed, _, _ = path.relative_to(OUT).parts
        groups[model, task, seed].append(path)

    test_rows, training = [], []
    for (model, task, seed), paths in groups.items():
        tests = defaultdict(dict)
        for path in paths:
            run = load(path)
            arm = run["run"]["arm"]
            checkpoints = []
            for checkpoint in run["checkpoints"]:
                evaluation = load(ROOT / checkpoint["evaluation"])
                checkpoints.append({**checkpoint, "score": evaluation["summary"]})
            training.append({**run["run"], "checkpoints": checkpoints, "phase_seconds": run["phase_seconds"],
                             "counted_gpu_seconds": run["counted_gpu_seconds"],
                             "training_episodes": run["training_episodes"], "trained_actions": run["trained_actions"],
                             "source": local(path)})
            for dataset, source in run["tests"].items():
                tests[dataset][arm] = ROOT / source
        for dataset, entries in tests.items():
            if seed == "seed_0":
                for path in sorted((OUT / model / task / "untrained" / dataset).glob("*/evaluation.json")):
                    entries[path.parent.name] = path
            subset_path = SUBSETS / model / task / f"{dataset}.json"
            subset = load(subset_path)
            misses = set(subset["problem_ids"])
            reference = evaluations(entries["R2"])[1] if "R2" in entries else None
            for arm, path in sorted(entries.items()):
                summary, rows = evaluations(path)
                assert len(rows) == subset["test_problems"]
                excluded = exclusions["sets"][f"{dataset}/test"]["excluded"] if task == "T2" else None
                test_rows.append({"model": model, "task": task, "seed": seed, "dataset": dataset, "arm": arm,
                                  "problems": len(rows), "excluded": excluded, "out_of_reach_problems": len(misses),
                                  "metrics": matched_scores(rows, reference, misses), "summary": summary,
                                  "source": local(path)})

    matrix = load(MATRIX) if MATRIX.is_file() else None
    script = ROOT / "code/swarm/baseline_report.py"
    return {"matrix": matrix, "test": test_rows, "training": training, "matharena_exclusions": exclusions,
            "script": local(script),
            "script_sha256": hash_file(script), "input_sha256": inputs}


def render(data):
    def score(metric):
        if metric is None:
            return ""
        lower, upper = metric["ci95"]
        return f'{metric["mean"]:.1%} [{lower:.1%}, {upper:.1%}]'

    lines = ["# Stage 2B baseline report", ""]
    if matrix := data.get("matrix"):
        projected = matrix["seed_zero_estimate_seconds"] / 3600
        cap = matrix["seed_zero_cap_seconds"] / 3600
        lines.extend([f"The seed-0 matrix projects {projected:.1f} GPU-hours against a {cap:.0f}-hour cap.", ""])
        if matrix["dropped"]:
            dropped = ", ".join(matrix["dropped"])
            lines.extend([f"The cap removed {dropped} from the proposed matrix.", ""])
        if matrix.get("unqualified_arms"):
            arms = ", ".join(matrix["unqualified_arms"])
            lines.extend([f"A21 smoke qualification was pending or unsuccessful for {arms}.", ""])
    lines.extend(["## Held-out scores and 95% intervals", "",
                  "| Base | Task | Seed | Test set | Arm | Problems | EM | F1 | Vote misses | EM on vote misses | EM difference from R2 | Cut | Unparsable | Checker failures | Mean completion tokens | Gold exclusions |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
    for row in data["test"]:
        metrics, summary = row["metrics"], row["summary"]
        counts = summary.get("matharena")
        failure_counts = (", ".join(f"{counts.get(key, 0)} {key}" for key in FAILURES) + f' / {counts["answers"]}'
                          if counts else "")
        excluded = row["excluded"] if row["excluded"] is not None else ""
        lines.append(f'| {row["model"]} | {row["task"]} | {row["seed"].removeprefix("seed_")} | {row["dataset"]} | '
                     f'{row["arm"]} | {row["problems"]} | {score(metrics["em"])} | '
                     f'{score(metrics["f1"]) if row["task"] == "T1" else ""} | {row["out_of_reach_problems"]} | '
                     f'{score(metrics.get("out_of_reach_em"))} | {score(metrics["em"].get("difference_from_R2"))} | '
                     f'{summary["cut"]:.1%} | {summary["unparsable"]:.1%} | {failure_counts} | '
                     f'{summary["mean_episode_completion_tokens"]:.1f} | {excluded} |')
    if exclusions := data["matharena_exclusions"]:
        lines += matharena_exclusion_lines(exclusions, data["input_sha256"][local(T2_EXCLUSIONS)])
    lines.extend(["", "## Development curves", "",
                  "| Base | Task | Seed | Arm | Checkpoint | Counted GPU seconds | Training episodes | Trained actions | EM | F1 |",
                  "|---|---|---|---|---|---|---|---|---|---|"])
    for row in data["training"]:
        for checkpoint in row["checkpoints"]:
            summary = checkpoint["score"]
            lines.append(f'| {row["model"]} | {row["task"]} | {row["seed"]} | {row["arm"]} | '
                         f'{checkpoint["percent"]}% | {checkpoint["counted_gpu_seconds"]:.1f} | '
                         f'{checkpoint["training_episodes"]} | {checkpoint["trained_actions"]} | '
                         f'{summary["em"]:.1%} | {summary["f1"]:.1%} |')
    lines.extend(["", "## Training and evaluation costs in seconds", "",
                  "| Base | Task | Seed | Arm | Target GPU seconds | Counted GPU seconds | Generation | Judges | Reruns | Updates | Training loads | Checkpoint I/O | Evaluation | Evaluation loads |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
    tests = defaultdict(list)
    for row in data["test"]:
        tests[row["model"], row["task"], row["seed"], row["arm"]].append(row["summary"])
    for row in data["training"]:
        phases = row["phase_seconds"]
        costs = " | ".join(f"{phases[name]:.1f}" for name in
                           ("generation", "judges", "reruns", "training", "loading", "checkpoint_io"))
        evaluations = [checkpoint["score"] for checkpoint in row["checkpoints"]]
        evaluations.extend(tests[row["model"], row["task"], f'seed_{row["seed"]}', row["arm"]])
        evaluation = sum(summary["evaluation_seconds"] for summary in evaluations)
        loads = sum(summary["load_seconds"] for summary in evaluations)
        lines.append(f'| {row["model"]} | {row["task"]} | {row["seed"]} | {row["arm"]} | {row["target_gpu_seconds"]} | '
                     f'{row["counted_gpu_seconds"]:.1f} | {costs} | {evaluation:.1f} | {loads:.1f} |')
    return "\n".join([*lines, ""])


def main():
    data = results()
    if not data["training"]:
        return
    report_data = ROOT / "results/report_data.json"
    existing = read(report_data) if report_data.is_file() else {}
    if existing.get("baselines") == data and (ROOT / "BASELINE_REPORT.md").is_file():
        return
    (ROOT / "BASELINE_REPORT.md").write_text(render(data))
    write_json(report_data, {**existing, "baselines": data})


if __name__ == "__main__":
    guarded(main)
