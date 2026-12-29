"""Render the stage 0 pass/fail table and measured cost inputs."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from .derived_setup import read
from .matharena_score import FAILURES, GOLD_REPORT, failure_concentration, failure_problem_counts, gold_ready
from .runtime import MODELS, ROOT, write_json
from .smoke_budget import LIMIT_SECONDS, gpu_holds, remaining_seconds
from .tasks import ARXIVMATH_TRAINING, T2_EXCLUSIONS
from .train_rollout import STRUCTURES

RESULTS = ROOT / "results"
SMOKE = RESULTS / "smoke"


def local(path):
    return str(path.relative_to(ROOT))


def hash_file(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    digest = sha256()
    while block := stream.read(1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


def matharena_exclusion_lines(exclusions, digest):
    previous, current = exclusions["previous_checker_commit"], exclusions["checker_commit"]
    pin = f"revised from `{previous}` to `{current}`" if current != previous else f"kept at `{current}`"
    lines = ["", "## A18 MathArena gold exclusions", "",
             f"The checker pin was {pin}. The frozen [exclusion list](plan/matharena_gold_exclusions.json) "
             f"has SHA-256 `{digest}`.", "", "| Dataset / split | Original | Gold exclusions | Used | Status |",
             "|---|---:|---:|---:|---|"]
    for key, row in exclusions["sets"].items():
        used = row["original"] - row["excluded"] if row["scorable"] else 0
        status = "Scorable" if row["scorable"] else "Not scorable with the pinned checker"
        lines.append(f'| {key} | {row["original"]} | {row["excluded"]} | {used} | {status} |')
    return lines


def inference_row(path, arm):
    row = read(path)
    data = row["summary"]
    result = {key: data[key] for key in ("parsable", "cut", "readout_cut", "post_cut", "baseline_turn_cut")}
    result["em"] = data["em"]
    result["episode_count"] = len(row["episodes"])
    result["distinct_outputs"] = sum(sum(e["distinct_outputs"].values()) for e in row["episodes"])
    if "matharena" in data:
        result["matharena"] = data["matharena"]
        counts = data["matharena"]
        if ruling := failure_concentration(counts, failure_problem_counts(row["episodes"])):
            result["checker_concentration"] = ruling
            if ruling["status"] == "held":
                return "HELD", f"A24 checker failures {ruling['failures']}/{counts['answers']}", result
    if arm in ("I0-think", "I0-think-long"):
        return "INFO", "fixed completion budget (A12)", result

    failures = []
    if data["parsable"] < 0.90:
        failures.append("parsability below 90%")
    readout = data["readout_cut"]
    if readout is not None and readout >= 0.05:
        failures.append(f"readout cuts {readout:.1%}")
    if arm in ("I2", "I3", "I4") and data["baseline_turn_cut"] >= 0.05:
        failures.append(f'baseline turn cuts {data["baseline_turn_cut"]:.1%}')
    if arm in ("I5", "I5-nc") and data["post_cut"] >= 0.10:
        failures.append(f'board post cuts {data["post_cut"]:.1%}')
    return ("FAIL" if failures else "PASS"), ", ".join(failures), result


def training_row(model, dataset, arm, part2=False):
    directory = "smoke_part2" if part2 else "smoke"
    folder = RESULTS / directory / "training" / model / dataset / arm
    evaluated = folder / "adapter_eval.json"
    paths = [ROOT / "adapters" / directory / model / dataset / arm / f"update_{i}" / "step.json" for i in (1, 2)]
    rollouts = [folder / f"update_{i}" / "rollouts.json" for i in (1, 2)]
    paths = [path for path in paths if path.is_file()]
    rollouts = [path for path in rollouts if path.is_file()]
    records = [read(path) for path in paths]
    runs = [read(path) for path in rollouts]
    job = f"{directory}_train_{model}_{arm}"
    exit_path = ROOT / "queue" / f"{job}.exit"
    if part2 and not exit_path.is_file():
        exit_path = ROOT / "plan/smoke_part2" / f"{arm}.exit"
    evidence = [*paths, *rollouts]
    if exit_path.is_file():
        evidence.extend((exit_path, ROOT / "logs" / f"{job}.log"))
    if not evidence and not evaluated.is_file():
        return "PENDING", "", {}, []
    preflight = RESULTS / "preflight" / f"{model}.json"
    if preflight.is_file():
        evidence.append(preflight)
    actual = sum(len(run["episodes"]) for run in runs)
    peak = max((row["peak_gpu_bytes"] for row in records), default=None)
    seconds = sum(
        max(call["end"] for episode in run["episodes"] for call in episode["calls"])
        - min(call["start"] for episode in run["episodes"] for call in episode["calls"]) for run in runs
    )
    generated = sum(episode["completion_tokens"] for run in runs for episode in run["episodes"])
    train_seconds = sum(r["gpu_seconds"] for r in records)
    details = {"episodes": actual, "completed_updates": len(records), "peak_gpu_bytes": peak, "generation_tokens": generated,
               "generation_seconds": seconds, "train_seconds": train_seconds,
               "training_tokens": sum(r["completion_tokens"] for r in records)}
    if not evaluated.is_file():
        note = f"{actual} rollout episodes, {len(records)}/2 updates saved"
        if not exit_path.is_file():
            return "PENDING", note, details, evidence
        rc = int(exit_path.read_text())
        details["returncode"] = rc
        if part2 and rc == 125 and not actual:
            return "BUDGET-LIMITED", "A21 time allowance unavailable", details, evidence
        outcome = "timed out (exit 124)" if rc == 124 else f"exited {rc} before adapter evaluation"
        return "FAIL", f"{outcome}, {note}", details, evidence
    eval_result = read(evaluated)
    calls = [call for episode in eval_result["episodes"] for call in episode["calls"]]
    checks = {"cpu_preflight": preflight.is_file(),
              "finite_loss": len(records) == 2 and all(all(isfinite(v) for v in row["loss"]) for row in records),
              "adapter_used": bool(calls) and all(c["adapter"] for c in calls if not c["action"].startswith("worker:")),
              "episodes": actual == 16, "memory": peak is not None and peak <= 76_000_000_000}
    details["eval_em"] = eval_result["summary"]["em"]
    failed = [key for key, good in checks.items() if not good]
    return ("FAIL" if failed else "PASS"), ", ".join(failed), details, [evaluated, *evidence]


def passing_test_log(*markers):
    logs = sorted((ROOT / "logs").glob("cpu_tests_round*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in logs:
        result = path.read_text().rstrip()
        if result.endswith("\nOK") and all(marker in result for marker in markers):
            return path
    return None


def create_report():
    rows = []
    gold = read(GOLD_REPORT) if GOLD_REPORT.is_file() else None
    matharena_ready = gold_ready()
    def add(stage, name, status, paths=(), values=None, note=""):
        rows.append({"stage": stage, "cell": name, "status": status, "paths": [local(p) for p in paths],
                     "values": values or {}, "note": note})

    for model in MODELS:
        speed = SMOKE / "speed" / model / "summary.json"
        speed_data = {(c["configuration"], c["agents"]): c for c in read(speed)["cells"]} if speed.is_file() else {}
        for config, n in product(("E0", "E1", "E2", "E3", "E4"), (1, 8)):
            values = speed_data.get((config, n))
            add("S-A", f"{model} {config} N={n}", "PASS" if values else "PENDING", [speed] if values else (), values)
        home = SMOKE / "inference" / model
        selection = home / "t1_selection.json"
        dataset = read(selection)["dataset"] if selection.is_file() else "musique"
        ordinary = ("I0", "I0-think", "I0-think-long", "I1", "I1-tok", "I2", "I3", "I4", "I5", "I5-nc")
        tests = [(task, ordinary) for task in (dataset, "hiddenbench", "apps", "livecodebench")]
        if matharena_ready:
            math_arms = (*ordinary, "seed") if model in ("qwen35_9b", "gemma4_12b") else ordinary
            tests.extend(((ARXIVMATH_TRAINING, math_arms), *((name, ("I0", "I1-tok", "I5"))
                            for name in ("AIME26", "HMMT26"))))
        else:
            add("S-B", f"{model} T2", "HELD", [GOLD_REPORT] if gold else (),
                note="A18 frozen gold exclusions pending")
        for task, arms in tests:
            if task == dataset:
                arms = (*arms, "I0-share")
            if task == dataset and model in ("qwen35_9b", "gemma4_12b"):
                arms = (*arms, "seed")
            for arm in arms:
                path = home / "qualified" / f"{task}_{arm}.json"
                if path.is_file():
                    status, note, values = inference_row(path, arm)
                    add("S-B", f"{model} {task} {arm}", status, [path], values, note)
                    continue
                attempts = []
                if task == ARXIVMATH_TRAINING:
                    trials = path.parent / "cap_trials"
                    attempts = sorted(trials.glob(f"{path.stem}_post*_final*.json"))
                for trial in attempts:
                    status, note, values = inference_row(trial, arm)
                    if status == "HELD" or (model == "qwen35_9b" and arm == "I2" and values["matharena"]["timeout"]):
                        add("S-B", f"{model} {task} {arm}", status, [trial], values, note)
                        break
                else:
                    add("S-B", f"{model} {task} {arm}", "PENDING")
        credit = SMOKE / "credit" / model
        if model in ("qwen35_9b", "gemma4_12b"):
            probe = credit / "judge_parse_probe.json"
            noise = credit / "fork_noise.json"
            branch = credit / "counterfactual.json"
            if probe.is_file():
                result = read(probe)
                reparsed = result["parsed"] and result.get("original_parsed") is False
                evidence = [probe, ROOT / "code/swarm/credit.py"] if reparsed else [probe]
                note = "Saved response replayed with the JSON score format fix" if reparsed else ""
                add("S-C", f"{model} judge parse probe", "PASS" if result["parsed"] else "FAIL",
                    evidence, note=note)
            else:
                add("S-C", f"{model} judge parse probe", "PENDING")
            if branch.is_file() and noise.is_file():
                aa = read(noise)
                add("S-C", f"{model} substitution, removal and A/A", "PASS", [branch, noise],
                    {k: aa[k] for k in ("posts", "K", "pairs", "same_seed_answer_disagreements",
                                       "same_seed_credit_sd", "different_seed_credit_sd")})
            else:
                add("S-C", f"{model} substitution, removal and A/A", "PENDING")
        for arm in (a for a in STRUCTURES if a != "OURS"):
            status, note, values, paths = training_row(model, dataset, arm)
            add("S-D", f"{model} {arm}" + (" / Avalon-M1" if arm == "R2" else ""), status, paths, values, note)
    add("S-C", "Amendment 03 credit rubric and judge settings", "HELD", note="A11")
    add("S-D", "OURS and amendment 03 ablations", "HELD", note="A11")

    recorded = [r for r in rows if r["stage"] == "S-B" and r["values"]]
    add("S-E", "Inference seeds and distinct output counts", "PASS" if recorded else "PENDING",
        values={"rows_with_distinct_output_counts": len(recorded)},
        note="Per-request seeds and per-problem distinct counts are in the S-B files")
    result = SMOKE / "process/qwen35_9b.json"
    if result.is_file():
        for probe in read(result):
            add("S-F", probe["case"], "PASS" if probe["passed"] else "FAIL", [result],
                {"returncode": probe["returncode"], "wall_seconds": probe["wall_seconds"]})
    else:
        add("S-F", "Forced crash, timeout, GPU and process-group cleanup", "PENDING")
    process_log = ROOT / "logs/smoke_process_qwen35_9b.log"
    successor_log = ROOT / "logs/smoke_train_qwen35_9b_R1.log"
    released = False
    if process_log.is_file() and successor_log.is_file():
        done = any("done rc=0:" in line for line in process_log.read_text().splitlines())
        released = done and any("] start:" in line for line in successor_log.read_text().splitlines())
    add("S-F", "Lock reacquisition by the next smoke job", "PASS" if released else "PENDING",
        [process_log, successor_log] if released else ())

    results = RESULTS / "runner/sandbox_probe"
    probes = [results / f"{probe}_probes.json" for probe in ("cpu", "broker")]
    verified = all(path.is_file() for path in probes)
    checked = passing_test_log("(test_fcg_runner.RunnerTests) ... ok", "(test_fcg_runner_broker.BrokerTests) ... ok")
    add("S-F", "Coding scorer runner break tests", "PASS" if verified and checked else "PENDING",
        [*probes, checked] if verified and checked else ())
    checker = passing_test_log("test_python_statements_and_large_expression_score_incorrect ", "test_unequal_pairs ")
    add("S-F", "MathArena confined-input and unequal-pair checks", "PASS" if checker else "PENDING",
        [checker] if checker else ())
    if gold:
        total = sum(cell["checked"] for cell in gold["sets"].values())
        status = "INFO" if matharena_ready and gold["failed"] else "FAIL" if gold["failed"] else "PASS"
        add("S-F", "MathArena gold-answer check", status, [GOLD_REPORT],
            {"checked": total, "failed": len(gold["failed"])},
            f'{len(gold["failed"])} of {total} gold answers failed')

    holds = defaultdict(float)
    for path, start, stop in gpu_holds(ROOT / "logs"):
        holds[path.stem] += (stop - start).total_seconds()
    remaining = remaining_seconds()
    budget = {"locked_seconds": sum(holds.values()), "cap_seconds": LIMIT_SECONDS,
              "launchable_seconds": remaining, "holds": holds, "models": {}}
    if not remaining:
        for row in rows:
            if row["status"] == "PENDING" and row["stage"] in ("S-A", "S-B", "S-C", "S-D"):
                row["status"] = "BUDGET-LIMITED"
                row["note"] = "Stage 0 cap reached. A21 schedules selected checks separately before first use."
    for model in MODELS:
        spent = sum(value for job, value in holds.items() if f"_{model}" in job)
        measured = [r for r in rows if r["stage"] == "S-D" and r["cell"].startswith(model + " ")
                    and r["values"].get("train_seconds")]
        if not measured:
            budget["models"][model] = {"locked_seconds": spent}
            continue
        rates = [r["values"] for r in measured]
        completed = {job: value for job, value in holds.items() if job.startswith(f"smoke_train_{model}_")}
        budget["models"][model] = {
            "generation_tok_s": mean(r["generation_tokens"] / r["generation_seconds"] for r in rates),
            "training_tok_s": mean(r["training_tokens"] / r["train_seconds"] for r in rates),
            "peak_training_gpu_bytes": max(r["peak_gpu_bytes"] for r in rates),
            "completed_updates": sum(r["completed_updates"] for r in rates),
            "locked_seconds": spent,
            "arm_costs_gpu_hours": {k.removeprefix(f"smoke_train_{model}_"): v / 3600 for k, v in completed.items()},
        }
    return rows, budget


def render(rows, budget, exclusions=None, exclusion_digest=None, part2=None):
    lines = [
        "# Stage 0 smoke report", "",
        "These checks use toy workloads. The pilot and main result tables use separate runs.", "",
        "| Check | Cell | Status | Evidence | Observation |", "|---|---|---|---|---|",
    ]
    for row in rows:
        links = ", ".join(f"[{Path(p).name}]({p})" for p in row["paths"])
        note = row["note"]
        values = row["values"]
        if row["stage"] == "S-B" and values:
            numbers = f'parsable {values["parsable"]:.1%}, cut {values["cut"]:.1%}'
            if "matharena" in values:
                counts = values["matharena"]
                numbers += f', EM {values["em"]:.1%}, ' + ", ".join(f"{key} {counts[key]}" for key in FAILURES)
            note = f"{numbers}. {note}" if note else numbers
        lines.append(f'| {row["stage"]} | {row["cell"]} | {row["status"]} | {links} | {note} |')
    if exclusions:
        lines += matharena_exclusion_lines(exclusions, exclusion_digest)
    lines += ["", "## S-G measured costs", "",
              f'Completed GPU holds total {budget["locked_seconds"] / 3600:.3f} of {budget["cap_seconds"] / 3600:.0f} GPU hours.', ""]
    if not budget["launchable_seconds"]:
        lines += ["The launch allowance reserves time for timestamp rounding and timeout cleanup. No GPU time remains available for another smoke job.", ""]
    lines += [
              "Rates use saved training rollouts and completed updates. Arm time includes interrupted attempts.", "",
              "| Base | Generation tokens/s | Training tokens/s | Peak training GB | Completed updates | GPU hours used | GPU hours by training arm |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for model, values in budget["models"].items():
        if "generation_tok_s" not in values:
            lines.append(f'| {model} | Pending | Pending | Pending | 0 | {values["locked_seconds"] / 3600:.2f} | Pending |')
            continue
        costs = ", ".join(f'{arm} {seconds:.2f}' for arm, seconds in values["arm_costs_gpu_hours"].items())
        lines.append(f'| {model} | {values["generation_tok_s"]:.1f} | {values["training_tok_s"]:.1f} | '
                     f'{values["peak_training_gpu_bytes"] / 1e9:.2f} | {values["completed_updates"]} | '
                     f'{values["locked_seconds"] / 3600:.2f} | {costs} |')
    lines += ["", "A13 sets the baseline training allocation from the P-5 cost pilot.", ""]
    if part2:
        lines.extend(("## Smoke part 2", "",
                      f'A21 completed holds used {part2["gpu_seconds"] / 3600:.3f} of {part2["cap_seconds"] / 3600:.0f} GPU hours.',
                      "", "| Check | Status | Timeout s | Evidence | Observation |", "|---|---|---:|---|---|"))
        for row in part2["cells"]:
            links = ", ".join(f"[{Path(p).name}]({p})" for p in row["paths"])
            lines.append(f'| {row["cell"]} | {row["status"]} | {row.get("timeout_seconds") or ""} | '
                         f'{links} | {row["note"]} |')
    return "\n".join(lines)


def main():
    from .smoke_part2 import report

    rows, budget = create_report()
    part2 = report()
    inputs = {p for row in rows for p in row["paths"]}
    inputs.update(path for row in part2["cells"] for path in row["paths"])
    inputs.update(local(ROOT / "logs" / f"{job}.log") for job in part2["holds"])
    inputs.update(local(ROOT / "logs" / f"{job}.log") for job in budget["holds"])
    exclusions = read(T2_EXCLUSIONS) if T2_EXCLUSIONS.is_file() else None
    if exclusions:
        inputs.add(local(T2_EXCLUSIONS))
    script = ROOT / "code/swarm/smoke_report.py"
    path = RESULTS / "report_data.json"
    existing = read(path) if path.is_file() else {}
    input_hashes = {p: hash_file(ROOT / p) for p in sorted(inputs)}
    existing["smoke"] = {"cells": rows, "budget": budget, "part2": part2, "matharena_exclusions": exclusions,
                         "script": local(script), "script_sha256": hash_file(script), "input_sha256": input_hashes}
    write_json(path, existing)
    (ROOT / "SMOKE_REPORT.md").write_text(render(rows, budget, exclusions, input_hashes.get(local(T2_EXCLUSIONS)), part2))


if __name__ == "__main__":
    main()
