"""Report completed and partial 05a/05a2 measurements with task bootstrap intervals."""
from collections import Counter
from hashlib import sha256

import numpy as np

from .derived_setup import read
from .matharena_score import FAILURES
from .runtime import ROOT, guarded, write_json
from .smoke_budget import LOCK_EVENT, gpu_holds
from .smoke_report import hash_file, local
from .varcomp_collect import OUT, cell_timing_path
from .varcomp_metrics import CHAINS, summarize, summarize_addendum, task_addendum, task_moments


GEMMA_UNMEASURED = [
    {"model": "gemma4_12b", "task": task, "reason": "A49 closed the pilot before Gemma P-1"}
    for task in ("T1", "T2", "T4")
]


def results(previous=None):
    previous = previous or {}
    script_hashes = {local(path): hash_file(path) for path in (
        ROOT / "code/swarm" / name for name in ("varcomp_report.py", "varcomp_metrics.py", "varcomp_collect.py"))}
    metrics_path = "code/swarm/varcomp_metrics.py"
    prior_cells = {}
    if previous.get("script_sha256", {}).get(metrics_path) == script_hashes[metrics_path]:
        prior_cells = {(cell["design"]["model"], cell["design"]["task"]): cell for cell in previous["cells"]}
    prior_inputs = previous.get("input_sha256", {})
    inputs = {}

    cells = []
    for path in sorted(OUT.glob("*/*/design.json")):
        folder = path.parent
        design = read(path)
        timing = cell_timing_path(folder)
        finished = folder / "complete.json"
        task_paths = sorted(folder.glob("task_*.json"))
        gold_source = design.get("gold_reference_source")
        reference_inputs = (ROOT / gold_source,) if gold_source else ()
        cell_inputs = {local(source): hash_file(source)
                       for source in (path, *task_paths, timing, finished, *reference_inputs) if source.is_file()}
        inputs.update(cell_inputs)
        prefix = local(folder) + "/"
        old_inputs = {source: digest for source, digest in prior_inputs.items()
                      if source.startswith(prefix) or source in (local(timing), gold_source)}
        prior = prior_cells.get((design["model"], design["task"]))
        if prior is not None and cell_inputs == old_inputs and bool(prior["timing"]) == timing.is_file():
            cells.append(prior)
            continue
        times = read(timing) if timing.is_file() else None
        completion = read(finished) if finished.is_file() else None
        tasks, addendum, counts = {}, {}, Counter()
        checker = Counter()
        for task_path in task_paths:
            row = read(task_path)
            counts["examined"] += 1
            if skipped := row.get("skipped"):
                counts[skipped] += 1
                continue
            if "moments" in row:
                tasks[row["task"]] = row["moments"]
            else:
                boards = row["boards"]
                chains = tuple(dict.fromkeys(board["chain"] for board in boards))
                blocks = [[board for board in boards if board["chain"] == chain] for chain in chains]
                outcomes = np.asarray([[[item["correct"] for item in board["readouts"]] for board in block]
                                       for block in blocks])
                signs = 2 * np.asarray([[board["inclusion"] for board in block] for block in blocks]) - 1
                likelihoods = np.asarray([[board["likelihood"] for board in block] for block in blocks])
                tasks[row["task"]] = task_moments(outcomes[:CHAINS], signs[:CHAINS], likelihoods[:CHAINS])
                addendum[row["task"]] = task_addendum(outcomes, signs, likelihoods, row["earlier_boards"])
            counts["readouts"] += sum(len(board["readouts"]) for board in row["boards"])
            counts["readouts_cut"] += sum(item["call"]["finish"] == "length"
                                          for board in row["boards"] for item in board["readouts"])
            counts["posts"] += len(row["post_calls"])
            counts["posts_cut"] += sum(call["finish"] == "length" for call in row["post_calls"])
            counts["board_cuts"] += row["board_cuts"]
            counts["earlier_likelihood_cuts"] += sum(board["cut"] for board in row.get("earlier_boards", []))
            counts["unparsable_readouts"] += row["unparsable_readouts"]
            checker.update(row["checker"])
        if not counts:
            continue
        constants = times["times"] if times else None
        analysis = summarize(tasks, constants)
        analysis["05a2"] = summarize_addendum(addendum, tasks, constants)
        cells.append({"design": design, "measured_task_ids": list(tasks), "timing": times, "analysis": analysis,
                      "counts": {"readouts": 0, **counts},
                      "checker": dict(checker), "completion": completion})
    holds = []
    for path, start, stop in gpu_holds(ROOT / "logs", "varcomp_link_*.log"):
        lock_events = "".join(line for line in path.read_text().splitlines(keepends=True) if LOCK_EVENT.match(line))
        holds.append({"log": local(path), "start": start.isoformat(), "stop": stop.isoformat(),
                      "gpu_seconds": (stop - start).total_seconds(),
                      "lock_events_sha256": sha256(lock_events.encode()).hexdigest()})
    return {"cells": cells, "unmeasured": GEMMA_UNMEASURED, "holds": holds,
            "gpu_seconds": sum(hold["gpu_seconds"] for hold in holds),
            "script_sha256": script_hashes, "input_sha256": inputs}


def render(data):
    names = {"p": "Readout success probability", "sigma_y_squared": "Outcome variance", "between_tasks": "Between tasks",
             "between_chains": "Between chains", "nu_b": "Between boards", "nu_o": "Between readouts",
             "fraction_always_wrong": "Share of tasks always wrong", "fraction_always_correct": "Share of tasks always correct",
             "post_contrast_noise": "Post contrast noise", "a_prime": "Post contrast variance after noise subtraction",
             "team_reliability": "Team reward reliability proxy", "likelihood_board_r_squared": "Likelihood explained board variance",
             "likelihood_contrast_correlation": "Likelihood and outcome contrast correlation", "optimal_boards": "Optimal boards",
             "optimal_readouts": "Optimal readouts", "min_phi": "Minimum variance times cost", "gamma": "Gain over team outcome",
             "gamma_upper_bound": "Upper bound on gain", "optimal_boards_lower_bound": "Lower bound on optimal boards",
             "random_final_board_correctness": "Accuracy averaged over all 16 boards",
             "all_posts_correctness": "Accuracy with all posts written (plain I5)",
             "a_det": "Leave-one-out contrast variance after noise subtraction",
             "leave_one_out_noise": "Leave-one-out contrast noise",
             "leave_and_half_correlation": "Leave-one-out and inclusion contrast correlation",
             "leave_likelihood_correlation": "Leave-one-out likelihood and outcome contrast correlation",
             "walsh_order_1": "First-order Walsh mean square after noise subtraction",
             "walsh_order_2": "Second-order Walsh mean square after noise subtraction",
             "optimal_keep_total_readouts": "Optimal total keep-all readouts",
             "min_phi_det": "Minimum keep-all variance times cost",
             "keep_signal_per_variance_time": "Keep-all signal per variance-time",
             "half_signal_per_variance_time": "Half-write signal per variance-time",
             "team_signal_per_variance_time": "Team outcome signal per variance-time",
             "likelihood_chain_r_squared": "Chain outcome variance explained by monotone likelihood fit",
             "likelihood_post_variance": "Post likelihood contrast variance on the probability scale",
             "written_likelihood_post_mean": "Mean probability contrast for written posts"}

    def table(metrics):
        rows = ["| Measure | Estimate | 95% interval |", "|---|---|---|"]
        for name, datum in metrics.items():
            if isinstance(datum, dict):
                value = "Undefined" if datum["value"] is None else str(datum["value"])
                bounds = "" if datum["ci95"] is None else str(datum["ci95"])
            else:
                value, bounds = str(datum), ""
            rows.append(f"| {names[name]} | {value} | {bounds} |")
        return rows

    lines = ["# Swarm outcome variance under 05a and 05a2", "",
             f'Completed GPU holds used {data["gpu_seconds"] / 3600} of 4.5 GPU-hours.',
             "", "The remaining GPU allowance is divided among unfinished T1 and T2 cells at dispatch. "
             "Every measured task includes all three chains. Optional T4 uses time left after the core cells.",
             "", "Intervals resample tasks. Allocation intervals condition on the measured engine times. "
             "For the keep-all team comparison, outcome variance comes from the all-posts board. "
             "The continuous readout allocation gives the all-posts board twice as many readouts as each one-post removal when N = 4.",
             "", "Earlier-round likelihood calibration fits a nondecreasing curve to the mean outcome over the "
             "final boards of the chain. It refits the curve in each bootstrap sample. Changed boards are scored "
             "by interpolating within the fitted range and clipping to the endpoints outside that range."]
    if data.get("unmeasured"):
        lines += ["", "## Unmeasured cells", "", "| Base | Task | Reason |", "| --- | --- | --- |"]
        for cell in data["unmeasured"]:
            lines.append(f'| {cell["model"]} | {cell["task"]} | {cell["reason"]} |')
    for cell in data["cells"]:
        design, counts = cell["design"], cell["counts"]
        lines += ["", f'## {design["model"]} on {design["task"]}', "",
                  f'{len(cell["measured_task_ids"])} of {len(design["task_ids"])} tasks have measurements under '
                  f'{" and ".join(design.get("amendments", ["05a"]))}. '
                  f'{counts.get("over_64_tokens", 0)} had gold answers over 64 tokens and '
                  f'{counts.get("no_gold_answer", 0)} had no gold answer.',
                  f'The context cap cut {counts.get("board_cuts", 0)} boards. '
                  f'It also cut {counts.get("earlier_likelihood_cuts", 0)} earlier likelihood boards. '
                  f'{counts.get("unparsable_readouts", 0)} of {counts["readouts"]} readouts were unparsable.']
        if (cell.get("completion") or {}).get("stop_reason") == "gpu_budget_share":
            lines.append("The cell reached its share of the GPU allowance.")
        if design.get("gold_reference_source"):
            lines.append("For likelihood scoring, each APPS task uses the first solution in the pinned source record.")
        if counts["readouts"]:
            lines.append(f'The completion cap cut {counts["readouts_cut"]} of {counts["readouts"]} readouts '
                         f'({counts["readouts_cut"] / counts["readouts"]:.1%}) and '
                         f'{counts["posts_cut"]} of {counts["posts"]} posts ({counts["posts_cut"] / counts["posts"]:.1%}).')
        if checker := cell["checker"]:
            if checker["answers"]:
                failures = ", ".join(f"{checker.get(reason, 0)} {reason}" for reason in FAILURES)
                lines.append(f'The checker recorded {failures} across {checker["answers"]} answers.')
        if timing := cell["timing"]:
            lines += ["", "| Engine time | Median seconds | Repeat range |", "|---|---|---|"]
            for key, name in (("c_chain", "One chain with one readout"), ("c_board", "Marginal board prefill"),
                              ("c_read", "Marginal readout decode")):
                repeats = [repeat[key] for repeat in timing["repeats"]]
                lines.append(f'| {name} | {timing["times"][key]} | {min(repeats)} to {max(repeats)} |')
        elif cell.get("completion") and not cell["measured_task_ids"]:
            lines.append("The timing sweep requires a measured task.")
        else:
            lines.append("The timing sweep for this cell is pending.")
        for key, label in (("all_tasks", "All measured tasks"), ("mixed_tasks", "Tasks with both correct and incorrect readouts")):
            stats = cell["analysis"][key]
            if stats is None:
                continue
            lines += ["", f'### {label} under half writes ({stats["tasks"]})', "", *table(stats["metrics"])]
            if not stats["a_prime_distinguishable_from_zero"]:
                lines += ["", "The post contrast variance is indistinguishable from zero at the 95% level."]
        for chain_type, stats in cell["analysis"]["05a2"].items():
            label = {"half": "Half writes", "keep_all": "Keep-all writes in earlier rounds"}[chain_type]
            lines += ["", f"### {label}", "", *table(stats["metrics"])]
            for round_index, metrics in stats["earlier_rounds"].items():
                lines += ["", f"#### Round {round_index} likelihood scores", "", *table(metrics)]
    return "\n".join([*lines, ""])


def main():
    report = ROOT / "VARCOMP_REPORT.md"
    report_data = ROOT / "results/report_data.json"
    existing = read(report_data) if report_data.is_file() else {}
    data = results(existing.get("varcomp"))
    if not data["cells"]:
        return
    if existing.get("varcomp") != data or not report.is_file():
        report.write_text(render(data))
        write_json(report_data, {**existing, "varcomp": data})


if __name__ == "__main__":
    guarded(main)
