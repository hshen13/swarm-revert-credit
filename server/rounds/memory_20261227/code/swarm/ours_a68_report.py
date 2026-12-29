"""Report common-session measurements alongside the recorded accuracy."""

import numpy as np

from .information import Bootstrap
from .ours_a68 import JOB, OUT
from .ours_v3 import read, source
from .ours_v4_report import fmt, interval
from .runtime import ROOT
from .smoke_budget import gpu_holds


def speed_comparison(entry, reference, bootstrap, *, normalize=False):
    def task_seconds(summary):
        rows = summary["task_timing"]
        assert set(rows) == set(bootstrap.problems)
        return np.array([rows[problem]["seconds"] / (
            summary["probe_seconds_per_step"][rows[problem]["block"] - 1] if normalize else 1)
            for problem in bootstrap.problems])

    arm, control = task_seconds(entry), task_seconds(reference)
    draws = control[bootstrap.draws].mean(axis=1) / arm[bootstrap.draws].mean(axis=1)
    return {"mean": float(control.mean() / arm.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def gather(inputs, scripts):
    exit_path = ROOT / "queue" / f"{JOB}.exit"
    plan_path = OUT / "plan.json"
    if not exit_path.is_file() or not plan_path.is_file():
        return None

    def record(path):
        entry = source(path)
        inputs[entry["path"]] = entry["sha256"]

    for name in ("ours_a68.py", "ours_a68_report.py", "ours_a12.py", "ours_a13_relay.py", "ours_a19_train.py", "engine.py"):
        entry = source(ROOT / "code/swarm" / name)
        scripts[entry["path"]] = entry["sha256"]
    entry = source(ROOT / "queue/timing_a68.sh")
    scripts[entry["path"]] = entry["sha256"]
    record(exit_path)
    record(plan_path)
    plan = read(plan_path)
    lock_seconds = 0
    for log, start, stop in gpu_holds(ROOT / "logs", f"{JOB}.log"):
        record(log)
        lock_seconds += int((stop - start).total_seconds()) + 1
    checkpoints = []
    for index, entry in enumerate(plan["checkpoints"], 1):
        folder = OUT / f"checkpoint_{index:02}"
        summary = folder / "summary.json"
        if saved := entry.get("evaluation"):
            inputs[saved["path"]] = saved["sha256"]
        if not summary.is_file():
            checkpoints.append({**entry, "completed": False})
            continue
        saved = read(summary)
        recorded_folder = (ROOT / entry["evaluation"]["path"]).parent
        for task in saved["task_timing"]:
            name = f"{task.replace(':', '_')}.json"
            record(recorded_folder / name)
            record(folder / name)
        for block in folder.glob("block_*.json"):
            record(block)
        for adapter in saved["adapter_sources"]:
            inputs[adapter["path"]] = adapter["sha256"]
        record(summary)
        checkpoints.append({**entry, **saved, "completed": True})

    reference = next((entry for entry in checkpoints if entry["label"] == "S" and entry["completed"]), None)
    if reference:
        bootstrap = Bootstrap.create(reference["task_timing"])
        for entry in checkpoints:
            if entry["completed"]:
                entry["speed_vs_s"] = {"raw": speed_comparison(entry, reference, bootstrap),
                                        "probe_normalized": speed_comparison(entry, reference, bootstrap, normalize=True)}
    return {**plan, "checkpoints": checkpoints, "charged_lock_seconds": lock_seconds,
            "exit_code": int(exit_path.read_text())}


def render(data):
    lines = ["", "## Common-session timing", "",
             "A68 re-times the original ungated development evaluation with a fresh engine for each checkpoint. "
             "Rows follow the randomized order. Task times exclude model loading and the fixed decode probe after "
             "each ten-task block. The first-batch metrics use wave 1 for swarms and the only call for BL-1GRPO. "
             "Decode-step time uses the batch wall time divided by the longest completion. The EM and F1 values "
             "come from the recorded evaluations. Answer changes count exact differences in parsed text.", "",
             "Task-rate ratios divide S’s mean task time by the checkpoint’s mean on the same tasks. The normalized "
             "ratio first divides task times by their block’s 128-token probe decode seconds per step. Intervals "
             "use paired 95% problem-cluster bootstraps.", "",
             f'The session used {data["charged_lock_seconds"]:,} of {data["hold_cap_seconds"]:,} GPU-lock seconds.', "",
             "| Order | Checkpoint | EM | F1 | Load s | Mean s/task | Median s/task | First-token ms | Median ms/step | "
             "Answers changed | Task rate vs S [95% CI] | Probe-normalized task rate vs S [95% CI] |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for index, entry in enumerate(data["checkpoints"], 1):
        label = entry["label"] + (f' u{entry["step"]}' if entry["step"] else "")
        if not entry["completed"]:
            reason = entry.get("unavailable", "Timing incomplete")
            lines.append(f"| {index} | {label} ({reason}) |" + " — |" * 10)
            continue
        accuracy = entry["recorded_accuracy"]
        speed = entry.get("speed_vs_s", {})
        values = [fmt(accuracy[key]["mean"]) for key in ("em", "f1")]
        values.extend(fmt(entry[key]) for key in ("load_seconds", "mean_task_seconds", "median_task_seconds"))
        values.extend(f"{1000 * entry[key]:.1f}" for key in ("mean_first_batch_ttft", "median_first_batch_seconds_per_step"))
        values.append(f'{entry["answers_changed"]}/{entry["tasks"]}')
        values.extend(interval(speed.get(key)) for key in ("raw", "probe_normalized"))
        lines.append(f"| {index} | {label} | " + " | ".join(values) + " |")
    return lines
