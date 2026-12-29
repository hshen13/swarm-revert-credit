"""Render the A22 width measurements from their raw per-cell and per-task files."""
from collections import defaultdict
import re

import numpy as np

from .derived_setup import read
from .runtime import MODELS, ROOT, SEED, write_json
from .smoke_budget import gpu_holds
from .smoke_report import hash_file, local
from .width_decode import LENGTHS, OUT, WIDTHS


PROBE_EXIT = re.compile(r"^Width (\S+) (E[14]) exited (\d+)$", re.MULTILINE)


def fit_step_time(cells):
    cells = [cell for cell in cells if cell["status"] == "measured"]
    if len(cells) < 3:
        return None
    x = np.array([cell["width"] * cell["prefix"] for cell in cells], dtype=float)
    if np.ptp(x) == 0:
        return None
    y = np.array([[row["seconds_per_step"] for row in cell["repeats"]] for cell in cells])
    design = np.stack([np.ones_like(x), x], axis=1)
    least_squares = np.linalg.pinv(design)
    intercept, slope = least_squares @ y.mean(axis=1)
    picks = np.random.default_rng(SEED).integers(0, 3, size=(len(cells), 10000, 3))
    draws = least_squares @ np.take_along_axis(y[:, None, :], picks, axis=2).mean(axis=2)
    result = {
        "intercept": float(intercept), "slope": float(slope),
        "intercept_ci95": np.quantile(draws[0], [0.025, 0.975]).tolist(),
        "slope_ci95": np.quantile(draws[1], [0.025, 0.975]).tolist(),
        "weight_to_kv": {}, "cells": len(cells),
    }
    for length in LENGTHS:
        result["weight_to_kv"][str(length)] = float(intercept / (slope * length)) if slope > 0 else None
        baseline = next((row for row in cells if row["prefix"] == length and row["width"] == 1), None)
        if baseline is None:
            continue
        for row in cells:
            if row["prefix"] != length:
                continue
            width = row["width"]
            predicted = intercept + width * slope * length
            matching = [a["tokens_per_second"] / b["tokens_per_second"]
                        for a, b in zip(row["repeats"], baseline["repeats"], strict=True)]
            row["measured_speedup"] = float(np.median(matching))
            row["speedup_range"] = [min(matching), max(matching)]
            row["fitted_speedup"] = float(width * (intercept + slope * length) / predicted) if predicted > 0 else None
    return result


def gather_decode(load):
    measurements = []
    for model in MODELS:
        for engine in ("E1", "E4"):
            directory = OUT / "decode" / model / engine
            load_path = directory / "load.json"
            if not load_path.is_file():
                continue
            startup = load(load_path)
            cells = []
            for length in LENGTHS:
                for width in WIDTHS:
                    repeats = []
                    allocation_failed = False
                    for repeat in range(3):
                        path = directory / f"l{length}_b{width}_r{repeat}.json"
                        if path.is_file():
                            raw = load(path)
                            assert raw["inference_stack"] == startup["inference_stack"]
                            if raw.get("failure") == "out of memory":
                                allocation_failed = True
                                continue
                            repeats.append({key: raw[key] for key in ("seconds_per_step", "tokens_per_second",
                                                                    "prefill_seconds", "peak_gpu_bytes", "preemptions")})
                    status = ("out of memory" if allocation_failed else
                              "KV preemption" if any(r["preemptions"] for r in repeats) else
                              "measured" if len(repeats) == 3 else "incomplete")
                    cells.append({"prefix": length, "width": width, "repeats": repeats, "status": status})
            fitted = fit_step_time(cells)
            widths = defaultdict(dict)
            for length in LENGTHS:
                available = [row for row in cells if row["prefix"] == length and row["status"] == "measured"]
                widths[str(length)]["largest_measured"] = max((row["width"] for row in available), default=None)
                widths[str(length)]["smallest_at_10x"] = min((row["width"] for row in available
                                                             if row.get("measured_speedup", 0) >= 10), default=None)
            measurements.append({"base": model, "engine": engine, "startup": startup, "cells": cells,
                                 "fit": fitted, "widths": dict(widths)})
    return measurements


def render(data):
    def fmt(value, spec=".3g"):
        return "—" if value is None else format(value, spec)

    lines = ["# Width measurements", "", "## Decode time against width", "",
             "Each request emits 256 tokens. Timing starts at the first generated token in the batch and ends at the last. "
             "Decode throughput counts the 255 subsequent tokens per sequence. Prefill ends at the first token. "
             "Peak memory is the vLLM worker’s peak PyTorch allocation. "
             "E4 uses cold submissions with shared prefixes and prefix caching enabled.", ""]
    for job, seconds in data["locked_seconds"].items():
        lines.append(f"{job} used {seconds / 3600:.3f} GPU-hours.")
    if not data["decode"]:
        lines.append("The GPU measurements are pending.")
    for group in data["decode"]:
        lines.extend(("", f'### {group["base"]} {group["engine"]}', "",
                      f'Model load took {group["startup"]["load_seconds"]:.1f} s.'))
        if any(cell["status"] == "incomplete" for cell in group["cells"]):
            exits = data["probe_exits"].get(f'{group["base"]}/{group["engine"]}', [])
            if any(code in (124, 137) for code in exits):
                lines.append("The probe reached its time limit. Any saved repeats for incomplete cells are in the raw results.")
        if fit := group["fit"]:
            lo_i, hi_i = fit["intercept_ci95"]
            lo_s, hi_s = fit["slope_ci95"]
            lines.extend(("", f'Fit over {fit["cells"]} cells. Intercept {fit["intercept"]:.4g} s '
                          f'(95% interval {lo_i:.4g} to {hi_i:.4g}). Slope {fit["slope"]:.4g} s per width × '
                          f'prefix token (95% interval {lo_s:.4g} to {hi_s:.4g}).'))
        for length, widths in group["widths"].items():
            ratio = fmt(group["fit"]["weight_to_kv"][length]) if group["fit"] else "—"
            reached = widths["smallest_at_10x"] or "not reached"
            largest = widths["largest_measured"] or "—"
            lines.extend(("", f'At {length} tokens, fitted W/(κL) is {ratio}. Largest measured width {largest}. '
                          f'First width at 10× speedup {reached}.'))
        lines += ["", "| Prefix tokens | Width | Repeats | Decode tokens/s | Seconds/step | Prefill s | Peak GB | Measured speedup | Fitted speedup |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for cell in group["cells"]:
            repeats = cell["repeats"]
            label = f'{len(repeats)}/3'
            if cell["status"] != "measured":
                label += f' ({cell["status"]})'
            stats = []
            for key, divisor in (("tokens_per_second", 1), ("seconds_per_step", 1),
                                 ("prefill_seconds", 1), ("peak_gpu_bytes", 1e9)):
                values = [r[key] / divisor for r in repeats] if cell["status"] == "measured" else []
                stats.append(f'{np.median(values):.3g} ({min(values):.3g}–{max(values):.3g})' if values else "—")
            ratio = fmt(cell.get("measured_speedup"))
            if "speedup_range" in cell:
                ratio += " (" + "–".join(fmt(v) for v in cell["speedup_range"]) + ")"
            lines.append(f'| {cell["prefix"]} | {cell["width"]} | {label} | {" | ".join(stats)} | '
                         f'{ratio} | {fmt(cell.get("fitted_speedup"))} |')
    lines += ["", "## Success against sample count", "",
              "Each width uses 1,000 draws without replacement per problem. Vote ties use the first sampled answer "
              "in the saved order. Intervals resample problems 10,000 times.", ""]
    for task, found in data["success_available"].items():
        if not found:
            lines.append(f"{task}: not available.")
    for row in data["success"]:
        lines += ["", f'### {row["base"]} {row["dataset"]} {row["arm"]} ({row["stage"]})', "",
                  f'{row["problems"]} problems. No correct answer among all saved samples for {row["none_correct_share"]:.1%}.',
                  "", "| Samples | Any-correct (95% CI) | Elasticity | Vote (95% CI) | Elasticity |",
                  "|---:|---:|---:|---:|---:|"]
        for width, curves in row["curves"].items():
            values = []
            for metric in ("any_correct", "vote"):
                point = curves[metric]
                low, high = point["ci95"]
                values.extend((f'{point["mean"]:.1%} ({low:.1%}–{high:.1%})', fmt(point["elasticity"])))
            lines.append(f'| {width} | {" | ".join(values)} |')
    return "\n".join(lines) + "\n"


def main():
    inputs = {}

    def load(path):
        inputs[local(path)] = hash_file(path)
        return read(path)

    decode = gather_decode(load)
    success = []
    index = OUT / "success/index.json"
    if index.is_file():
        for filename in load(index)["rows"]:
            row = load(ROOT / filename)
            success.append({key: value for key, value in row.items() if key != "per_problem"})
    locked, probe_exits = {}, defaultdict(list)
    for path, start, stop in gpu_holds(ROOT / "logs", "width_*.log"):
        locked[path.stem] = (stop - start).total_seconds()
        inputs[local(path)] = hash_file(path)
        for model, engine, code in PROBE_EXIT.findall(path.read_text()):
            probe_exits[f"{model}/{engine}"].append(int(code))
    scripts = [ROOT / "code/swarm" / name for name in ("width_report.py", "width_decode.py", "width_success.py")]
    data = {"decode": decode, "locked_seconds": locked, "probe_exits": dict(probe_exits), "success": success,
            "success_available": {task: any(row["task"] == task for row in success) for task in ("T1", "T2")},
            "input_sha256": inputs, "script_sha256": {local(path): hash_file(path) for path in scripts}}
    path = ROOT / "results/report_data.json"
    current = read(path) if path.is_file() else {}
    if current.get("width") != data:
        write_json(path, {**current, "width": data})
        (ROOT / "WIDTH_REPORT.md").write_text(render(data))


if __name__ == "__main__":
    main()
