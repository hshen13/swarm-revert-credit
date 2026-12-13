"""Summarize the registered 09a grid from matched problem-level results."""
from itertools import combinations
from statistics import mean, median
from xml.sax.saxutils import escape

import numpy as np

from .baseline_report import interval
from .information import Bootstrap
from .ours_v3 import CELLS, REFERENCES, read
from .ours_v3_grid import FACTORIAL, FACTOR_LEVELS, GRID, GRID_PLAN, measure
from .ours_v3_report import (
    POSITIONS, REFERENCE_NAMES, accuracy, fmt, fmt_interval, gold_hops, interval_between, one_agent_curve,
    reference_summary, v3_hops,
)
from .runtime import ROOT
from .smoke_budget import gpu_holds
from .smoke_report import hash_file, local
from .tasks import load_problems


def critical_tokens(row):
    total = row["plan"]["completion_tokens"] if row.get("plan") else 0
    for wave in row["waves"]:
        total += max((reader["call"]["completion_tokens"] for reader in wave["readers"]), default=0)
        answers = wave.get("answerer_calls", [wave["answerer"]] if wave["answerer"] else [])
        total += max((call["completion_tokens"] for call in answers), default=0)
        probes = wave.get("probe_calls", [])
        for retry in (False, True):
            total += max((call["completion_tokens"] for call in probes
                          if call["action"].endswith(":labels") == retry), default=0)
    return total


def summary(rows, records, hops, default, bootstrap):
    coverage, _ = v3_hops(rows, records, hops)
    votes = [wave["answerer_distinct_outputs"] for row in rows for wave in row["waves"]
             if len(wave.get("answerer_calls", ())) > 1]
    return {
        **accuracy(rows, default, bootstrap), "items": len(rows), "hop_coverage": coverage,
        "median_seconds": median(row["seconds"] for row in rows),
        "mean_seconds": mean(row["seconds"] for row in rows),
        "mean_critical_tokens": mean(critical_tokens(row) for row in rows),
        "mean_waves": mean(sum(bool(wave["readers"]) for wave in row["waves"]) for row in rows),
        "mean_cards": mean(len(row["waves"][-1]["board"]) for row in rows),
        "mean_distinct_vote_outputs": mean(votes) if votes else None,
    }


def factorial_effects(rows, bootstrap):
    if not all(label in rows for label in FACTORIAL):
        return None
    by_cell = {}
    for label in FACTORIAL:
        by_id = {row["problem"]: row for row in rows[label]}
        by_cell[label] = {metric: np.array([by_id[key][metric] for key in bootstrap.problems])
                          for metric in ("em", "seconds")}
    terms = [(key,) for key in FACTOR_LEVELS] + list(combinations(FACTOR_LEVELS, 2))
    output = {}
    for term in terms:
        signs = {
            label: (-1) ** sum(getattr(setting, key) == FACTOR_LEVELS[key][0] for key in term)
            for label, setting in FACTORIAL.items()
        }
        group_size = len(FACTORIAL) // (2 ** len(term))
        output[" × ".join(term)] = {
            metric: interval(sum(signs[label] * values[metric] for label, values in by_cell.items())
                             / group_size, bootstrap)
            for metric in ("em", "seconds")
        }
    return output


def point(row):
    return row["median_seconds"], row["em"]["mean"]


def nondominated(cells, refs):
    points = {key: point(row) for key, row in cells.items()}
    curve = sorted(point(row) for row in refs.values())
    keep = []
    for key, (seconds, em) in points.items():
        at_time = [(seconds, interval_between(a, b, seconds, 0)) for a, b in zip(curve, curve[1:])
                   if a[0] < seconds < b[0]]
        others = [other for name, other in points.items() if name != key] + curve + at_time
        if not any(t <= seconds and y >= em and (t < seconds or y > em) for t, y in others):
            keep.append(key)
    return keep


def gather_grid():
    if not GRID_PLAN.is_file():
        return None
    inputs = {}

    def recorded(path):
        inputs[local(path)] = hash_file(path)
        return read(path)

    plan = recorded(GRID_PLAN)
    for path in ("data/raw/musique_dev.jsonl", "data/musique/dev.jsonl", plan["amendment_09_plan"]["path"]):
        inputs[path] = hash_file(ROOT / path)
    records = {item.id: item for item in load_problems("musique", "dev")}
    hops = gold_hops()
    bootstraps = {phase: Bootstrap.create(plan[phase]) for phase in ("selection", "confirmation")}
    bases = {}
    for base in CELLS:
        engine_path = GRID / base / "engine.json"
        engine = recorded(engine_path) if engine_path.is_file() else None
        choice_path = GRID / base / "selection.json"
        choice = recorded(choice_path) if choice_path.is_file() else None
        best_path = GRID / base / "best_of_each.json"
        best = recorded(best_path) if best_path.is_file() else choice
        settings = plan["cells"].copy()
        if best:
            settings[best["best_levels_cell"]] = best["best_levels"]
        exit_path = ROOT / "queue" / f"grid_09a_{base}.exit"
        exit_code = recorded(exit_path) if exit_path.is_file() else None
        data = bases[base] = {"engine": engine, "choice": choice, "exit": exit_code, "settings": settings}
        confirmed = ("base", choice["selected"], choice["highest_em"]) if choice else ("base",)
        for phase, labels in (("selection", settings), ("confirmation", dict.fromkeys(filter(None, confirmed)))):
            ids, bootstrap = plan[phase], bootstraps[phase]
            raw = {label: measure(base, phase, label, ids, recorded) for label in (*labels, *REFERENCES)}
            complete = {label: rows for label, rows in raw.items() if len(rows) == len(ids)}
            default = {row["problem"]: row for row in raw["default"]}
            refs = {key: reference_summary(complete[key], default, bootstrap)
                    for key in REFERENCES if key in complete}
            cells = {key: summary(complete[key], records, hops, default, bootstrap)
                     for key in labels if key in complete}
            table = data[phase] = {"refs": refs, "cells": cells,
                                   "counts": {key: len(rows) for key, rows in raw.items()}}
            if phase == "selection":
                table["effects"] = factorial_effects(complete, bootstrap)
                table["nondominated"] = nondominated(cells, refs) if len(refs) == len(REFERENCES) else None
            elif len(refs) == len(REFERENCES):
                for cell in cells.values():
                    cell["curve"] = one_agent_curve(cell, refs)
                table["default_em_target"] = 1.5 * refs["default"]["em"]["mean"]
    holds = {}
    for path, start, end in gpu_holds(ROOT / "logs", "grid_09a_*.log"):
        inputs[local(path)] = hash_file(path)
        holds[path.stem] = (end - start).total_seconds()
    return {
        "bases": bases, "holds": holds, "locked_seconds": sum(holds.values()), "input_sha256": inputs,
        "script_sha256": {name: hash_file(ROOT / name) for name in (
            "code/swarm/ours_v3.py", "code/swarm/ours_v3_grid.py",
            "code/swarm/ours_v3_report.py", "code/swarm/ours_v3_grid_report.py",
            "code/swarm/ours_v2.py", "queue/smoke_v2.sh", "queue/smoke_v2_a28.sh",
        )},
    }


def switch_text(settings):
    names = ("board", "check", "reader", "answerer", "attempts", "plan", "probe", "vote")
    return " / ".join(str(settings[key]) for key in names) + (
        f" / {settings['reader_cap']} tokens" if settings["reader_cap"] != 64 else "")


def curve_reading(row, key):
    if "curve" not in row:
        return "—"
    value = row["curve"][key]
    detail = ""
    if value["outside"]:
        seconds, em = value["nearest_point"]
        detail = f" (nearest {fmt(seconds)} s / {fmt(em)} EM)"
    return fmt(value["ratio"]) + detail


def render_grid(data):
    lines = [
        "", "## Combinations", "",
        f"Amendment 09a used {data['locked_seconds'] / 3600:.3f} of 4 GPU-hours across completed holds.",
        "Selection uses MuSiQue development items 51–100 and confirmation uses items 101–200. "
        "The selection base cell and the three reference points reuse the Amendment 09 measurements. "
        "For best-of-each, each switch level is ranked by mean EM across the factorial and one-switch cells "
        "containing that level, with ties broken by the median of those cells’ median times.",
        "With checking off and the probe on, the probe evaluates all non-NONE outputs. "
        "Early vote batches count MORE as a vote to continue.",
        "", "Critical-path tokens sum the longest reader and answerer sequences per wave plus any plan and "
        "probe batches. The seconds effect uses per-task wall time. The scatter and selection use the median.",
    ]
    for base, values in data["bases"].items():
        selection = values["selection"]
        lines += ["", f"### {base}", "",
                  "| Selection cell | Board / check / reader / answerer / attempts / plan / probe / vote | Items | EM | F1 | "
                  "Median s | Mean s | Mean path tokens | Mean waves | Mean cards | Distinct vote outputs | "
                  "Hop coverage first / middle / last |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for key, setting in values["settings"].items():
            if key not in selection["cells"]:
                lines.append(f"| {key} | {switch_text(setting)} | {selection['counts'][key]}/50 | | | | | | | | | |")
                continue
            row = selection["cells"][key]
            cells = [key, switch_text(setting), str(row["items"]), fmt(row["em"]["mean"]), fmt(row["f1"]["mean"])]
            cells += [fmt(row[col]) for col in
                      ("median_seconds", "mean_seconds", "mean_critical_tokens", "mean_waves", "mean_cards",
                       "mean_distinct_vote_outputs")]
            cells.append(" / ".join(fmt(row["hop_coverage"][p]["share"]) for p in POSITIONS))
            lines.append("| " + " | ".join(cells) + " |")
        if values["exit"] not in (None, 0):
            lines += ["", f"The GPU link exited {values['exit']}. Incomplete cells show their saved item counts."]
        if choice := values["choice"]:
            selected = choice["selected"] or "no cell qualified"
            lines += ["", f"Selected under the default reference’s time limit **{selected}**. Highest EM "
                      f"**{choice['highest_em']}**. Best-of-each **{choice['best_levels_cell']}**."]
        if selection["cells"] and selection["refs"]:
            lines += ["", f"![{base} exact match against seconds](results/smoke_v3/combinations/{base}/scatter.svg)"]
        if selection["nondominated"] is not None:
            frontier = ", ".join(selection["nondominated"]) or "none"
            lines += ["", f"Non-dominated measured cells **{frontier}**."]
        if effects := selection["effects"]:
            lines += ["", "Each main effect is the second level minus the first, averaged over the other "
                      "switches. Each interaction is a difference of differences. Intervals use 10,000 "
                      "paired problem bootstrap draws.", "", "| Switch or interaction | Δ EM (95% CI) | Δ seconds (95% CI) |",
                      "|---|---|---|"]
            lines.extend(f"| {name} | {fmt_interval(row['em'])} | {fmt_interval(row['seconds'])} |"
                         for name, row in effects.items())
        confirm = values["confirmation"]
        if values["choice"]:
            lines += ["", "| Confirmation cell | Items | EM (95% CI) | F1 (95% CI) | Median s | Mean s | Timed items | "
                      "Equal-EM speed ratio | Equal-time EM ratio | 1.5 × default EM |",
                      "|---|---:|---|---|---:|---:|---:|---|---|---:|"]
            for key, count in confirm["counts"].items():
                name = f"reference: one agent, {REFERENCE_NAMES[key]}" if key in REFERENCES else key
                row = confirm["refs"].get(key, confirm["cells"].get(key))
                if row is None:
                    lines.append(f"| {name} | {count}/100 | | | | | | | | |")
                    continue
                cells = [name, str(count), fmt_interval(row["em"]), fmt_interval(row["f1"]),
                         fmt(row["median_seconds"]), fmt(row["mean_seconds"]), str(row.get("timed_items", count))]
                cells += [curve_reading(row, key) for key in ("equal_accuracy_speed_ratio", "equal_time_em_ratio")]
                cells += [fmt(confirm.get("default_em_target")) if "curve" in row else "—"]
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save_scatter(data):
    for base, result in data["bases"].items():
        selection = result["selection"]
        cells = {key: point(row) for key, row in selection["cells"].items()}
        refs = {key: point(row) for key, row in selection["refs"].items()}
        if not cells or not refs:
            continue
        maximum = max(x for x, _ in (*cells.values(), *refs.values())) * 1.05

        def coords(x, y):
            return 75 + 640 * x / maximum, 355 - 295 * y

        svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 435" role="img">',
               '<rect width="760" height="435" fill="white"/>',
               '<g font-family="sans-serif" font-size="13" fill="#17283c">',
               f'<text x="75" y="28" font-size="19">{escape(base)} | MuSiQue selection</text>',
               '<text x="395" y="409" text-anchor="middle">Median seconds per task</text>',
               '<text x="19" y="207" transform="rotate(-90 19 207)" text-anchor="middle">Exact match</text>']
        for tick in range(6):
            y = coords(0, tick / 5)[1]
            x = coords(maximum * tick / 5, 0)[0]
            svg += [f'<path d="M75 {y:g}H715" stroke="#dce3ea"/>',
                    f'<text x="64" y="{y + 4:g}" text-anchor="end">{tick / 5:.1f}</text>',
                    f'<text x="{x:g}" y="375" text-anchor="middle">{maximum * tick / 5:.2g}</text>']
        ordered = sorted(refs.values())
        poly = " ".join(f"{x:.2f},{y:.2f}" for x, y in (coords(*value) for value in ordered))
        svg += [f'<polyline points="{poly}" fill="none" stroke="#b04326" stroke-width="2"/>']
        for label, value in cells.items():
            x, y = coords(*value)
            title = escape(f"{label} · {value[0]:.3f} s · {value[1]:.3f} EM")
            svg += [f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="#24738c"><title>{title}</title></circle>']
        for key, value in refs.items():
            x, y = coords(*value)
            title = escape(REFERENCE_NAMES[key])
            svg += [f'<rect x="{x - 4:.2f}" y="{y - 4:.2f}" width="8" height="8" fill="#b04326">',
                    f"<title>{title}</title></rect>"]
        svg += ['<circle cx="553" cy="28" r="4.5" fill="#24738c"/>',
                '<text x="564" y="32">Grid cell</text>',
                '<rect x="632" y="24" width="8" height="8" fill="#b04326"/>',
                '<text x="647" y="32">One agent</text>', "</g></svg>"]
        path = GRID / base / "scatter.svg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(svg) + "\n")
