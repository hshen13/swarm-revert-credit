"""Summarize the Amendment 21 measurements and prediction tests."""

from collections import Counter
from statistics import mean

from .ours_a21 import OUT
from .ours_a21_response import CONTRASTS, FIT, SEAL, STEPS, TEST, cell_path
from .ours_v3 import source
from .ours_v4_report import fmt, interval, proportion
from .runtime import ROOT
from .smoke_budget import gpu_holds


def r_squared(values):
    if not values:
        return None
    center = mean(actual for _, actual in values)
    total = sum((actual - center) ** 2 for _, actual in values)
    return 1 - sum((predicted - actual) ** 2 for predicted, actual in values) / total if total else None


def prediction_tests(result):
    cells = result["cells"]
    holdout = result.get("seal", {}).get("predictions", {})
    tests, details = {}, {}

    def cell(e, s=8):
        return cells.get(f"E{e}_S{s}", {}).get("contrasts")

    if cell(6, 1) and cell(6):
        values = {f"S{s} {name}": {"change": row["mean"], "se": row["se"],
                                    "passed": abs(row["mean"]) <= 2 * row["se"] if row["se"] is not None else None}
                  for s in STEPS for name, row in cell(6, s).items()}
        tests["B1"] = all(row["passed"] for row in values.values())
        details["B1"] = values
    if holdout and set(holdout) <= cells.keys():
        pairs = [(expected, cells[key]["contrasts"][name]["mean"])
                 for key, predictions in holdout.items() for name, expected in predictions.items()]
        result_r2 = r_squared(pairs)
        tests["B2"] = result_r2 >= 0.6 if result_r2 is not None else None
        details["B2"] = {"r2": result_r2, "n": len(pairs),
                         "by_contrast": {name: r_squared([(preds[name], cells[key]["contrasts"][name]["mean"])
                                                         for key, preds in holdout.items() if name in preds])
                                         for name in CONTRASTS}}
    if cell(4) and cell(5) and cell(1):
        name = "P3 exact − sentence"
        e1, e4, e5 = (cell(est)[name]["mean"] for est in (1, 4, 5))
        tests["B3"] = e4 < 0 and e5 > 0 and e1 <= 0
        details["B3"] = {"E1": e1, "E4": e4, "E5": e5}
    if cell(4) and cell(7):
        thresholds = {name: {"E7_magnitude": abs(row["mean"]), "E4_third": abs(cell(4)[name]["mean"]) / 3}
                      for name, row in cell(7).items()}
        tests["B4"] = all(row["E7_magnitude"] < row["E4_third"] for row in thresholds.values())
        details["B4"] = thresholds
    if cell(2, 1) and cell(2):
        name = "P1 VALUE − NONE"
        change = cell(2, 1)[name]["mean"]
        ratio = cell(2)[name]["mean"] / change if change else None
        tests["B5"] = 3 <= ratio <= 8 if ratio is not None else None
        details["B5"] = {"S8_to_S1_ratio": ratio}
    return tests, details


def gather(load, record):
    result = {}
    for measure, cap in (("A", 720), ("B", 10800), ("C", 1800)):
        holds = list(gpu_holds(ROOT / "logs", f"a21_{measure}*.log"))
        for path, _, _ in holds:
            record(path)
        result[f"{measure}_lock"] = {"used": sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds),
                                    "cap": cap}
    for name in ("A", "C"):
        if rows := load(OUT / f"{name}.json"):
            result[name] = rows
    if a := result.get("A"):
        original = [row for row in a["positions"] if row["source"] == "repeatability"]
        a["positions_without_requests"] = sum(not row["requests"] for row in original)
        a["supplemental_positions"] = len(a["positions"]) - len(original)
        a["by_wave"] = {}
        for wave in sorted({row["board_wave"] for row in a["pairs"]}):
            group = [row for row in a["pairs"] if row["board_wave"] == wave]
            a["by_wave"][str(wave)] = {"pairs": len(group),
                                       "text_changes": sum(not row["text_identical"] for row in group),
                                       "value_changes": sum(row["value_changed"] for row in group)}
    probes = load(OUT / "B/probes.json")
    weights = load(OUT / "B/shares.json")
    cells = {}
    for est in FIT + TEST:
        for steps in STEPS:
            if cell := load(cell_path(est, steps)):
                cells[f"{est}_S{steps}"] = {k: v for k, v in cell.items() if k != "probe_changes"}
    if probes and weights:
        load(OUT / "B/removals.json")
        load(OUT / "B/base.json")
        b = {"probe_counts": dict(Counter(probe["type"] for probe in probes["probes"])),
             "fallback_triggers": sum(probe.get("fallback_trigger", False) for probe in probes["probes"]),
             "probe_omissions": probes["omitted"], "cells": cells,
             **{k: v for k, v in weights.items() if k not in ("weights", "inputs")}}
        if sealed := load(SEAL):
            b["seal"] = sealed
            b["seal_source"] = source(SEAL)
        b["predictions"], b["prediction_details"] = prediction_tests(b)
        result["B"] = b
    return result


def decision(value):
    return "Unmeasured" if value is None else "Passed" if value else "Failed"


def render(result):
    lines = ["", "## Amendment 21", "", "### A. Decoding noise floor", ""]
    if a := result.get("A"):
        lines += [f'{a["positions_without_requests"]}/{a["saved_board_positions"]} original board positions '
                  f'produced no next-wave reader requests. The run used {a["supplemental_positions"]} '
                  'supplemental positions from arm F.',
                  f'Exact text matched in {a["text_identical"]}/{a["pair_count"]} request pairs. '
                  f'VALUE changed in {a["value_changed"]}/{a["pair_count"]}. '
                  f'Prediction A **{decision(a["passed"]).lower()}**.', "",
                  "| Board wave | Request pairs | Text changes | VALUE changes |", "| ---: | ---: | ---: | ---: |"]
        for wave, row in a["by_wave"].items():
            pairs = row["pairs"]
            lines.append(f'| {wave} | {pairs} | {row["text_changes"] / pairs:.1%} | '
                         f'{row["value_changes"] / pairs:.1%} |')
        lines.append("")
    if b := result.get("B"):
        lines += ["### B. Response function", "",
                  "Probe counts " + ", ".join(f"{key} {value}" for key, value in sorted(b["probe_counts"].items()))
                  + f'. P3 used {b["fallback_triggers"]} fallback triggers.',
                  f'The fixed batch has {b["reader_outputs"]} reader outputs and {b["removal_boards"]} '
                  f'card deletions. {b["shared_children"]} distinct shared children survived '
                  f'in {b["shared_child_events"]} deletion events.', "",
                  "| Estimator | Wave-1 VALUE | Woken VALUE | Exact | Sentence | Echo |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, shares in b["shares"].items():
            lines.append("| " + " | ".join([name, *(fmt(shares[key]["share"]) for key in "abcde")]) + " |")
        if seal := b.get("seal"):
            lines += ["", "Fitted slopes " + ", ".join(f"{name} {fmt(value)}" for name, value in seal["slopes"].items())
                      + ".", f'Sealed predictions SHA-256 `{b["seal_source"]["sha256"]}`. '
                      "P4 is descriptive because the registration supplies no corresponding behaviour share."]
        if b["cells"]:
            lines += ["", "| Estimator | Steps | Contrast | Mean Δ log P | SE | Sealed Δ |",
                      "| --- | ---: | --- | ---: | ---: | ---: |"]
            for key, cell in b["cells"].items():
                predicted = b.get("seal", {}).get("predictions", {}).get(key, {})
                for name, row in cell["contrasts"].items():
                    lines.append(f'| {cell["estimator"]} | {cell["steps"]} | {name} | {fmt(row["mean"])} | '
                                 f'{fmt(row["se"])} | {fmt(predicted.get(name))} |')
        lines += ["", "| Prediction | Outcome | Statistic |", "| --- | --- | --- |"]
        for identifier in ("B1", "B2", "B3", "B4", "B5"):
            detail = b["prediction_details"].get(identifier, {})
            statistic = {"B2": lambda: f'Holdout R² {fmt(detail["r2"])}',
                         "B5": lambda: f'S8/S1 {fmt(detail["S8_to_S1_ratio"])}'}.get(identifier)
            lines.append(f'| {identifier} | {decision(b["predictions"].get(identifier))} | '
                         f'{statistic() if detail and statistic else "—"} |')
    if c := result.get("C"):
        relay_labels = {
            "first_hop_holder_none_wave1": "First-hop holder wrote NONE in wave 1",
            "first_hop_fact_after_wave1": "First-hop fact on the board after wave 1",
            "last_hop_holder_woken": "Last-hop holder woken among tasks missing the last hop after wave 1",
            "last_hop_holder_right": "Woken last-hop holder posted the correct value",
            "relay_fill": "Relay fill (ρ)",
        }
        lines += ["", "### C. Closed reads", "",
                  f'EM {c["em_count"]:g}/{c["tasks"]} ({interval(c["accuracy"]["em"])}). '
                  f'F1 {interval(c["accuracy"]["f1"])}. '
                  f'Mean task time {fmt(c["timing"]["task"]["mean"])} s. '
                  f'J_sync {c["j_sync"]}/{c["tasks"]}. Prediction C **{decision(c["passed"]).lower()}**. '
                  'The registered D0′ (a′) reference had EM 17/50 and J_sync 9/50.', "",
                  "| Relay measure | Count (share) |", "| --- | ---: |"]
        for key, label in relay_labels.items():
            lines.append(f'| {label} | {proportion(c["relay"][key])} |')
        lines += ["", "Woken outputs " + ", ".join(f"{key} {value}" for key, value in c["woken_outputs"].items()) + "."]
        quality = c["quality"]
        lines += [f'Reader cap cuts {proportion(quality["reader_cuts"])}. '
                  f'Answerer cap cuts {proportion(quality["answerer_cuts"])}. '
                  f'Unparsable answers {proportion(quality["unparsable_answers"])}.']
    for name in ("A", "B", "C"):
        lock = result[f"{name}_lock"]
        if lock["used"]:
            lines += ["", f'{name} used {lock["used"]:,} of {lock["cap"]:,} GPU-lock seconds.']
    return lines
