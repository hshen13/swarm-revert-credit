"""Report saved OAI-Math inference and completed validation blocks."""

from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from .baseline_report import interval
from .information import Bootstrap
from .matharena_score import checker_commit
from .ours_a29_items import REPORT
from .ours_a31 import (
    ARMS, CHEAP, LONG, REPAIRED_ITEMS, REPAIRED_LABELS, SHORT, SHORT_THINKING_CAP, SW, T2_SETTINGS, VOTE,
)
from .ours_a31_run import (
    BEFORE_CALIBRATION, BEFORE_RESULTS, CALIBRATION, RESULTS, before_seconds, changed_items, repaired_items,
    used_seconds,
)
from .ours_a32 import AMENDMENT as REPAIR_AMENDMENT, RESULTS as REPAIR_RESULTS
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json

HEADING = "## Amendment 29 and 31 inference"
AMENDMENT = ROOT / "amend/AMENDMENT_31_sixteen_agents_half_hour.md"
LONG_REFERENCE = "I0-think-long"


def scores(rows, plan):
    values = np.asarray([rows[key]["correct"] for key in plan.problems], dtype=float)
    return {**interval(values, plan), "items": len(values), "correct": int(values.sum())}


def comparison(group):
    plans = {}

    def plan(keys):
        key = frozenset(keys)
        if key not in plans:
            plans[key] = Bootstrap.create(key)
        return plans[key]

    output = {}
    for arm, rows in group.items():
        verified = [key for key, row in rows.items() if row["verified"]]
        stacks = [row["inference_stack"] for row in rows.values()]
        if any(stack != stacks[0] for stack in stacks[1:]):
            raise ValueError(f"Inference stack changed within {arm}")
        output[arm] = {"all": scores(rows, plan(rows)),
                       "verified": scores(rows, plan(verified)) if verified else None,
                       "other": scores(rows, plan(rows.keys() - set(verified))) if len(verified) < len(rows) else None,
                       "parsed": mean(row["parsed"] for row in rows.values()),
                       "minutes": mean(row["wall_seconds"] for row in rows.values()) / 60,
                       "checker_failures": sum(row["checker_failure"] is not None for row in rows.values()),
                       "cut": sum(row["capped_calls"] for row in rows.values()) /
                       sum(row["calls"] for row in rows.values()),
                       "first_on_board": {str(key): count for key, count in Counter(
                           row["first_on_board"] for row in rows.values()).items()} if arm == SW else None,
                       **{key: mean(row[key] for row in rows.values())
                          for key in ("completion_tokens", "depth", "thinking_tokens")}}
    diffs = {}
    for reference in (LONG, VOTE):
        paired = group.get(SW, {}).keys() & group.get(reference, {}).keys()
        if paired:
            bootstrap = plan(paired)
            diffs[reference] = {**interval(np.array([float(group[SW][key]["correct"]) -
                                                   group[reference][key]["correct"]
                                                   for key in bootstrap.problems]), bootstrap),
                                "items": len(paired)}
    return {"arms": output, "swarm_differences": diffs}


def interval_text(value):
    if not value:
        return "—"
    lo, hi = value["ci95"]
    return f'{value["mean"]:.1%} [{lo:.1%}, {hi:.1%}] ({value["items"]})'


def render_table(title, group):
    lines = [f"### {title}", "",
             "| Arm | Accuracy, 95% CI (n) | Verified accuracy, 95% CI (n) | Parsable items | "
             "Capped calls | Minutes/item | Completion tokens/item | Depth/item | Thinking tokens/item | Checker failures |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in group["arms"].items():
        label = f"{arm}¹" if arm == LONG_REFERENCE else arm
        lines.append(f'| {label} | {interval_text(row["all"])} | {interval_text(row["verified"])} | '
                     f'{row["parsed"]:.1%} | {row["cut"]:.1%} | {row["minutes"]:.2f} | '
                     f'{row["completion_tokens"]:,.0f} | {row["depth"]:,.0f} | {row["thinking_tokens"]:,.0f} | '
                     f'{row["checker_failures"]} |')
    lines.append("")
    for arm, row in group["swarm_differences"].items():
        lo, hi = row["ci95"]
        lines.append(f'Swarm minus {arm} on {row["items"]} paired items was {100 * row["mean"]:+.2f} percentage points '
                     f'with a 95% interval of [{100 * lo:+.2f}, {100 * hi:+.2f}].')
    board = group["arms"].get(SW, {}).get("first_on_board")
    if board:
        counts = ", ".join(f'round {wave}, {board.get(str(wave), 0)}' for wave in range(1, 5))
        lines.extend(["", f"The first parsable correct answer on the visible board appeared in {counts}. "
                      f'No such answer appeared on {board.get("None", 0)} boards.'])
    return lines + [""]


def collect(folder, split, arms, inputs, allowed=None):
    selected = {}
    for arm in arms:
        rows = {}
        for path in sorted((folder / arm).glob("*/metrics.json")):
            if allowed is not None and path.parent.name not in allowed:
                continue
            row = read(path)
            if row["split"] == split:
                rows[row["problem"]] = row
                inputs.append(source(path))
        if rows:
            selected[arm] = rows
    return selected


def add_group(records, lines, name, title, selected):
    if selected:
        result = comparison(selected)
        records["groups"][name] = result
        lines.extend(render_table(title, result))


def render_repair(records, lines, labels):
    path = REPAIR_RESULTS / "items.json"
    repair = read(path)
    records["repair"] = repair
    records["inputs"].extend([source(path), source(REPAIR_AMENDMENT), source(REPAIRED_LABELS)])
    lines.extend(["## Amendment 32 item repair", "",
                  "| Side | Kept | Dropped | Prior-known items |", "| --- | ---: | ---: | ---: |"])
    counts = {}
    for split, entry in repair["counts"].items():
        records["inputs"].append(source(REPAIRED_ITEMS / f"{split}.jsonl"))
        keys = {item.task.id for item in repaired_items(split)}
        counts[split] = {"kept": sum(entry["kept"].values()), "dropped": sum(entry["dropped"].values()),
                         "prior_known": sum(labels[key]["prior_known"] for key in keys)}
        count = counts[split]
        lines.append(f'| {split} | {count["kept"]} | {count["dropped"]} | '
                     f'{count["prior_known"]}/{count["kept"]} |')
    lines.extend(["", "| Side | Family | Kept | Dropped |", "| --- | --- | ---: | ---: |"])
    for split, entry in repair["counts"].items():
        for family in sorted(entry["kept"].keys() | entry["dropped"].keys()):
            lines.append(f'| {split} | {family} | {entry["kept"].get(family, 0)} | {entry["dropped"].get(family, 0)} |')
    lines.extend(["", "| Item | Repair |", "| --- | --- |"])
    for key, change in repair["changes"].items():
        lines.append(f'| `{key}` | {change["description"]} |')
    collision = repair["collision"]
    verdict = {name: "accepted" if row["equal"] else "rejected" for name, row in collision.items()}
    lines.extend(["", f'For `oai_math:154:01`, the checker {verdict["before"]} the original unseparated product '
                  f'against the original gold and {verdict["after_literal"]} it against the renamed gold. '
                  f'It {verdict["after_renamed"]} the unseparated product with the new variable.', ""])
    known_share = sum(label["prior_known"] for label in labels.values()) / len(labels)
    lines.append(f'Prior-known items account for {known_share:.1%} of the kept set.')
    repair["totals"] = counts
    repair["prior_known_share"] = known_share
    repair["predictions"] = {"R1": 12 <= counts["train"]["kept"] <= 16 and 80 <= counts["validation"]["kept"] <= 95,
                             "R2": any(key != "oai_math:154:01" for key in repair["changes"]),
                             "R3": 0.25 <= known_share <= 0.55, "R4": None}
    lines.append("")


def report():
    records = {"checker_commit": checker_commit(), "groups": {},
               "scripts": [source(Path(__file__)), source(Path(__file__).with_name("ours_a31.py")),
                           source(Path(__file__).with_name("ours_a31_run.py")),
                           source(Path(__file__).with_name("ours_a31_logits.py"))],
               "inputs": [source(AMENDMENT), source(T2_SETTINGS), source(ROOT / "results/a29/cpu_summary.json")]}
    lines = [HEADING, "",
             "Calls use the pinned Qwen3.5-9B snapshot and one inference configuration. Accuracy intervals use "
             "10,000 item bootstrap resamples, paired for the differences. Latency runs from first request to final "
             "response and excludes model load and answer checking. Depth is the sum of the longest generated "
             "completion in each sequential stage. The board appearance counts use answers extracted from visible "
             "posts and compared with the pinned checker.", "",
             "The cheap I0, I0-think and I5 rows use the saved T2 pilot settings. The long-thinking rows "
             "use the T2 readout cap for visible final answers. Thinking budget boundaries and visible post caps "
             "apply to each individual call.", "",
             "The initial reference run contains I0, I0-think and I5.", "",
             "The pre-repair chain entered H1 before the A80 ruling. Its rows are excluded from the repaired "
             "evaluation. Its GPU time counts toward the original H1 cap.", ""]
    labels = read(REPAIRED_LABELS) if REPAIRED_LABELS.is_file() else None
    if labels:
        visible_cap = read(T2_SETTINGS)["T2"]["final_cap"]
        records["a29_long_reference"] = {"arm": LONG_REFERENCE, "source_arm": SHORT, "split": "A32",
                                         "thinking_cap": SHORT_THINKING_CAP, "visible_answer_cap": visible_cap}
        lines.extend([f"¹ Under A81, A29's {LONG_REFERENCE} row uses A31's {SHORT} on the A32 split. Its caps are "
                      f"{SHORT_THINKING_CAP:,} private-thinking tokens and {visible_cap:,} visible-answer tokens. "
                      "The row appears as results become available from H1 and the completed H2 blocks.", ""])
        render_repair(records, lines, labels)
    calibration_path = CALIBRATION if CALIBRATION.is_file() else BEFORE_CALIBRATION if labels is None else None
    if calibration_path and calibration_path.is_file():
        cal = read(calibration_path)
        records["calibration"] = {key: cal[key] for key in ("c", "L", "v16", "v1", "problem", "seconds")}
        records["inputs"].append(source(calibration_path))
        if "reused_from" in cal:
            records["calibration"]["reused_from"] = cal["reused_from"]
            records["inputs"].append(cal["reused_from"])
        lines.extend([f'Calibration used `{cal["problem"]}`. Median rate across 16 streams was {cal["v16"]:.3f} '
                      f'tokens/s and single-stream rate was {cal["v1"]:.3f} tokens/s. Frozen thinking caps are '
                      f'{cal["c"]:,} per swarm post and {cal["L"]:,} for LT-30min.', ""])
    projection = RESULTS / "H1/projection.json"
    if projection.is_file():
        records["projection"] = read(projection)
        records["inputs"].append(source(projection))
        hours = records["projection"]["projection_seconds"] / 3600
        lines.extend([f"H1 projected {hours:.2f} GPU-hours from the first five training items. Its cap is 60 GPU-hours.", ""])
    completed_blocks = sorted((RESULTS / "H2").glob("block_*.json"))
    visible = {key for path in completed_blocks for key in read(path)["items"]}
    records["inputs"].extend(map(source, completed_blocks))
    records["completed_validation_blocks"] = len(completed_blocks)
    if completed_blocks:
        lines.extend([f"{len(completed_blocks)} validation blocks are complete.", ""])
    records["inputs"].append(source(BEFORE_RESULTS / "cheap/summary.json"))
    for split in ("train", "validation"):
        before = collect(BEFORE_RESULTS / "cheap", split, CHEAP, records["inputs"])
        add_group(records, lines, f"before_repair/{split}", f"Cheap references before repair ({split})", before)
        if labels:
            changed = {item.task.id for item in changed_items(split)}
            kept = {item.task.id for item in repaired_items(split)}
            rerun = collect(RESULTS / "cheap", split, CHEAP, records["inputs"], changed)
            repaired = {arm: {**{key: row for key, row in before.get(arm, {}).items() if key in kept - changed},
                              **rerun.get(arm, {})} for arm in CHEAP}
            long_part = "H1" if split == "train" else "H2"
            long_rows = collect(RESULTS / long_part, split, ARMS, records["inputs"],
                                visible if long_part == "H2" else None)
            repaired[LONG_REFERENCE] = long_rows.get(SHORT, {})
            for part, merged in (("cheap", repaired), (long_part, long_rows)):
                for cohort, subset in (("all kept", kept), ("prior-known no", {key for key in kept if not labels[key]["prior_known"]}),
                                       ("prior-known yes", {key for key in kept if labels[key]["prior_known"]})):
                    selected = {arm: {key: row for key, row in rows.items() if key in subset}
                                for arm, rows in merged.items()}
                    group = f"{part}/{split}" + (f"/{cohort}" if cohort != "all kept" else "")
                    title = "A29 references and I5" if part == "cheap" else part
                    add_group(records, lines, group, f"{title}, {split}, {cohort}",
                              {arm: rows for arm, rows in selected.items() if rows})
    stages = {part: (RESULTS / part / "summary.json").is_file() for part in ("cheap", "H1", "H2")}
    records["complete"] = stages
    records["gpu_seconds"] = {part: used_seconds(part) for part in stages}
    abandoned_seconds = before_seconds("H1")
    records["pre_freeze_H1_gpu_seconds"] = abandoned_seconds or None
    if abandoned_seconds:
        lines.extend([f'The pre-freeze H1 link used {abandoned_seconds / 3600:.2f} GPU-hours.', ""])
    if labels:
        report_repair_predictions(records, lines, stages)
    if stages["H1"]:
        train = records["groups"]["H1/train"]
        results = train["arms"]
        gate_count = max(results[arm]["all"]["correct"] for arm in (SW, LONG, VOTE))
        predictions = records.setdefault("predictions", {})
        predictions.update({
            "D1": 12288 <= cal["c"] <= 32768 and 25 <= results[SW]["minutes"] <= 40,
            "D2": all(results[arm]["all"]["mean"] <= limit
                      for arm, limit in ((SW, 0.12), (VOTE, 0.10), (LONG, 0.08), (SHORT, 0.06))),
            "O4": gate_count <= 9,
        })
        records["training_gate"] = {"correct": gate_count, "passed": gate_count >= 10}
        lines.extend([f'The best registered H1 arm solved {gate_count} training items. '
                      f'The training gate {"passed" if gate_count >= 10 else "failed"}.', ""])
        if stages["H2"] and "H2/validation" in records["groups"]:
            validation = records["groups"]["H2/validation"]["swarm_differences"]
            if LONG in validation:
                predictions["D3"] = -0.02 <= validation[LONG]["mean"] <= 0.06
            if VOTE in validation:
                predictions["D4"] = -0.04 <= validation[VOTE]["mean"] <= 0.05
    if labels:
        lines.extend(["| Inference prediction | Status |", "| --- | --- |"])
        for key, passed in sorted(records["predictions"].items()):
            status = "Passed" if passed is True else "Failed" if passed is False else "Unavailable" if key == "O3" else "Pending"
            lines.append(f"| {key} | {status} |")
        lines.append("")
    summary = BEFORE_RESULTS / "summary.json"
    write_json(summary, records)
    machine = ROOT / "results/report_data.json"
    existing = read(machine)
    existing.setdefault("oai_math", {})["inference"] = {**records, "summary": source(summary)}
    write_json(machine, existing)
    preparation = REPORT.read_text().partition(HEADING)[0].rstrip()
    REPORT.write_text(preparation + "\n\n" + "\n".join(lines).rstrip() + "\n")


def report_repair_predictions(records, lines, stages):
    repair = records["repair"]
    records["predictions"] = {name: None for name in ("O2", "O3", "O4", "O5", "D1", "D2", "D3", "D4")}
    if stages["cheap"]:
        validation = [records["groups"].get(f"cheap/validation/prior-known {cohort}", {}).get("arms", {}).get("I0")
                      for cohort in ("yes", "no")]
        if all(validation):
            yes, no = (row["all"]["mean"] for row in validation)
            repair["R4_difference"] = yes - no
            repair["predictions"]["R4"] = yes - no >= 0.15
            lines.extend([f"Validation I0 accuracy was {yes:.1%} on prior-known items and {no:.1%} on the rest. "
                          f"The difference was {100 * (yes - no):+.1f} percentage points.", ""])
        cheap = records["groups"]["cheap/validation"]["arms"]
        if any(row["all"]["mean"] > 0.06 for row in cheap.values()):
            records["predictions"]["O2"] = False
        verified_gaps = {f"{group}:{arm}": row["verified"]["mean"] - row["other"]["mean"]
                         for group in ("cheap/train", "cheap/validation")
                         for arm, row in records["groups"][group]["arms"].items() if row["verified"] and row["other"]}
        records["verification_gaps"] = verified_gaps
        if any(gap > 0.03 for gap in verified_gaps.values()):
            records["predictions"]["O5"] = False
    lines.extend(["| Repair prediction | Status |", "| --- | --- |"])
    for key, passed in repair["predictions"].items():
        status = "Pending" if passed is None else "Passed" if passed else "Failed"
        lines.append(f"| {key} | {status} |")
    lines.append("")


if __name__ == "__main__":
    guarded(report)
