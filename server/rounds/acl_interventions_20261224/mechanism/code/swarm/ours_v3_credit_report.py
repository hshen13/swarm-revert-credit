"""Render the Amendment 10 credit measurements and preserve their provenance."""
from fcntl import LOCK_EX, flock
from pathlib import Path

import numpy as np

from .ours_v3 import PLAN, read, source
from .ours_v3_credit import BASES, OUT
from .ours_v3_credit_train import evaluation_summary
from .ours_v3_difference import stage_result
from .runtime import ROOT, SEED, guarded, write_json
from .smoke_budget import gpu_holds

HELD_AFTER_A2 = "not tested, held by the author after stage A2"


def number(value):
    return "—" if value is None else f"{value:.3f}"


def interval(values):
    return "—" if values is None else " to ".join(number(v) for v in values)


def render_difference(results):
    lines = ["", "## Stage A2 — frozen answerer difference credit", "",
             "The same final-answer prompt scores the gold answer on the full, empty, and card-removed boards. "
             "The registered reader prompt scores the visible text of later cards under each earlier-card removal. "
             "Scores use BF16 forwards and FP32 untempered token log-probabilities, with no terminating token. "
             "Partial cells are descriptive. The gate requires all registered tasks.", "",
             "| Base | Tasks | D r [95% interval] | C r [95% interval] | C1 r | C4 gate | "
             "Posted cards | AUC D / C / Y / U | Non-gold D < 0 | Gap mean / MAE | Score GPU s |",
             "|---|---:|---|---|---:|---|---:|---|---|---|---:|"]
    for base, row in results.items():
        def correlation(name):
            values = row.get("correlation", {}).get(name, {})
            return f"{number(values['r'])} [{interval(values['interval'])}]" if values else "—"

        auc = " / ".join(number(row.get("auc", {}).get(key)) for key in ("direct", "propagated", "outcome", "chain_use"))
        negative = (f"{row['negative_non_gold']}/{row['non_gold']} "
                    f"({number(row['negative_non_gold'] / row['non_gold'])})") if row.get("non_gold") else "—"
        lines.append(f"| {base} | {row['tasks']}/{row['expected']} | {correlation('direct')} | {correlation('propagated')} | "
                     f"{number(row['c1'])} | {row['gate']} | {row.get('posted', '—')} | {auc} | {negative} | "
                     f"{number(row.get('gap_mean'))} / {number(row.get('gap_mae'))} | {number(row.get('scoring_gpu_seconds'))} |")
    return lines


def render(data):
    lines = ["# Amendment 10 — reader credit on MuSiQue", "", "## Stage A — saved I7 rollouts", "",
             "Pearson correlation with the indicator that a reader output posted a gold hop fact, centred within each task. "
             "Intervals are 95% percentile intervals from 1,000 task bootstrap draws. C3's logistic model fits rollout "
             "EM using counts of posted cards, reused cards and reader waves, with the target task left out. "
             "Post length is the untrained reference.", "",
             "Each width has one saved rollout per task. C0 is identically zero under its group baseline, "
             "so its correlation is undefined. C2 equals C1 on these data. The outcome-only signal Y in "
             "the replication table is the pooled raw signal used in the registration. Qwen at B=4 had "
             "no correct outcomes, so its C3 credit and raw Y correlations are also undefined.", "",
             "| Base | B | Tasks | Reader outputs | Rule | r | 95% interval | r² |",
             "|---|---:|---:|---:|---|---:|---|---:|"]
    for base, widths in data["stage_a"]["results"].items():
        for width, cell in widths.items():
            for rule, stat in cell["credit"].items():
                lines.append(f"| {base} | {width} | {cell['tasks']} | {cell['eligible_outputs']} | {rule} | "
                             f"{number(stat['r'])} | {interval(stat['interval'])} | {number(stat['r_squared'])} |")
    lines += ["", "## Replication of the registered signals", "",
              "The fused upper reference is fitted on the hop annotation with the task left out. "
              "The training credit rules use only the model outputs, machine checks and scored team outcomes.", "",
              "| Base | B | Source | Y r² | M r² | U r² | Fused r² |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for base, widths in data["stage_a"]["results"].items():
        for width, cell in widths.items():
            for key, label in (("raw_r_squared", "recomputed"), ("registered_r_squared", "registered")):
                if key in cell:
                    lines.append(f"| {base} | {width} | {label} | " + " | ".join(number(cell[key][s]) for s in
                                                                                 ("Y", "M", "U", "fused")) + " |")
    lines += render_difference(data["stage_a2"])
    if data["relay_diagnosis"]:
        lines += ["", "## A35 — last-hop dependence at B=16", "",
                  "The saved rollouts reproduce the author's counts. On both bases every correct answer had "
                  "the last-hop fact on the board. Most last-hop facts were posted in the first wave, "
                  "before readers could use cards from an earlier wave.", "",
                  "| Base | EM with last hop | EM with all hops | EM with last hop and earlier hop missing | "
                  "EM without last hop | Last hop first posted in wave 1 | Last-hop owner outputs with bridge visible | "
                  "Mean D in nats, last / earlier / other |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for base, row in data["relay_diagnosis"].items():
            counts = " | ".join(f"{n}/{total}" for n, total in row["em"].values())
            wave = f"{row['first_wave']}/{row['em']['with_last_hop'][1]}"
            means = " / ".join(f"{m:+.1f}" for m in row["mean_direct_credit_nats"].values())
            lines.append(f"| {base} | {counts} | {wave} | {row['owner_outputs_bridge_visible']} | {means} |")
    lines += ["", "## Stage B — learning curves", ""]
    if data["stage_b_held"]:
        lines += ["A35 held the remaining Stage B cells after Stage A2. Qwen C0 was already running at the ruling. "
                  "Its one-update observation is descriptive. The Qwen C1 result is retained. "
                  "C4's Stage A2 gate failed on both bases.", ""]
    if data["evaluation"]:
        lines += ["Update 0 reuses the matching Amendment 09 I7 and default one-agent runs. "
                  "After a budget reduction, the last completed scheduled update is evaluated even when it precedes update 4. "
                  "Paired changes use the matching update-0 row and the same problem resamples as the EM intervals.", "",
                  "| Base | Arm | Update | EM [95% interval] | Paired EM change [95% interval] | Median s/task | "
                  "Written / board by hop (first, middle, last, all) | Nonowner NONE | Posted gold | Posted share | "
                  "Checks by kind | Cut / unparsable | Cumulative GPU s |",
                  "|---|---|---:|---|---|---:|---|---:|---:|---:|---|---|---:|"]
        for row in data["evaluation"]:
            cov = " / ".join(f"{number(v['written']['share'])}, {number(v['on_board']['share'])}"
                             for v in row.get("coverage", {}).values()) or "—"
            checks = ", ".join(f"{k} {v}" for k, v in sorted(row.get("checks", {}).items())) or "—"
            change = row.get("paired_em_change")
            change_text = f"{number(change['em'])} [{interval(change['interval'])}]" if change else "—"
            arm = {"one_agent": "reference: one agent, trained",
                   "reference_one_agent": "reference: one agent"}.get(row["arm"], row["arm"])
            lines.append(f"| {row['base']} | {arm} | {row['update']} | {number(row['em'])} "
                         f"[{interval(row['em_interval'])}] | {change_text} | {number(row['median_seconds'])} | {cov} | "
                         f"{number(row.get('nonowner_none', {}).get('share'))} | "
                         f"{number(row.get('posted_gold', {}).get('share'))} | "
                         f"{number(row.get('posted_share', {}).get('share'))} | {checks} | "
                         f"{number(row['cut_share'])} / {number(1 - row['parsable_share'])} | {number(row.get('gpu_seconds'))} |")
    else:
        lines.append("Training and evaluation measurements are pending.")
    if data["training"]:
        lines += ["", "| Base | Arm | Update | Reader credit r [95% interval] | Mean / max log-probability delta | Update GPU s | C4 scoring GPU s |",
                  "|---|---|---:|---|---|---:|---:|"]
        for row in data["training"]:
            audit = row["oracle_correlation"]
            lines.append(f"| {row['base']} | {row['arm']} | {row['update']} | {number(audit['r'])} "
                         f"[{interval(audit['interval'])}] | {number(row['mean_logprob_delta'])} / "
                         f"{number(row['max_logprob_delta'])} | {number(row['gpu_seconds'])} | "
                         f"{number((row.get('difference_scoring') or {}).get('gpu_seconds'))} |")
    for base, schedule in data["schedules"].items():
        lines += ["", f"{base} uses {schedule['updates']} updates per arm. "
                   f"The first {schedule['forecast_arm']} update held the GPU for {schedule['first_update_seconds']:.1f} seconds. "
                   f"The reserved evaluation time per checkpoint is {schedule['evaluation_reserve_seconds']:.1f} seconds."]
        if not schedule["projected_one_fits"]:
            lines.append("The forecast exceeded the cell budget even for one update. The recorded hold enforces the cap.")
        if schedule.get("difference_reserve_seconds"):
            lines.append(f"The forecast includes {schedule['difference_reserve_seconds']:.1f} seconds per update for C4 scoring and load.")
    if data["diagnostic"]:
        lines += ["", "## Qwen3.8-27B diagnostic", "",
                  "The one-agent rows use the frozen Qwen3.5-9B no-thinking and default caps from Amendment 09.", "",
                  "| Row | Items saved | EM [95% interval] | Median s/task | Nonowner NONE | Posted gold | Checks by kind |",
                  "|---|---:|---|---:|---:|---:|---|"]
        for row in data["diagnostic"]:
            checks = ", ".join(f"{k} {v}" for k, v in sorted(row.get("checks", {}).items())) or "—"
            lines.append(f"| {row['arm']} | {len(row['item_em'])}/{row['expected_items']} | "
                         f"{number(row['em'])} [{interval(row['em_interval'])}] | "
                         f"{number(row['median_seconds'])} | {number(row.get('nonowner_none', {}).get('share'))} | "
                         f"{number(row.get('posted_gold', {}).get('share'))} | {checks} |")
        if any(len(row["item_em"]) < row["expected_items"] for row in data["diagnostic"]):
            lines += ["", "The diagnostic reached its time limit. The default reference summarizes only its saved items."]
        large = next((row for row in data["diagnostic"] if row["arm"] == "I7"), None)
        small = next((row for row in data["evaluation"] if row["base"] == "qwen35_9b" and row["arm"] == "shared_I7"), None)
        if large and small and large["item_em"].keys() == small["item_em"].keys():
            rates = [row["checks"].get("format", 0) / sum(row["checks"].values()) for row in (large, small)]
            none = [row["nonowner_none"]["share"] for row in (large, small)]
            lines += ["", f"On the same items, format failures were {rates[0]:.1%} for Qwen3.8-27B and "
                       f"{rates[1]:.1%} for Qwen3.5-9B. Readers without a gold paragraph wrote NONE on "
                       f"{none[0]:.1%} and {none[1]:.1%} of outputs, respectively."]
    lines += ["", "## Registered predictions", "", "Q4's series-model EM predictions are 0.30 for Qwen and 0.29 for Gemma."]
    for base, predictions in data["predictions"].items():
        lines += ["", f"**{base}**"]
        for key, row in predictions.items():
            values = ", ".join(f"{name} {number(value)}" for name, value in row.items() if name != "status")
            lines.append(f"- {key}. {row['status']}" + (f" ({values})." if values else "."))
    if data["holds"]:
        lines += ["", "## GPU holds", "", "| Job | Lock seconds | Exit |", "|---|---:|---:|"]
        for row in data["holds"]:
            lines.append(f"| {row['job']} | {row['seconds']:.0f} | {row['exit'] if row['exit'] is not None else 'pending'} |")
        lines += ["", "| Allocation | Lock seconds | Cap seconds |", "|---|---:|---:|"]
        for label, budget in data["budgets"].items():
            lines.append(f"| {label} | {budget['used_seconds']:.0f} | {budget['cap_seconds']} |")
    if data["dispatch"]:
        lines += ["", "## Dispatch outcome", "", data["dispatch"]["detail"]]
    if data["stage_b_held"] and any(row["job"] == "credit_v3_qwen35_9b_C3" and row["exit"] == 143 for row in data["holds"]):
        lines += ["", "A stale Qwen C3 ticket took the lock after the diagnostic. The job was stopped before it saved a rollout batch."]
    return "\n".join(lines) + "\n"


def predictions(evaluation, schedules, stage_b_held=False):
    out = {}
    for base in {row["base"] for row in evaluation}:
        arms = {}
        last = schedules.get(base, {}).get("updates")
        for row in (r for r in evaluation if r["base"] == base and r["update"] in (0, last)):
            arms[row["arm"]] = row
        ref = arms.get("shared_I7")
        if ref is None:
            continue
        results = {key: {"status": "pending"} for key in ("Q1", "Q2", "Q3", "Q4")}
        before = ref["coverage"]["all"]["on_board"]["share"]
        target = ref["coverage"]["all"]["written"]["share"]
        if c0 := arms.get("C0"):
            delta = c0["coverage"]["all"]["on_board"]["share"] - before
            results["Q1"] = {"status": "passed" if abs(delta) < 0.05 else "failed", "board change": delta}
        if c1 := arms.get("C1"):
            volume = c1["posted_share"]["share"] - ref["posted_share"]["share"]
            purity = c1["posted_gold"]["share"]
            purity = purity - ref["posted_gold"]["share"] if purity is not None else None
            status = "no posted cards" if purity is None else "passed" if volume > 0 and purity < 0 else "failed"
            results["Q2"] = {"status": status,
                             "posted share change": volume, "gold share change": purity}
        if all(arm in arms for arm in ("C0", "C1", "C2", "C3")):
            board = {arm: arms[arm]["coverage"]["all"]["on_board"]["share"] - before for arm in ("C0", "C1", "C2", "C3")}
            rs = {arm: arms[arm].get("training_correlation", {}).get("r") for arm in board}
            if all(r is not None for r in rs.values()):
                passed = board["C3"] > max(board[a] for a in ("C0", "C1", "C2")) and rs["C3"] > max(rs[a] for a in ("C0", "C1", "C2"))
                results["Q3"] = {"status": "passed" if passed else "failed",
                                 **{f"{k} board change": v for k, v in board.items()},
                                 **{f"{k} r": v for k, v in rs.items()}}
        if c3 := arms.get("C3"):
            observed = c3["coverage"]["all"]["on_board"]["share"]
            written = c3["coverage"]["all"]["written"]["share"]
            expected = 0.30 if base == "qwen35_9b" else 0.29
            lo, hi = c3["em_interval"]
            status = "condition not reached" if observed < target else "model EM lies within the interval" if lo <= expected <= hi else "failed"
            implication = c3["em"] > expected and written <= target
            results["Q4"] = {"status": "failed" if implication else status, "board": observed, "written": written,
                             "baseline written": target, "observed EM": c3["em"], "model EM": expected}
        if stage_b_held:
            for result in results.values():
                if result["status"] == "pending":
                    result["status"] = HELD_AFTER_A2
            if "C0" in arms and last == 1:
                results["Q1"]["status"] = "not tested under A35 (one update)"
        out[base] = results
    return dict(sorted(out.items()))


def difference_predictions(stages, evaluation, schedules):
    results = {}
    for base, stage in stages.items():
        gate = stage["gate"]
        auc = stage.get("auc", {})
        r1 = "pending" if gate in ("pending", "incomplete") or None in (auc.get("propagated"), auc.get("outcome"), auc.get("chain_use")) else (
            "passed" if auc["propagated"] > max(auc["outcome"], auc["chain_use"]) else "failed")
        r2 = gate if gate in ("passed", "failed") else "pending"
        r3 = "not tested, C4 gate failed" if gate == "failed" else "pending"
        changes = {}
        last = schedules.get(base, {}).get("updates")
        arms = {row["arm"]: row for row in evaluation if row["base"] == base and row["update"] in (0, last)}
        if gate == "passed" and all(arm in arms for arm in ("shared_I7", "C1", "C4")):
            shares = {arm: arms[arm]["posted_gold"]["share"] for arm in ("shared_I7", "C1", "C4")}
            if None not in shares.values():
                changes = {f"{arm} gold share change": shares[arm] - shares["shared_I7"] for arm in ("C1", "C4")}
                r3 = "passed" if changes["C4 gold share change"] > 0 > changes["C1 gold share change"] else "failed"
        results[base] = {"R1": {"status": r1}, "R2": {"status": r2}, "R3": {"status": r3, **changes}}
    return results


def paired_changes(evaluation):
    initial = {(r["base"], r["arm"]): r for r in evaluation if r["update"] == 0}
    for row in evaluation:
        if not row["update"]:
            continue
        reference = initial[row["base"], "reference_one_agent" if row["arm"] == "one_agent" else "shared_I7"]
        assert list(reference["item_em"]) == list(row["item_em"])
        changes = np.array(list(row["item_em"].values())) - np.array(list(reference["item_em"].values()))
        rng = np.random.default_rng(SEED)
        boot = rng.integers(len(changes), size=(10000, len(changes)))
        row["paired_em_change"] = {"em": float(changes.mean()),
                                   "interval": np.quantile(changes[boot].mean(axis=1), [0.025, 0.975]).tolist()}


def diagnostic_results(timed_out):
    rows, inputs = [], []
    items = read(PLAN)["items"]
    for arm in ("I7", "no_thinking", "default"):
        folder = OUT / "diagnostic" / arm
        summary = folder / "summary.json"
        if summary.is_file():
            row = read(summary)
            inputs.append(summary)
        elif timed_out:
            paths = [folder / f"{item.replace(':', '_')}.json" for item in items]
            paths = [path for path in paths if path.is_file()]
            if not paths:
                continue
            saved = [read(path) for path in paths]
            seconds = sum(row.get("engine_seconds", row["seconds"]) for row in saved)
            row = evaluation_summary("qwen38", arm, 0, saved, seconds, paths)
            inputs.extend(paths)
        else:
            continue
        rows.append({**row, "expected_items": len(items)})
    return rows, inputs


def build_report(hold_file):
    stage = OUT / "stage_a.json"
    if not stage.is_file():
        return
    metrics = sorted(OUT.glob("*/*/evaluation_*/summary.json"))
    updates = sorted(OUT.glob("*/*/update_*/summary.json"))
    schedules = sorted(OUT.glob("*/schedule.json"))
    diagnosis = OUT / "a35_relay_diagnosis.json"
    complete = OUT / "gpu_complete.json"
    dispatch = read(complete) if complete.is_file() else None
    diagnostics, diagnostic_inputs = diagnostic_results(dispatch is not None and dispatch["diagnostic_exit"] == "124")
    holds = []
    for path, start, stop in gpu_holds(ROOT / "logs", "credit_v3_*.log"):
        end = ROOT / f"queue/{path.stem}.exit"
        holds.append({"job": path.stem, "seconds": (stop - start).total_seconds(),
                      "exit": int(end.read_text()) if end.is_file() else None})
    report_path = ROOT / "results/report_data.json"
    previous = read(report_path) if report_path.is_file() else {}
    evaluation = [read(p) for p in metrics]
    paired_changes(evaluation)
    training = [read(p) for p in updates]
    stage_a = read(stage)
    stage_a2 = {base: stage_result(base, stage_a["results"][base]["16"]["credit"]["C1"]["r"]) for base in BASES}
    inputs = [stage, ROOT / "amend/AMENDMENT_10a_difference_credit.md", PLAN,
              *metrics, *updates, *schedules, *diagnostic_inputs,
              *(ROOT / "logs" / f"{r['job']}.log" for r in holds)]
    if complete.is_file():
        inputs.append(complete)
    if diagnosis.is_file():
        inputs.append(diagnosis)
    if hold_file.is_file():
        inputs.append(hold_file)
    relay = read(diagnosis) if diagnosis.is_file() else {}
    schedule_data = {p.parent.name: read(p) for p in schedules}
    registered = predictions(evaluation, schedule_data, hold_file.is_file())
    for base, rows in difference_predictions(stage_a2, evaluation, schedule_data).items():
        registered.setdefault(base, {}).update(rows)
    budgets = {label: {"used_seconds": 0.0, "cap_seconds": limit} for label, limit in
               (("A2", 1800), ("Stage B", 28800), ("C4", 3600), ("Diagnostic", 2700))}
    for hold in holds:
        suffix = hold["job"].rsplit("_", 1)[-1]
        label = {"A2": "A2", "C4": "C4", "diagnostic": "Diagnostic"}.get(suffix, "Stage B")
        budgets[label]["used_seconds"] += hold["seconds"]
    data = {"stage_a": stage_a, "stage_a2": stage_a2, "evaluation": evaluation, "training": training,
            "stage_b_held": hold_file.is_file(),
            "relay_diagnosis": relay.get("results", {}),
            "schedules": schedule_data, "diagnostic": diagnostics,
            "predictions": registered, "holds": holds, "budgets": budgets,
            "dispatch": dispatch,
            "inputs": [source(p) for p in inputs], "scripts": [
                source(p) for p in (Path(__file__).resolve(), ROOT / "code/swarm/ours_v3_credit_train.py",
                                    ROOT / "code/swarm/ours_v3_difference.py",
                                    ROOT / "code/swarm/ours_v3.py", ROOT / "code/swarm/policy.py",
                                    ROOT / "code/swarm/training.py", ROOT / "queue/credit_v3.sh")
            ] + relay.get("scripts", [])}
    if data != previous.get("credit_v3"):
        write_json(report_path, {**previous, "credit_v3": data})
        (ROOT / "CREDIT_REPORT.md").write_text(render(data))


def main():
    hold_file = ROOT / "plan/credit_v3_A35_hold"
    if not hold_file.is_file():
        build_report(hold_file)
        return
    with hold_file.open() as hold:
        flock(hold, LOCK_EX)
        build_report(hold_file)


if __name__ == "__main__":
    guarded(main)
