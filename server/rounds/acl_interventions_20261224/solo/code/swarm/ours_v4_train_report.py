"""Report Amendment 11b development evaluations from saved rollouts."""
import json

from .information import Bootstrap
from .ours_v3 import OUT as I7, problems, read, source
from .ours_v3_credit import predict
from .ours_v4_credit import reader_writes, runtime_features
from .ours_v4_report import (aggregate_audit, audit_task, fmt, fraction, injection_effect, interval, label_precision,
                             proportion, scores, timing)
from .ours_v4_stage_a import ANNOTATION, BASES, VALUE_OUT, annotations
from .ours_v4_train import ARMS, MAX_UPDATES, OUT, PLAN
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds


def predictions(base, initial, arms, *, endpoint=MAX_UPDATES):
    before = initial["audit"]
    final = {arm: data["evaluations"].get(endpoint, {}).get("ungated") for arm, data in arms.items()}
    final = {arm: row for arm, row in final.items() if row and "audit" in row}
    initial_share = initial["hop_fact_share"]["share"]
    changes = {arm: row["hop_fact_share"]["share"] - initial_share for arm, row in final.items()
               if initial_share is not None and row["hop_fact_share"]["share"] is not None}
    result = {"C1": abs(changes["GT"]) < .05 if "GT" in changes else None}
    if "MX" in ARMS[base]:
        result["C2"] = abs(changes["MX"] - changes["GT"]) <= .05 if {"MX", "GT"} <= changes.keys() else None
    result["C3"] = None
    if all(arm in final for arm in ARMS[base] if arm != "1A"):
        changes = {arm: row["audit"]["last_on_board"]["share"] - before["last_on_board"]["share"]
                   for arm, row in final.items()}
        result["C3"] = all(changes["O"] > value for arm, value in changes.items() if arm != "O")
    result["C4"] = (final["O"]["timing"]["reader_waves"]["mean"] < final["GT"]["timing"]["reader_waves"]["mean"]
                    if {"O", "GT"} <= final.keys() else None)
    return result


def gather(*, out=OUT, arm_order=ARMS, amendment_12=False):
    items = {item.id: item for item in problems()}
    gold = dict(annotations(set(items)))
    bootstrap = Bootstrap.create(items)
    inputs = {}

    def load(path):
        if not path.is_file():
            return None
        entry = source(path)
        inputs[entry["path"]] = entry["sha256"]
        return read(path)

    def records(folder):
        return [load(path) for path in sorted(folder.glob("musique*.json"))]

    def evaluation(rows, default, i7=None, precision=None):
        result = {"tasks": len(rows), "accuracy": scores(rows, bootstrap),
                  "vs_default": scores(rows, bootstrap, default)}
        if i7 is not None:
            audits = [audit_task(row, items[row["problem"]], gold[row["problem"]], value_only=True) for row in rows]
            result.update(audit=aggregate_audit(rows, audits), timing=timing(rows),
                          vs_i7=scores(rows, bootstrap, i7), label_precision=precision or label_precision(rows, items, gold),
                          hop_fact_share=fraction(sum(audit["board_hop_facts"] for audit in audits),
                                                  sum(audit["posted"] for audit in audits)))
        return result

    smoke = load(VALUE_OUT / "summary.json")
    if smoke is None:
        return None
    for path in (ANNOTATION, PLAN):
        if path.is_file():
            entry = source(path)
            inputs[entry["path"]] = entry["sha256"]
    bases = {}
    for base in BASES:
        stage_a = smoke["bases"].get(base, {})
        gate = stage_a.get("stage_c_parse_gate")
        if not gate:
            continue
        default = {row["problem"]: row for row in records(I7 / base / "default")}
        i7 = {row["problem"]: row for row in records(I7 / base / "b16")}
        initial = records(VALUE_OUT / base / "A1/k16")
        initial_by_problem = {row["problem"]: row for row in initial}
        initial_result = evaluation(initial, default, i7)
        initial_result["gpu_seconds"] = sum(row["engine_seconds"] for row in initial)
        critic_files = (out / base / "O").glob("critic_*.json")
        critics = {int(path.stem.split("_")[-1]): load(path) for path in sorted(critic_files)}
        if amendment_12 and 0 not in critics:
            if initial_critic := load(OUT / base / "O" / "critic_0.json"):
                critics[0] = initial_critic
        initial_gated = None
        threshold = stage_a["A4"]["c_star"]
        if threshold is not None and (critic := critics.get(0)):
            candidates = [runtime_features(wave["wave"], write) for row in initial for wave, write in reader_writes(row)
                          if write["used"] and write["check"] == "posted"]
            if critic["model"] is not None and (not candidates or (predict(critic["model"], candidates) > threshold).all()):
                initial_gated = {**initial_result, "gate_threshold": threshold, "gpu_seconds": None}
        probe = {0: injection_effect(records(VALUE_OUT / base / "A3/k16"), initial, gold, bootstrap)}
        schedule = load(out / base / "schedule.json")
        arm_data = {}
        for arm in arm_order[base]:
            folder = out / base / arm
            updates, evaluations = {}, {}
            gate_comparisons = {}
            for path in sorted(folder.glob("update_*/summary.json")):
                update = load(path)
                updates[update["update"]] = update
                if amendment_12:
                    entry = update["rollout"]
                    inputs[entry["path"]] = entry["sha256"]
            saved_evaluations = {}
            for path in sorted(folder.glob("evaluation_*/*/summary.json")):
                summary = load(path)
                step = int(path.parent.parent.name.split("_")[-1])
                if path.parent.name == "injection_probe":
                    probe[step] = summary
                    for entry in summary["inputs"]:
                        inputs[entry["path"]] = entry["sha256"]
                    continue
                rows = records(path.parent)
                mode = path.parent.name
                if arm == "O":
                    saved_evaluations[step, mode] = rows
                untrained = default if arm == "1A" else initial_by_problem
                evaluations.setdefault(step, {})[mode] = {
                    **summary, **evaluation(rows, default, i7 if arm != "1A" else None, summary.get("label_precision")),
                    "vs_update_0": scores(rows, bootstrap, untrained)}
            for step, modes in evaluations.items():
                if {"gated", "ungated"} <= modes.keys():
                    gated = saved_evaluations[step, "gated"]
                    ungated = {row["problem"]: row for row in saved_evaluations[step, "ungated"]}
                    gate_comparisons[step] = {
                        "rejected": modes["gated"]["audit"]["checks"].get("gate_rejected", 0),
                        "answer_disagreements": fraction(sum(row["answer"] != ungated[row["problem"]]["answer"]
                                                             for row in gated), len(gated)),
                        "delta": scores(gated, bootstrap, ungated),
                    }
            if updates or evaluations:
                arm_data[arm] = {"updates": updates, "evaluations": evaluations, "gate_comparisons": gate_comparisons}
                if amendment_12:
                    for label in ("policy_change", "timing"):
                        rows_by_step = {int(path.parent.name.split("_")[-1]): load(path)
                                        for path in sorted(folder.glob(f"evaluation_*/{label}.json"))}
                        arm_data[arm][label] = rows_by_step
                        if label == "policy_change":
                            for row in rows_by_step.values():
                                for entry in [row["initial"], *row["inputs"]]:
                                    inputs[entry["path"]] = entry["sha256"]
        lock_seconds = 0
        for path, start, stop in gpu_holds(ROOT / "logs", f"{out.name}_{base}_*.log"):
            entry = source(path)
            inputs[entry["path"]] = entry["sha256"]
            lock_seconds += int((stop - start).total_seconds()) + 1
        endpoint = schedule["updates"] if amendment_12 and schedule else MAX_UPDATES
        bases[base] = {"gate": gate, "initial": initial_result, "initial_gated": initial_gated,
                       "schedule": schedule, "arms": arm_data, "injection_probe": probe, "critics": critics,
                       "one_agent_initial": evaluation(list(default.values()), default) if default else None,
                       "lock_seconds": lock_seconds,
                       "predictions": predictions(base, initial_result, arm_data, endpoint=endpoint)}
        if amendment_12:
            bases[base]["padding"] = load(out / base / "padding.json")
            if padding := bases[base]["padding"]:
                entry = padding["rollout"]
                inputs[entry["path"]] = entry["sha256"]
            if schedule:
                for entry in [*schedule["profiles"], *schedule["history"], *schedule["one_agent_sources"]]:
                    inputs[entry["path"]] = entry["sha256"]
    script_names = ("ours_v4_train_report", "ours_v4_report", "ours_v4_credit", "ours_v4_train", "ours_v4_stage_a")
    if amendment_12:
        script_names += ("ours_a12", "ours_a12_report", "engine", "policy", "training", "ours_v3_credit_train")
        entry = source(ROOT / "amend/AMENDMENT_12_training_steps.md")
        inputs[entry["path"]] = entry["sha256"]
    return {"bases": bases, "inputs": inputs,
            "scripts": [source(ROOT / f"code/swarm/{name}.py") for name in script_names]}


def render(data, *, amendment_12=False):
    title = "# I8″ Stage C training under Amendment 12" if amendment_12 else "# I8″ Stage C training"
    lines = [title, "",
             "A posted VALUE matching a final-answer alias directly verifies the card. "
             "A card located in a paragraph containing a verified VALUE from another reader is verified right, "
             "regardless of its own VALUE. An eligible reader whose posted card comes from outside all of its "
             "anchor paragraphs is verified wrong. Roles come from the reader’s evidence.", "",
             "The precision audit uses gold hop annotations after generation. A card carries its hop fact when its "
             "located paragraph is the annotated supporting paragraph and its VALUE contains a gold alias. "
             "Each annotated hop is counted separately for a share that owns multiple hops. "
             "The unannotated row records label counts for shares with no annotated hop. "
             "Precision is undefined when the label has no examples.", "",
             "Update 0 reuses the untrained A1″ K=16 records and the saved default one-agent reference. "
             "The installed vLLM applies the reader adapter to the whole request. "
             "At c* = 0 the gate accepts each machine-checked card with positive critic probability. "
             "The gated update-0 row reuses A1″ where the critic accepted every eligible saved card."]
    for base, result in data["bases"].items():
        gate = result["gate"]
        lines.extend(["", f"## {base}", "", f'Parse gate {proportion(gate)}. '
                      f'{"Passed" if gate["passed"] else "Failed"}.'])
        if schedule := result["schedule"]:
            lines.extend(["", f'Equal schedule of {schedule["updates"]} updates per arm. '
                          f'Completed GPU lock time {result["lock_seconds"]} s.'])
        pending = "gate skipped" if not gate["passed"] else "pending"
        if not amendment_12 and schedule and schedule["updates"] < MAX_UPDATES:
            pending = "unmeasured at the registered endpoint"
        lines.extend(["", "Prediction readout at the registered endpoint. " +
                      ", ".join(f"{name} {pending if value is None else ('passed' if value else 'failed')}"
                                for name, value in result["predictions"].items()) + ". "
                      "C3 compares arms that produce a board."])
        if not amendment_12 and schedule and schedule["updates"] < MAX_UPDATES:
            lines.append(f"The budgeted schedule ends before the registered {MAX_UPDATES}-update endpoint.")
        evaluations = [("shared", 0, "ungated", result["initial"])]
        if gated := result["initial_gated"]:
            evaluations.append(("O", 0, "gated", gated))
        if reference := result["one_agent_initial"]:
            evaluations.append(("1A", 0, "default", reference))
        for arm, arm_data in result["arms"].items():
            evaluations.extend((arm, step, mode, row) for step, modes in arm_data["evaluations"].items()
                               for mode, row in modes.items())
        lines.extend(["", "| Arm | Update | Readout | Tasks | EM | F1 | ΔEM vs update 0 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 | GPU seconds |",
                      "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for arm, step, mode, row in evaluations:
            metrics = [interval(row.get(key, {}).get(metric)) for key, fields in
                       (("accuracy", ("em", "f1")), ("vs_update_0", ("em",)), ("vs_default", ("em", "f1")),
                        ("vs_i7", ("em", "f1"))) for metric in fields]
            lines.append(f'| {arm} | {step} | {mode} | {row["tasks"]} | ' + " | ".join(metrics) +
                         f' | {fmt(row.get("gpu_seconds"))} |')
        for step, comparison in result["arms"].get("O", {}).get("gate_comparisons", {}).items():
            lines.append(f'\nAt update {step}, the gate rejected {comparison["rejected"]} checked cards. '
                         f'The two runs produced different answers on {proportion(comparison["answer_disagreements"])} '
                         f'of paired items. Paired gated minus ungated EM was {interval(comparison["delta"]["em"])}.')
        lines.extend(["", "| Arm | Update | Readout | Hop facts among posted cards | Last hop wave 1 | Last hop by end | EM with last hop | EM without last hop | Mean reader waves | Mean task seconds | Median task seconds |",
                      "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for arm, step, mode, row in evaluations:
            if audit := row.get("audit"):
                counts = (row["hop_fact_share"], audit["last_in_wave1"], audit["last_on_board"],
                          audit["last_on_board_em"]["true"], audit["last_on_board_em"]["false"])
                time = row["timing"]
                metrics = [*map(proportion, counts), fmt(time["reader_waves"]["mean"]), fmt(time["task"]["mean"]),
                           fmt(time["task"]["median"])]
                lines.append(f"| {arm} | {step} | {mode} | " + " | ".join(metrics) + " |")
        lines.extend(["", "| Arm | Update | Readout | Hop | Verified right carrying fact | Verified wrong without fact |",
                      "| --- | ---: | --- | --- | ---: | ---: |"])
        for arm, step, mode, row in evaluations:
            if precision := row.get("label_precision"):
                for hop, labels in precision["by_position"].items():
                    lines.append(f'| {arm} | {step} | {mode} | {hop} | {proportion(labels["right"])} | '
                                 f'{proportion(labels["wrong"])} |')
                labels = precision["unannotated"]
                lines.append(f'| {arm} | {step} | {mode} | unannotated | {labels["right"]} | {labels["wrong"]} |')
        lines.extend(["", "Arm O’s A3″ probe pairs the same development items with and without the penultimate-hop "
                      "construction card at wave 1. Update 0 uses the saved A1″ and A3″ rollouts. "
                      "Later rows use the evaluated reader adapter with ungated posting. The annotation supplies "
                      "the card for this measurement only.", "",
                      "| Update | Wave-1 last hop unassisted | Wave-1 last hop injected | Paired change (95% CI) | Skipped | Probe GPU seconds |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: |"])
        for step, probe in sorted(result["injection_probe"].items()):
            lines.append(f'| {step} | {proportion(probe["unassisted"])} | {proportion(probe["injected"])} | '
                         f'{interval(probe["delta"])} | {probe["skipped"]} | {fmt(probe.get("gpu_seconds"))} |')
        if result["critics"]:
            lines.extend(["", "Critic calibration holds out whole tasks within the critic training pool. "
                          f'Calibration bins are recorded in `results/{"train_a12" if amendment_12 else "train_v4pp"}/summary.json`.', "",
                          "| Critic update | Source tasks | Labeled outputs | Folds | Held-out Brier score |",
                          "| ---: | ---: | ---: | ---: | ---: |"])
            for step, critic in sorted(result["critics"].items()):
                calibration = critic["calibration"] or {}
                lines.append(f'| {step} | {critic["tasks"]} | {critic["samples"]} | '
                             f'{calibration.get("folds", "—")} | {fmt(calibration.get("brier"))} |')
        if result["arms"] and not amendment_12:
            lines.extend(["", "| Arm | Updates saved | Sampling seconds | Replay and update seconds | Model loading seconds | Max absolute PPO token log-probability difference |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"])
            for arm, arm_data in result["arms"].items():
                updates = arm_data["updates"].values()
                seconds = [fmt(sum(row[key] for row in updates))
                           for key in ("generation_seconds", "gpu_seconds", "load_seconds")]
                ppo_deltas = [row["sample_replay_delta_max"] for row in updates
                              if row["sample_replay_delta_max"] is not None]
                lines.append(f"| {arm} | {len(updates)} | " + " | ".join(seconds) +
                             f" | {fmt(max(ppo_deltas, default=None))} |")
    directory = "train_a12" if amendment_12 else "train_v4pp"
    lines.extend(["", f"Per-evaluation hop, guided-write and timing tables are in `results/{directory}/summary.json`."])
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    if data and data["bases"]:
        path = ROOT / "results/report_data.json"
        prior = read(path) if path.is_file() else {}
        if json.loads(json.dumps(data, allow_nan=False)) != prior.get(OUT.name):
            write_json(OUT / "summary.json", data)
            write_json(path, {**prior, OUT.name: data})
            (ROOT / "TRAIN_V4PP_REPORT.md").write_text(render(data))


if __name__ == "__main__":
    guarded(main)
