"""Amendment 22 outcome predictions and relay measurements."""

from collections import Counter

from .ours_a13 import QWEN, row_file
from .ours_a15 import OUT as A15, relay_breakdown
from .ours_a22 import AMENDMENT, ARMS, CAP, OUT, STEPS
from .ours_v4_report import fmt, fraction, proportion, scores
from .ours_v4_stage_a import ANNOTATION, annotations, hop_fact
from .runtime import ROOT
from .scoring import qa_normalize
from .smoke_budget import gpu_holds

CLASSES = ("exact", "sentence", "echo", "other", "NONE")
BASE = "D0′ (a′) u0"
RELAY_SPEC = ROOT / "amend/claude_relay_kind4.py"
POINT_PREDICTIONS = {"T1 Exact share": (0.51, 0.14), "T3 Relay fill": (0.26, None),
                     "T5 EM count": (25, 23)}
PREDICTIONS = {
    "T1 Exact share": ((0.30, 0.60), (0.05, 0.25)),
    "T2 Sentence share": ((None, 0.25), (0.25, None)),
    "T3 Relay fill": ((0.15, 0.35), (None, 0.12)),
    "T5 EM count": ((21, 30), (18, 27)),
    "T6 Change in cards/task": ((1, None), (None, 0)),
    "T7 Mean task seconds": ((1.2, 1.9), (0.9, 1.3)),
}


def woken_holder_classes(rows, items, gold):
    counts = Counter(dict.fromkeys(CLASSES, 0))
    for row, item in zip(rows, items, strict=True):
        hops = gold[item.id]
        hands = item.policy_input().policy_evidence_indices(row["share_count"])
        owners = {paragraph: slot for slot, hand in enumerate(hands) for paragraph in hand}
        seen = set()
        for wave in row["waves"][1:]:
            board = wave["board_before"]
            for index, hop in enumerate(hops[1:], 1):
                if (index in seen or not any(hop_fact(card, hops[index - 1]) for card in board)
                        or any(hop_fact(card, hop) for card in board)):
                    continue
                seen.add(index)
                slot = owners[hop["paragraph"]]
                output = next((write for write in wave["readers"] if write["share"] == slot), None)
                if output is None:
                    counts["not_woken"] += 1
                    continue
                text = output["call"]["text"].strip()
                value = text.partition(":")[2].strip()
                normalized = qa_normalize(value)
                aliases = {qa_normalize(alias) for alias in (hop["answer"], *hop["aliases"])} - {""}
                echo = {qa_normalize(card["value"]) for card in board}
                echo.update(qa_normalize(trigger) for trigger in output["triggers"])
                if text.upper().startswith("NONE") or value.upper().startswith("NONE") or not value:
                    kind = "NONE"
                elif normalized in aliases:
                    kind = "exact"
                elif normalized in echo:
                    kind = "echo"
                elif any(alias in normalized for alias in aliases):
                    kind = "sentence"
                else:
                    kind = "other"
                counts[kind] += 1
    return dict(counts)


def assess(value, limits, point=None):
    lower, upper = limits
    return {"observed": value, "limits": limits, "point": point, "passed": None if value is None else
            (lower is None or value >= lower) and (upper is None or value <= upper)}


def outcomes(evaluations):
    base = evaluations[BASE]["summary"]
    results = {}
    fills = []
    for index, arm in enumerate(ARMS):
        evaluation = evaluations.get(f"{arm} u8")
        observed = dict.fromkeys(PREDICTIONS)
        if evaluation:
            summary, classes = evaluation["summary"], evaluation["classes"]
            total = sum(classes[cls] for cls in CLASSES)
            observed.update(zip(PREDICTIONS, [
                classes["exact"] / total if total else None,
                classes["sentence"] / total if total else None,
                summary["stage_d_metrics"]["relay_fill"]["share"],
                evaluation["em_count"],
                (summary["stage_d_metrics"]["posted_cards_per_task"]
                 - base["stage_d_metrics"]["posted_cards_per_task"]),
                summary["timing"]["task"]["mean"],
            ], strict=True))
        fills.append(observed["T3 Relay fill"])
        results[arm] = {name: assess(observed[name], limits[index], POINT_PREDICTIONS.get(name, (None, None))[index])
                        for name, limits in PREDICTIONS.items()}
    delta = fills[0] - fills[1] if all(fill is not None for fill in fills) else None
    return results, assess(delta, (0.10, None))


def gather(load, record, items, bootstrap, response_quality):
    for path in (AMENDMENT, ANNOTATION, RELAY_SPEC, ROOT / "data/musique/dev.jsonl"):
        record(path)
    gold = dict(annotations({item.id for item in items}))
    evaluations, rows_by_label, updates, probes, lock_seconds = {}, {}, {}, {}, {}
    hold_order = []
    rejected_crosschecks = []

    def readout(label, folder):
        summary = load(folder / "summary.json")
        rows = [load(row_file(folder, item)) for item in items]
        rows_by_label[label] = rows
        evaluations[label] = {"summary": summary, "relay": relay_breakdown(rows, items, gold),
                              "classes": woken_holder_classes(rows, items, gold),
                              "quality": response_quality(rows),
                              "em_count": sum(row["em"] for row in rows)}

    readout(BASE, A15 / QWEN / "D0/a")
    for arm in ARMS:
        dest = OUT / arm
        holds = list(gpu_holds(ROOT / "logs", f"train_a22_{QWEN}_{arm}_link*.log"))
        for path, start, _ in holds:
            record(path)
            hold_order.append((start, arm))
        lock_seconds[arm] = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds)
        updates[arm] = {}
        for step in range(1, 9):
            folder = dest / f"update_{step}"
            for check_path in sorted(folder.glob("alias_crosscheck*.json")):
                check = load(check_path)
                if not check["passed"]:
                    record(folder / "rollout.json")
                    rejected_crosschecks.append({"arm": arm, "update": step, "boards": check["boards"],
                                                 "difference": check["max_abs_board_logp"], "limit": check["limit"]})
            path = folder / "summary.json"
            if not path.is_file():
                continue
            update = load(path)
            record(ROOT / update["rollout"]["path"])
            if removal := update["credit"].get("removals"):
                record(ROOT / removal["path"])
            updates[arm][step] = {"optimizer_steps": len(update["optimizer_steps"]),
                                  "training_gpu_seconds": update["training_gpu_seconds"]}
        for step in (4, 8):
            parent = dest / f"evaluation_{step}"
            label = f"{arm} u{step}"
            if (parent / "ungated/summary.json").is_file():
                readout(label, parent / "ungated")
            if (path := parent / "injection_probe/summary.json").is_file():
                probes[label] = load(path)
                for entry in probes[label]["inputs"]:
                    record(ROOT / entry["path"])
    comparisons = {}
    for left, right in [(label, BASE) for label in evaluations if label != BASE] + [
            (f"S u{step}", f"BL-MAGRPO-8 u{step}") for step in (4, 8)]:
        if left in rows_by_label and right in rows_by_label:
            if right != BASE:
                assert evaluations[left]["summary"]["inference_stack"] == evaluations[right]["summary"]["inference_stack"]
            peers = dict(zip((item.id for item in items), rows_by_label[right], strict=True))
            comparisons[f"{left} vs {right}"] = scores(rows_by_label[left], bootstrap, peers)
    predictions, relay_gap = outcomes(evaluations)
    return {"evaluations": evaluations, "updates": updates, "probes": probes, "predictions": predictions,
            "relay_gap": relay_gap, "comparisons": comparisons, "lock_seconds": lock_seconds,
            "cap_seconds": CAP, "registered_steps_per_update": STEPS,
            "rejected_crosschecks": rejected_crosschecks,
            "hold_order": [arm for _, arm in sorted(hold_order)]}


def render(result, d1_header, d1_row, count, interval):
    text = ["", "## Amendment 22", "",
            "Both arms use eight optimizer steps per update. Each pass uses four minibatches split by task.", ""]
    for arm in ARMS:
        steps = sum(row["optimizer_steps"] for row in result["updates"][arm].values())
        text.append(f'{arm} logged {steps} optimizer steps and used {result["lock_seconds"][arm]:,} of '
                    f'{result["cap_seconds"]:,} GPU-lock seconds across closed holds.')
    for check in result.get("rejected_crosschecks", []):
        text.extend(["", f'{check["arm"]} update {check["update"]} hit a CUDA illegal memory access during eager '
                     f'vLLM alias scoring. Across {check["boards"]} boards the maximum log-probability difference '
                     f'from the training-side fallback was {check["difference"]:.6f} nats. The A60 limit is '
                     f'{check["limit"]:g} nats, so this attempt supplied no training scores.'])
    if result.get("hold_order") == ["S", "BL-MAGRPO-8", "S"]:
        text.append("BL-MAGRPO-8 ran after S’s first hold failed. S then resumed at update 6 from its saved "
                    "update-5 checkpoint and update-6 rollouts, using eager vLLM alias scoring.")
    evaluations = result["evaluations"]
    text.extend(["", *d1_header])
    text.extend(d1_row(label, entry["summary"]) for label, entry in evaluations.items())
    text.extend(["", "| Readout | P(L1) | First-hop holder NONE | First hop after wave 1 | Last-hop holder woken | "
                 "Last-hop holder right | Relay fill |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, entry in evaluations.items():
        values = [entry["summary"]["audit"]["last_in_wave1"], *entry["relay"].values()]
        text.append(f"| {label} | " + " | ".join(count(metric) for metric in values) + " |")
    text.extend(["", "Update 0 uses the saved D0′ (a′) development readout. Each hop contributes only its first "
                 "relay situation. Classification uses the holder’s output "
                 "when the preceding hop is present and the current hop is missing. Sentence denotes a longer, "
                 "non-echo value containing a normalized hop alias.", "",
                 "| Readout | Woken | Not woken | Exact | Sentence | Echo | Other | NONE |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, entry in evaluations.items():
        counts = entry["classes"]
        total = sum(counts[key] for key in CLASSES)
        cells = [str(total), str(counts.get("not_woken", 0))]
        cells.extend(proportion(fraction(counts[key], total)) for key in CLASSES)
        text.append(f"| {label} | " + " | ".join(cells) + " |")
    text.extend(["", "| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                 "| --- | ---: | ---: | ---: |"])
    for label, entry in evaluations.items():
        text.append(f"| {label} | " + " | ".join(proportion(value) for value in entry["quality"].values()) + " |")
    if probes := result["probes"]:
        text.extend(["", "| Injection probe | Unassisted last hop | Injected last hop | Paired difference | Skipped |",
                     "| --- | ---: | ---: | ---: | ---: |"])
        for label, row in probes.items():
            text.append(f'| {label} | {count(row["unassisted"])} | {count(row["injected"])} | '
                        f'{interval(row["delta"])} | {row["skipped"]} |')
    if comparisons := result["comparisons"]:
        text.extend(["", "| Comparison | Paired ΔEM [95% CI] | Paired ΔF1 [95% CI] |",
                     "| --- | ---: | ---: |"])
        text.extend(f'| {label} | {interval(pair["em"])} | {interval(pair["f1"])} |'
                    for label, pair in comparisons.items())

    def reading(result):
        lower, upper = result["limits"]
        limits = f"{lower:g}–{upper:g}" if lower is not None and upper is not None else (
            f"≤ {upper:g}" if lower is None else f"≥ {lower:g}")
        if result["point"] is not None:
            limits += f' (point {result["point"]:g})'
        observed = result["observed"]
        if observed is None:
            return f"{limits} · unmeasured"
        status = "passed" if result["passed"] else "failed"
        return f"{limits} · {fmt(observed)} · {status}"

    text.extend(["", "| Update-8 prediction | S target · observed · result | BL-MAGRPO-8 target · observed · result |",
                 "| --- | --- | --- |"])
    for name in PREDICTIONS:
        if name.startswith("T5"):
            text.append(f'| T4 Relay fill difference S − BL-MAGRPO-8 | {reading(result["relay_gap"])} | — |')
        text.append(f"| {name} | " + " | ".join(reading(result["predictions"][arm][name]) for arm in ARMS) + " |")
    return text
