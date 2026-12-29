"""Amendment 24 evaluation and registered prediction readouts."""

from collections import defaultdict
from math import fsum
from statistics import mean

from .ours_a13 import row_file
from .ours_a15 import OUT as A15_OUT
from .ours_a19_train import CAP, EVALUATIONS, UPDATES, stage_d
from .ours_a22 import OUT as A22_OUT
from .ours_a22_report import CLASSES, RELAY_SPEC, assess, woken_holder_classes
from .ours_a23 import DEV_DATA, TRAIN_DATA, TRAIN_GOLD
from .ours_a24 import AMENDMENT, ARMS, OUT, QWEN, STEPS, charged_seconds, holds
from .ours_v4 import VALUE_CARD
from .ours_v4_report import fmt, fraction, interval, proportion, scores
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import ROOT
from .scoring import qa_normalize

SINGLE = "BL-1GRPO"
SWARMS = tuple(arm for arm in ARMS if arm != SINGLE)
COUNTERFACTUAL = ("BL-CCPO", "BL-C3-8")
BROADCAST = ("BL-MaxRL", "BL-DrMAS-r2", "BL-MAPPO", "BL-ATGRPO-8")
CREDIT_CLASSES = ("holder exact", "holder other", "non-holder")
TARGETS = {
    "U1": "Relay fill ≤ 0.15", "U2": "Woken-holder exact share ≤ 0.25",
    "U3": "Correct answers without last hop ≥ 2", "U4": "EM count ≤ 24",
    "F1": "P(L1) count ≥ 13 and EM count 17–25",
    "F2": "EM count 13–21 and P(L1) count ≤ 16",
    "F3": "Counterfactual mean P(L1) exceeds broadcast mean by ≥ 4 items",
    "F4": "EM count 14–23", "F5": "Positive holder-exact updates ≥ 7 for CCPO and C3-8, ≤ 6 for MaxRL, DrMAS-r2 and ATGRPO-8",
}


def class_credits(outputs, held_aliases):
    amounts = {kind: [] for kind in CREDIT_CLASSES}
    for entry in outputs:
        if entry.get("wave") != 1:
            continue
        aliases = held_aliases[entry["problem"]][entry["share"]]
        value = VALUE_CARD.fullmatch(entry["text"].strip())
        exact = value is not None and qa_normalize(value["value"]) in aliases
        label = "holder exact" if exact else ("holder other" if aliases else "non-holder")
        amounts[label].append(entry["advantage"])
    result = {}
    for label, values in amounts.items():
        total = fsum(values)
        sign = "+" if total > 0 else "−" if total < 0 else "0"
        result[label] = {"count": len(values), "sum": total, "sign": sign if values else None}
    return result


def check(value, lower=None, upper=None):
    return assess(value, (lower, upper))


def status(values):
    if any(value is False for value in values):
        return False
    return True if all(value is True for value in values) else None


def predictions(arms):
    last = {arm: arms[arm]["evaluations"].get(max(arms[arm]["evaluations"], default=0), {}) for arm in SWARMS}
    result = {key: {} for key in TARGETS}
    for arm, readout in last.items():
        get = readout.get
        result["U1"][arm] = {"relay fill": check(get("fill"), upper=0.15)}
        result["U2"][arm] = {"exact share": check(get("exact_share"), upper=0.25)}
        result["U3"][arm] = {"right without last hop": check(get("right_without_last"), lower=2)}
        result["U4"][arm] = {"EM count": check(get("em_count"), upper=24)}
        if arm in COUNTERFACTUAL:
            result["F1"][arm] = {"P(L1) count": check(get("first_last"), lower=13),
                                  "EM count": check(get("em_count"), 17, 25)}
        if arm in BROADCAST:
            result["F2"][arm] = {"EM count": check(get("em_count"), 13, 21),
                                  "P(L1) count": check(get("first_last"), upper=16)}
        if arm in ("BL-SHARP", "BL-COSAC", "BL-LEAD-8"):
            result["F4"][arm] = {"EM count": check(get("em_count"), 14, 23)}
        if arm in (*COUNTERFACTUAL, "BL-MaxRL", "BL-DrMAS-r2", "BL-ATGRPO-8"):
            signs = arms[arm]["credits"]
            positive = sum(row["holder exact"]["sign"] == "+" for row in signs.values())
            observed = positive if len(signs) == UPDATES else None
            result["F5"][arm] = {"positive updates": check(observed, lower=7) if arm in COUNTERFACTUAL
                                  else check(observed, upper=6)}
    cf = [last[arm].get("first_last") for arm in (*COUNTERFACTUAL, "BL-SHARP")]
    bc = [last[arm].get("first_last") for arm in BROADCAST]
    difference = mean(cf) - mean(bc) if None not in (*cf, *bc) else None
    result["F3"]["Family means"] = {"difference in items": check(difference, lower=4)}
    return {key: {"arms": per_arm, "passed": status([check["passed"] for tests in per_arm.values()
                                                    for check in tests.values()])}
            for key, per_arm in result.items()}


def gather(load, record, items, bootstrap):
    for path in (AMENDMENT, ANNOTATION, RELAY_SPEC, DEV_DATA, TRAIN_GOLD, TRAIN_DATA):
        record(path)
    gold = dict(annotations({item.id for item in items}))
    train_ids = set(task for step in range(1, UPDATES + 1) for task in stage_d.task_ids(step, "F"))
    train_gold = dict(annotations(train_ids, path=TRAIN_GOLD))
    held_aliases = {}
    for item in stage_d.train_items(sorted(train_ids)):
        hands = item.policy_input().policy_evidence_indices(stage_d.WIDTH)
        held_aliases[item.id] = [{qa_normalize(alias) for hop in train_gold[item.id] if hop["paragraph"] in hand
                                  for alias in (hop["answer"], *hop["aliases"])} - {""} for hand in hands]

    def evaluate(folder, arm=None):
        summary = load(folder / "summary.json")
        if summary is None:
            return None
        rows = [load(row_file(folder, item)) for item in items]
        result = {"summary": summary, "em_count": sum(row["em"] for row in rows)}
        if arm == SINGLE:
            return result
        counts = woken_holder_classes(rows, items, gold)
        audit = summary["audit"]
        result.update(classes=counts, fill=summary["stage_d_metrics"]["relay_fill"]["share"],
                      exact_share=fraction(counts["exact"], sum(counts[key] for key in CLASSES))["share"],
                      first_last=audit["last_in_wave1"]["count"], right_without_last=audit["last_on_board_em"]["false"]["count"])
        return result

    base_folder = A15_OUT / QWEN / "D0/a"
    base = evaluate(base_folder)
    reference = {item.id: load(row_file(base_folder, item)) for item in items}
    refs = {"D0′ (a′) u0": base, "S u8": evaluate(A22_OUT / "S/evaluation_8/ungated")}
    arms = {}
    for arm in ARMS:
        dest = OUT / arm
        for path, _, _ in holds(arm):
            record(path)
        updates, credits, evaluations = {}, {}, {}
        for step in range(1, UPDATES + 1):
            update = load(dest / f"update_{step}/summary.json")
            if update is None:
                continue
            saved = update["optimizer_step"]["advantages"]
            outputs = load(ROOT / saved["path"])["outputs"]
            updates[step] = {"optimizer_steps": len(update["optimizer_step"]["optimizer_steps"]),
                             "training_gpu_seconds": update["training_gpu_seconds"]}
            if arm in SWARMS:
                credits[step] = class_credits(outputs, held_aliases)
        for step in EVALUATIONS:
            folder = dest / f"evaluation_{step}/ungated"
            if readout := evaluate(folder, arm):
                rows = [load(row_file(folder, item)) for item in items]
                evaluations[step] = {**readout, "paired_vs_base": scores(rows, bootstrap, reference)}
        done = ROOT / "queue" / f"train_a24_{arm}.done"
        if done.is_file():
            record(done)
        arms[arm] = {"updates": updates, "credits": credits, "evaluations": evaluations, "closed": done.is_file(),
                     "gpu_lock_seconds": charged_seconds(arm)}
    return {"arms": arms, "references": refs, "predictions": predictions(arms), "cap_seconds": CAP,
            "registered_steps_per_update": STEPS}


def reading(passed):
    return "unmeasured" if passed is None else ("passed" if passed else "failed")


def render(data, d1_header, d1_row, count):
    lines = ["", "## Amendment 24 — Published baselines at equal optimizer steps", "",
             f"Each update schedules {data['registered_steps_per_update']} optimizer steps. "
             f"The cap is {data['cap_seconds']:,} GPU-lock seconds per arm. "
             "Swarm predictions use each arm’s last evaluated update. Gold hops label readouts and credit classes.",
             "", *d1_header]
    readouts = {label: item for label, item in data["references"].items() if item is not None}
    for arm, entry in data["arms"].items():
        readouts.update((f"{arm} u{step}", item) for step, item in entry["evaluations"].items())
    for label, readout in readouts.items():
        summary = readout["summary"]
        if "classes" in readout:
            lines.append(d1_row(label, summary))
        else:
            cells = [*(interval(summary["accuracy"][key]) for key in ("em", "f1")),
                     fmt(summary["timing"]["task"]["mean"]), *("—" for _ in range(6)),
                     *(fmt(summary[key] / summary["tasks"]) for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens"))]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(["", "| Readout | P(L1) | Woken | Not woken | Exact | Sentence | Echo | Other | NONE |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label, readout in readouts.items():
        if classes := readout.get("classes"):
            total = sum(classes[key] for key in CLASSES)
            cells = [count(readout["summary"]["audit"]["last_in_wave1"]), str(total), str(classes.get("not_woken", 0)),
                     *(proportion(fraction(classes[key], total)) for key in CLASSES)]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(["", "| Arm | Updates completed | Optimizer steps | Closed GPU-lock s | Status |",
                  "| --- | ---: | ---: | ---: | --- |"])
    for arm, entry in data["arms"].items():
        updates = entry["updates"]
        state = "closed" if entry["closed"] else "in progress" if updates else "pending"
        lines.append(f'| {arm} | {len(updates)} | {sum(row["optimizer_steps"] for row in updates.values())} | '
                     f'{entry["gpu_lock_seconds"]:,} | {state} |')
    lines.extend(["", "| Prediction | Registered target | Result |", "| --- | --- | --- |"])
    for key, entry in data["predictions"].items():
        lines.append(f'| {key} | {TARGETS[key]} | {reading(entry["passed"])} |')
    lines.extend(["", "| Prediction | Arm | Observed | Result |", "| --- | --- | --- | --- |"])
    for key, entry in data["predictions"].items():
        for arm, checks in entry["arms"].items():
            if all(row["observed"] is None for row in checks.values()):
                continue
            observed = ", ".join(f'{name} {fmt(row["observed"])}' for name, row in checks.items())
            lines.append(f'| {key} | {arm} | {observed} | {reading(status([row["passed"] for row in checks.values()]))} |')
    lines.extend(["", "Wave-1 credit signs use the saved per-output advantages, including trained alternatives. "
                  "Each cell shows the sign, summed advantage and output count.", "",
                  "| Arm | Update | Holder exact | Holder other | Non-holder |", "| --- | ---: | --- | --- | --- |"])
    for arm, entry in data["arms"].items():
        for step, credit in entry["credits"].items():
            cells = [f'{credit[key]["sign"]} {credit[key]["sum"]:.6g} ({credit[key]["count"]})'
                     if credit[key]["count"] else "—" for key in CREDIT_CLASSES]
            lines.append(f"| {arm} | {step} | " + " | ".join(cells) + " |")
    return lines
