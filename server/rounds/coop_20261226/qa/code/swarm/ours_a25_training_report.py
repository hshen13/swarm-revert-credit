"""Summarize Amendment 25 training credits and evaluations."""

from collections import defaultdict
from math import fsum, sqrt
from pathlib import Path
from statistics import mean

from .ours_a13 import row_file
from .ours_a15 import OUT as A15
from .ours_a22_report import CLASSES, woken_holder_classes
from .ours_a23 import TRAIN_GOLD
from .ours_a24_report import CREDIT_CLASSES, check, class_credits, status
from .ours_a25_cpu import h300
from .ours_a25_train import ARMS, CAP, EVALUATIONS, MODES, OUT, QWEN, TOTAL_CAP, UPDATES, hold_seconds, stage_d
from .ours_v3 import read, source
from .ours_v4 import VALUE_CARD
from .ours_v4_report import fmt
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import ROOT, SEED as BOOTSTRAP_SEED
from .scoring import qa_normalize

W_SPEC = ROOT / "amend/A24_W_WITHIN_ROLLOUT_LAW_20261202.md"
CUMULATIVE_SPEC = ROOT / "amend/A24_W4_CUMULATIVE_LAW_20261202.md"


def held_aliases(items, gold):
    aliases = {}
    for item in items:
        hands = item.policy_input().policy_evidence_indices(stage_d.WIDTH)
        aliases[item.id] = [{qa_normalize(alias) for hop in gold[item.id] if hop["paragraph"] in hand
                             for alias in (hop["answer"], *hop["aliases"])} - {""} for hand in hands]
    return aliases


def is_exact(text, aliases):
    value = VALUE_CARD.fullmatch(text.strip())
    return value is not None and qa_normalize(value["value"]) in aliases


def reader_contrast(outputs, aliases):
    readers = [row for row in outputs if row.get("reader") is not None]
    rms = sqrt(mean(row["advantage"] ** 2 for row in readers))
    holders = defaultdict(list)
    exact = []
    for row in readers:
        if row["wave"] == 1 and (held := aliases[row["problem"]][row["share"]]):
            holders[row["episode"]].append(row["advantage"])
            if is_exact(row["text"], held):
                exact.append(row)
    count = sum(map(len, holders.values()))
    centered = [row["advantage"] - fsum(holders[row["episode"]]) / len(holders[row["episode"]]) for row in exact]
    return {"holder_outputs": count, "exact_outputs": len(exact), "reader_rms": rms,
            "exact_share": len(exact) / count if count else None,
            "r_within": fsum(centered) / max(1, len(exact)) / rms if rms else None,
            "credit_signs": class_credits(readers, aliases)}


def credit_curve(updates):
    k = min(7, max(updates, default=0))
    while k >= 3 and any(updates.get(step, {}).get("r_within") is None for step in range(1, k)):
        k -= 1
    last = max(updates, default=0)
    prior = [row["r_within"] for step, row in updates.items() if step < last and row["r_within"] is not None]
    shares = [row["exact_share"] for step, row in updates.items() if 1 < step < last and row["exact_share"] is not None]
    start = updates.get(1, {}).get("exact_share")
    return {"K": k if k >= 3 else None,
            "C_K": fsum(updates[step]["r_within"] for step in range(1, k)) if k >= 3 else None,
            "R_within": mean(prior) if last >= 3 and prior else None,
            "training_share_change": mean(shares) - start if last >= 3 and shares and start is not None else None}


def readout(folder, items, gold, aliases):
    path = folder / "summary.json"
    summary = read(path)
    rows = [read(row_file(folder, item)) for item in items]
    classes = woken_holder_classes(rows, items, gold)
    total = sum(classes[key] for key in CLASSES)
    holder_spans = [is_exact(write["call"]["text"], held) for row in rows for write in row["waves"][0]["readers"]
                    if (held := aliases[row["problem"]][write["share"]])]
    return {"summary": summary, "source": source(path), "classes": classes,
            "woken_exact_share": classes["exact"] / total if total else None,
            "wave1_holder_exact_share": mean(holder_spans) if holder_spans else None,
            "em_count": sum(row["em"] for row in rows), "first_last": summary["audit"]["last_in_wave1"]["count"],
            "tasks": {row["problem"]: {"em": row["em"], "f1": row["f1"]} for row in rows}}


def prediction_checks(arms, base, original_s_h300):
    full_dev = {arm: data["evaluations"].get(8, {}).get("dev50", {}).get("full", {})
                for arm, data in arms.items()}

    def change(row):
        share = row.get("wave1_holder_exact_share")
        return share - base["wave1_holder_exact_share"] if share is not None else None

    gs, s2, ru, gu = (full_dev[arm] for arm in ARMS)
    fg_h300 = arms["F-GS"]["evaluations"].get(8, {}).get("H300", {}).get("full", {})
    s2_h300 = arms["S-s2"]["evaluations"].get(8, {}).get("H300", {}).get("full", {})
    fg_em, s2_em = (row.get("em_count") for row in (fg_h300, s2_h300))

    def h300_gap(value):
        return (value - fg_em) / len(fg_h300["tasks"]) if None not in (value, fg_em) else None
    results = {
        "X1": {"Exact-share change": check(change(gs), -.06, .04), "P(L1) count": check(gs.get("first_last"), upper=14),
               "EM count": check(gs.get("em_count"), upper=21)},
        "X2": {"Exact-share change": check(change(gu), -.06, .04), "EM count": check(gu.get("em_count"), upper=21)},
        "X3": {"Woken-holder exact share": check(ru.get("woken_exact_share"), upper=.25),
               "Exact-share change": check(change(ru), upper=.05), "EM count": check(ru.get("em_count"), 15, 23)},
        "X4": {"EM count": check(s2.get("em_count"), 21, 29), "Exact-share change": check(change(s2), lower=.10),
               "Woken-holder exact share": check(s2.get("woken_exact_share"), lower=.30)},
        "X5": {"S minus F-GS EM": check(h300_gap(original_s_h300), lower=.04),
               "S-s2 minus F-GS EM": check(h300_gap(s2_em), lower=.04)},
    }
    return {key: {"checks": checks, "passed": status([row["passed"] for row in checks.values()])}
            for key, checks in results.items()}


def gather(original_s_h300):
    if not OUT.is_dir():
        return None
    train_ids = {task for step in range(1, UPDATES + 1) for task in stage_d.task_ids(step, "F")}
    train = stage_d.train_items(sorted(train_ids))
    train_aliases = held_aliases(train, dict(annotations(train_ids, path=TRAIN_GOLD)))
    splits = {"dev50": stage_d.problems(), "H300": h300()}
    gold = dict(annotations({item.id for items in splits.values() for item in items}))
    eval_aliases = {split: held_aliases(items, gold) for split, items in splits.items()}
    base = readout(A15 / QWEN / "D0/a", splits["dev50"], gold, eval_aliases["dev50"])
    arms = {}
    for arm in ARMS:
        dest = OUT / arm
        updates, evaluations = {}, defaultdict(lambda: defaultdict(dict))
        for step in range(1, UPDATES + 1):
            path = dest / f"update_{step}/summary.json"
            if path.is_file():
                update = read(path)
                advantages = update["credit"]["advantages"]
                updates[step] = {**reader_contrast(read(ROOT / advantages["path"])["outputs"], train_aliases),
                                 "optimizer_steps": len(update["optimizer_steps"]), "source": source(path),
                                 "advantages": advantages}
        for step in EVALUATIONS:
            for split, tasks in splits.items():
                for mode in MODES:
                    folder = dest / f"evaluation_{step}" / split / mode
                    if (folder / "summary.json").is_file():
                        evaluations[step][split][mode] = readout(folder, tasks, gold, eval_aliases[split])
        done = ROOT / "queue" / f"a25_e4_{arm}.done"
        logs = sorted((ROOT / "logs").glob(f"a25_e4_{arm}_link*.log"))
        arms[arm] = {"updates": updates, "evaluations": evaluations, **credit_curve(updates),
                     "lock_seconds": hold_seconds(f"a25_e4_{arm}_link*.log"),
                     "status": done.read_text().strip() if done.is_file() else "in progress" if logs else "pending",
                     "logs": [source(path) for path in logs if (ROOT / "queue" / f"{path.stem}.exit").is_file()]}
    return {"arms": arms, "base_dev": base, "predictions": prediction_checks(arms, base, original_s_h300),
            "arm_cap_seconds": CAP, "total_cap_seconds": TOTAL_CAP,
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": 10_000,
            "inputs": [source(path) for path in (ANNOTATION, TRAIN_GOLD, W_SPEC, CUMULATIVE_SPEC, stage_d.PLAN)],
            "scripts": [source(Path(__file__)), *[source(ROOT / "code/swarm" / name) for name in
                        ("ours_a25_train.py", "ours_a22.py", "ours_a24_report.py")]]}


def render(result):
    from .ours_a13_report import D1_HEADER, d1_row

    lines = ["", "### E4. Score × credit", "",
             "The board score varies reader credit. Every arm computes S's final-answerer coefficient by "
             "subtracting s_sync(B) from board-licensed correctness.",
             "", *D1_HEADER]
    readouts = []
    for arm, data in result["arms"].items():
        for step, splits in data["evaluations"].items():
            for split, modes in splits.items():
                readouts.extend((f"{arm} u{step} {split} {mode}", row) for mode, row in modes.items())
    lines.extend(d1_row(label, row["summary"]) for label, row in readouts)
    lines.extend(["", "Exact-span changes for X1–X4 compare the wave-1 holder share at update 8 with the "
                  "untrained readout on the 50 development questions. Training share change follows A24 and "
                  "compares the mean of the intervening rollout shares with the first rollout share.", "",
                  "| Readout | P(L1) count | Wave-1 holder exact share | Woken-holder exact share |",
                  "| --- | ---: | ---: | ---: |"])
    for label, row in [("D0′ (a′) dev50 full", result["base_dev"]), *readouts]:
        lines.append(f'| {label} | {row["first_last"]} | {fmt(row["wave1_holder_exact_share"])} | '
                     f'{fmt(row["woken_exact_share"])} |')
    lines.extend(["", "| Arm | Updates | Optimizer steps | GPU-lock s | R_within | K | C_K | Training share change | Status |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for arm, data in result["arms"].items():
        updates = data["updates"]
        steps = sum(row["optimizer_steps"] for row in updates.values())
        lines.append(f'| {arm} | {len(updates)} | {steps} | {data["lock_seconds"]:,} | {fmt(data["R_within"])} | '
                     f'{data["K"] or "—"} | {fmt(data["C_K"])} | {fmt(data["training_share_change"])} | {data["status"]} |')
    lines.extend(["", "| Arm | Update | Exact share | r_within | Holder exact credit | Holder other credit | Non-holder credit |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm, data in result["arms"].items():
        for step, row in data["updates"].items():
            credits = [f'{row["credit_signs"][key]["sum"]:+.6g} ({row["credit_signs"][key]["count"]})'
                       for key in CREDIT_CLASSES]
            lines.append(f'| {arm} | {step} | {fmt(row["exact_share"])} | {fmt(row["r_within"])} | ' + " | ".join(credits) + " |")
    lines.extend(["", "| Prediction | Measure | Observed | Result |", "| --- | --- | ---: | --- |"])
    for name, entry in result["predictions"].items():
        for measure, metric in entry["checks"].items():
            passed = metric["passed"]
            lines.append(f'| {name} | {measure} | {fmt(metric["observed"])} | '
                         f'{"n/a" if passed is None else "passed" if passed else "failed"} |')
    return lines
