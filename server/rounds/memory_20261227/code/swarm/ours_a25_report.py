"""Update the Amendment 25 report as its registered parts finish."""

from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from .information import Bootstrap
from .ours_a13 import row_file
from .ours_a22_report import CLASSES
from .ours_a25_cpu import AMENDMENT, MANIFEST, OUT, SEED
from .ours_a25_eval import WAVE1, plan
from .ours_a25_replay import DEST as E3_OUT
from . import ours_a25_training_report as training
from .ours_a68 import BASE
from .ours_v3 import read, source
from .ours_v4_stage_a import annotations, hop_fact
from .ours_v4_train import problems
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds
from .tasks import load_problems


def paired(bootstrap, a, b):
    diff = np.array([a[key] - b[key] for key in bootstrap.problems])
    return {"mean": float(diff.mean()), "ci95": np.quantile(diff[bootstrap.draws].mean(axis=1), (.025, .975)).tolist()}


def task_metrics(result):
    classes = result["woken_holder_classes"]
    total = sum(classes[cls] for cls in CLASSES) if classes else 0
    rows = result["tasks"].values()
    return {"woken_holder_exact_share": classes["exact"] / total if total else None,
            "em": mean(row["em"] for row in rows), "f1": mean(row["f1"] for row in rows),
            "cut_share": sum(row["cut_calls"] for row in rows) / sum(row["calls"] for row in rows),
            "unparsable_share": mean(not row["parsable"] for row in rows)}


def evaluate_e1(manifest, measured):
    tasks = {key: row["tasks"] for key, row in measured.items()}
    ids = manifest["ids"]
    boot = {n: Bootstrap.create(ids[:n], seed=SEED) for n in (100, 300)}
    em = {key: {task: values["em"] for task, values in rows.items()} for key, rows in tasks.items()}
    comparisons = {}
    for key in tasks.keys() - {"S"}:
        if "S" in tasks:
            comparisons[key] = paired(boot[len(tasks[key])], em["S"], em[key])
    for result in measured.values():
        result.update(task_metrics(result))
    timings = {}
    if "S" in measured:
        for key, result in measured.items():
            if result["serial_tasks"]:
                def times(entry, *, normalize=False):
                    return np.array([value["seconds"] / (entry["probe_seconds_per_step"][value["block"] - 1]
                                     if normalize else 1) for task in boot[300].problems
                                     for value in [entry["tasks"][task]]])

                s_time, other_time = times(measured["S"]), times(result)
                normalized_s, normalized_other = times(measured["S"], normalize=True), times(result, normalize=True)
                timings[key] = {"raw": float(s_time.mean() / other_time.mean()),
                                "probe_normalized": float(normalized_s.mean() / normalized_other.mean())}
    predictions = dict.fromkeys(("H1", "H2", "H3", "H4", "H5"))
    if value := comparisons.get(BASE):
        predictions["H1"] = .06 <= value["mean"] <= .20 and value["ci95"][0] > 0
    if {"BL-CCPO", "BL-SHARP"} <= comparisons.keys():
        predictions["H2"] = (-.02 <= comparisons["BL-CCPO"]["mean"] <= .14 and
                             -.04 <= comparisons["BL-SHARP"]["mean"] <= .12)
    swarm = (*WAVE1, "BL-MAGRPO-8")
    if set(swarm) <= measured.keys():
        exact = {key: measured[key]["woken_holder_exact_share"] for key in swarm}
        if all(value is not None for value in exact.values()):
            predictions["H3"] = exact["S"] >= .30 and all(exact[key] <= .25 for key in swarm if key != "S")
    if value := comparisons.get("default-thinking"):
        predictions["H4"] = -.10 <= value["mean"] <= .06
    if value := timings.get("default-thinking"):
        predictions["H5"] = value["raw"] <= .25
    return {"rows": measured, "paired_s_minus_other_em": comparisons,
            "s_task_time_over_other": timings, "predictions": predictions}


def evaluate_e2(splits, previous):
    dev = problems()
    gold = dict(annotations({item.id for item in dev}))
    for key, result in splits.items():
        if "dev50" in result:
            original = ROOT / result["dev50"]["checkpoint"]["evaluation"]["path"]
            path = original.parent
            rows = {item.id: read(row_file(path, item)) for item in dev}
            result["dev50"]["full_inputs"] = [source(row_file(path, item)) for item in dev]
            result["dev50"]["pairs"] = {task: {"full_em": row["em"], "wave1_em": result["dev50"]["tasks"][task]["em"],
                                               "full_last_hop": any(hop_fact(card, gold[task][-1])
                                                                    for card in row["waves"][-1]["board"]),
                                               "wave1_last_hop": result["dev50"]["tasks"][task]["last_hop"]}
                                        for task, row in rows.items()}
        if "H300" in result and key in previous:
            original = previous[key]["tasks"]
            result["H300"]["pairs"] = {task: {"full_em": original[task]["em"], "wave1_em": row["em"],
                                              "full_last_hop": original[task]["last_hop"], "wave1_last_hop": row["last_hop"]}
                                       for task, row in result["H300"]["tasks"].items()}
    counts = {key: Counter({name: sum(row[name] for row in result["dev50"]["pairs"].values())
                            for name in ("full_em", "wave1_em")})
              for key, result in splits.items() if "dev50" in result}
    outcomes = dict.fromkeys(("G1", "G2", "G3", "G4"))
    if "S" in counts:
        outcomes["G1"] = 17 <= counts["S"]["wave1_em"] <= 23
    if BASE in counts:
        outcomes["G2"] = 11 <= counts[BASE]["wave1_em"] <= 17
    if {"S", BASE} <= counts.keys():
        outcomes["G3"] = counts["S"]["wave1_em"] - counts[BASE]["wave1_em"] >= 4
    if {"BL-CCPO", "BL-SHARP"} <= counts.keys():
        outcomes["G4"] = all(counts[key]["full_em"] - counts[key]["wave1_em"] <= 3 for key in ("BL-CCPO", "BL-SHARP"))
    return {"rows": splits, "predictions": outcomes}


def gather():
    manifest = read(MANIFEST)
    audit_path = OUT / "E0_deletion_audit.json"
    audit = read(audit_path)
    ids = set(manifest["ids"])
    data = {"manifest": source(MANIFEST), "audit": source(audit_path), "hop_counts": manifest["hop_counts"],
            "population_hop_counts": manifest["answerable_dev_hop_counts"],
            "original_split_overlaps": {split: sum(p.id in ids for p in load_problems("musique", split))
                                        for split in ("dev", "train", "test")},
            "e0": {key: value for key, value in audit.items() if key != "cards"},
            "predictions": {"R2": audit["duplicate_re_admitted"] / audit["posted_cards"] <= .05},
            "scripts": [source(Path(__file__)), source(ROOT / "code/swarm/ours_a25_cpu.py"),
                        source(ROOT / "code/swarm/ours_a25_eval.py"), source(ROOT / "code/swarm/ours_a13.py"),
                        source(ROOT / "code/swarm/ours_a13_relay.py")],
            "inputs": [source(AMENDMENT), *[source(ROOT / f"data/musique/{split}.jsonl")
                                           for split in ("dev", "train", "test")]]}
    for part in ("E1", "E2"):
        if not (OUT / part / "plan.json").exists():
            continue
        planned = plan(part)
        measured = {}
        for index, entry in enumerate(planned["checkpoints"], 1):
            cell = OUT / part / f"checkpoint_{index:02}"
            for path in sorted(cell.glob("*/a25_summary.json")):
                record = {**read(path), "source": source(path)}
                if (adapter := cell / "adapter.json").exists():
                    record["adapter_inputs"] = read(adapter)
                measured.setdefault(entry["label"], {})[path.parent.name] = record
        if measured:
            if part == "E1":
                result = evaluate_e1(manifest, {key: records["H300"] for key, records in measured.items()})
            else:
                result = evaluate_e2(measured, data.get("E1", {}).get("rows", {}))
            data[part] = {**result, "plan": planned, "source": source(OUT / part / "plan.json"),
                          "gpu_lock_seconds": sum(int((done - start).total_seconds()) + 1 for _, start, done in
                                                  gpu_holds(ROOT / "logs", f"a25_{part.lower()}.log"))}
            data["predictions"].update(result["predictions"])
    if (path := E3_OUT / "summary.json").is_file():
        result = read(path)
        data["E3"] = {key: value for key, value in result.items() if key not in ("cards", "scoring")}
        data["E3"]["source"] = source(path)
        data["E3"]["gpu_lock_seconds"] = sum(int((done - start).total_seconds()) + 1 for _, start, done in
                                              gpu_holds(ROOT / "logs", "a25_e3.log"))
        data["predictions"].update(result["predictions"])
    original_s = data.get("E1", {}).get("rows", {}).get("S")
    s_correct = sum(row["em"] for row in original_s["tasks"].values()) if original_s else None
    if e4 := training.gather(s_correct):
        data["E4"] = e4
        data["predictions"].update({key: value["passed"] for key, value in e4["predictions"].items()})
    return data


def fmt(value):
    return f"{value:.3f}" if value is not None else "—"


def render(data):
    e0 = data["e0"]
    mix = ", ".join(f'{data["hop_counts"][str(h)]} {h}-hop' for h in (2, 3, 4))
    overlap = data["original_split_overlaps"]
    lines = ["## Amendment 25", "", "### E0. H300 and deletion audit", "",
             f'H300 manifest SHA-256 `{data["manifest"]["sha256"]}`. Seed {SEED}, with {mix} questions. '
             "The sample follows the hop proportions in the full answerable MuSiQue development split and excludes "
             "the 50 Stage D evaluation questions and all tasks on the S training schedule. "
             f'It shares {overlap["dev"]} IDs with the broader project development file and {overlap["test"]} with '
             "the project test file, both derived from the same source split.", "",
             "Each denominator is a posted card across the S training rollouts at updates 1–8. "
             "Injected cards are excluded from the denominator.", "",
             "| Check | Cards | Share |", "| --- | ---: | ---: |"]
    for field, label in (("duplicate_re_admitted", "A recorded duplicate passes the validator after deleting the card"),
                         ("multiple_wake_values", "The card's reader was woken by more than one distinct value"),
                         ("more_prompt_changed", "The next recorded MORE call has a changed board prompt"),
                         ("more_becomes_final", "The changed MORE call becomes final under the frontier rule")):
        lines.append(f'| {label} | {e0[field]:,}/{e0["posted_cards"]:,} | {e0[field] / e0["posted_cards"]:.2%} |')
    lines += ["", "For duplicates, the CPU audit rechecks saved candidates in posting order with just the target card removed "
              "and the other sampled outputs fixed. The training rescore removes the target and its wake cone from the "
              "final board and leaves suppressed candidates off the board. It keeps a child if any recorded parent "
              "survives and removes the child if all recorded parents are in the cone. For MORE, the CPU audit checks "
              "the next recorded answerer call after posting and recomputes its frontier on the cone-filtered board. "
              "The training rescore rebuilds the final answerer prompt at the original endpoint. A different prompt "
              "does not establish that the sampled decision would change."]
    if e1 := data.get("E1"):
        lines += ["", "### E1. Held-out evaluation", "",
                  f'Fresh engines in the recorded random order, seed {e1["plan"]["order_seed"]}. EM intervals use '
                  f'{e1["plan"]["bootstrap_resamples"]:,} paired percentile resamples with seed {SEED}. Long thinking '
                  "uses the first 100 questions in blocks of ten and is paired with S on that subset. Default thinking uses "
                  "the original explicit reasoning prompt with the native thinking switch off. Comparable task "
                  "times are from serial tasks, excluding model loading and the fixed probe between blocks.", "",
                  "| Order | Checkpoint | Questions | EM | F1 | S minus row EM [95% CI] | Exact woken share | Mean s | Median s | TTFT ms | ms/step | S time / row time | Probe-normalized | Cut | Unparsable |",
                  "| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for index, entry in enumerate(e1["plan"]["checkpoints"], 1):
            key = entry["label"]
            label = f'{key} u{entry["step"]}' if entry["step"] else key
            if key not in e1["rows"]:
                lines.append(f"| {index} | {label} |" + " — |" * 13)
                continue
            row = e1["rows"][key]
            delta = e1["paired_s_minus_other_em"].get(key)
            contrast = (f'{delta["mean"]:+.3f} [{delta["ci95"][0]:+.3f}, {delta["ci95"][1]:+.3f}]' if delta else "—")
            timing = e1["s_task_time_over_other"].get(key, {})
            measures = [len(row["tasks"]), fmt(row["em"]), fmt(row["f1"]), contrast,
                        fmt(row["woken_holder_exact_share"]), fmt(row["mean_seconds"] if row["serial_tasks"] else None),
                        fmt(row["median_seconds"] if row["serial_tasks"] else None),
                        f'{row["mean_first_batch_ttft"] * 1000:.1f}' if row["serial_tasks"] else "—",
                        f'{row["median_first_batch_seconds_per_step"] * 1000:.1f}' if row["serial_tasks"] else "—",
                        fmt(timing.get("raw")), fmt(timing.get("probe_normalized")), fmt(row["cut_share"]),
                        fmt(row["unparsable_share"])]
            lines.append(f"| {index} | {label} | " + " | ".join(map(str, measures)) + " |")
    if e2 := data.get("E2"):
        lines += ["", "### E2. Wave-1-only answering", "",
                  "The final answerer uses the recorded terminal seed for each matched full run.", "",
                  "| Checkpoint | Set | Questions | Full EM | Wave-1 EM | Full P(L) | Wave-1 P(L) |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for key, splits in e2["rows"].items():
            for split, split_result in splits.items():
                if pairs := split_result.get("pairs"):
                    measures = [fmt(mean(row[field] for row in pairs.values())) for field in
                                ("full_em", "wave1_em", "full_last_hop", "wave1_last_hop")]
                    lines.append(f"| {key} | {split} | {len(pairs)} | " + " | ".join(measures) + " |")
    if e3 := data.get("E3"):
        labels = {"pooled": "Pooled", "wave1": "Wave 1", "wave2": "Wave 2", "wave3+": "Wave 3+",
                  "duplicate_re_admitted": "Duplicate re-admitted", "multiple_wake_values": "Multiple wake values",
                  "more_prompt_changed": "Next MORE prompt changed"}
        lines += ["", "### E3. Rescore versus rerun", "",
                  "Each wave stratum was capped at its eligible count under A71. The keep replay regenerated "
                  "calls after the recorded posting wave and had to reproduce the ordered final board exactly. "
                  "Only successful keep replays entered the credit comparison. The E0 flags were recomputed on "
                  "the saved evaluation rows. Credit metrics for the single wave-3+ card are unavailable.", "",
                  "| Group | Eligible | Registered draw | Drawn | Boards reproduced | Reproduction rate | Nonzero rerun | Sign agreement | Spearman | Mean absolute difference | R1 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for key, label in labels.items():
            row = e3["metrics"][key]
            eligible = e3["available"].get(key, "—")
            target = e3["registered"].get(key, "—")
            if key == "pooled":
                eligible, target = (sum(e3[field].values()) for field in ("available", "registered"))
            outcome = e3["predictions"]["R1"] if key == "pooled" else e3["r1_by_wave"].get(key)
            decision = "—" if outcome is None else "passed" if outcome else "failed"
            nonzero = row["nonzero_rerun"] if row["nonzero_rerun"] is not None else "—"
            values = (eligible, target, row["drawn"], row["reproduced"], fmt(row["reproduction_rate"]), nonzero,
                      fmt(row["sign_agreement"]), fmt(row["spearman"]), fmt(row["mean_absolute_difference"]), decision)
            lines.append(f"| {label} | " + " | ".join(map(str, values)) + " |")
    if e4 := data.get("E4"):
        lines.extend(training.render(e4))
    predictions = data["predictions"]
    lines.extend(["", "### Registered predictions", ""])
    for initial, count in (("G", 4), ("H", 5), ("R", 2), ("X", 5)):
        for index in range(1, count + 1):
            key = f"{initial}{index}"
            outcome = predictions.get(key)
            lines.append(f'- {key} {"n/a" if outcome is None else "passed" if outcome else "failed"}.')
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    write_json(OUT / "summary.json", data)
    machine = ROOT / "results/report_data.json"
    previous = read(machine)
    previous["train_a13"]["amendment_25"] = data
    write_json(machine, previous)
    report = ROOT / "TRAIN_A13_REPORT.md"
    original = report.read_text().partition("\n## Amendment 25\n")[0].rstrip()
    report.write_text(f"{original}\n\n{render(data)}")


if __name__ == "__main__":
    guarded(main)
