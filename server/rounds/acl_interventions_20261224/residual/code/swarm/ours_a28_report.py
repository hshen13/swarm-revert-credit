"""Report each saved Amendment 28 part and its registered predictions."""

from pathlib import Path
from statistics import mean

from . import ours_a25_eval as a25_eval, ours_a25_training_report as a25_training
from .information import Bootstrap
from .ours_a24_report import check, status
from .ours_a25_report import paired
from .ours_a28_eval import CLASSES, GATE, T0, T3
from .ours_a28_teacher import AMENDMENT, NOTE_FILE, OUT
from .ours_a28_train import ARMS, SINGLE, SWARM
from .ours_v3 import read, source
from .ours_v4_report import fmt
from .ours_v4_stage_a import annotations
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

HEADER = "## Amendment 28 — Teacher on the whiteboard"
CONTROLS = ("S", a25_eval.SINGLE, *a25_eval.REFERENCES)


def gpu_seconds(pattern):
    holds = gpu_holds(ROOT / "logs", pattern)
    return sum((end - start).total_seconds() for _, start, end in holds)


def training_rows(arm):
    folder = OUT / arm
    updates = {}
    for step in range(1, 9):
        dest = folder / f"update_{step}"
        if (dest / "summary.json").is_file():
            credit = dest / "advantages.json"
            updates[step] = {**read(dest / "summary.json"), "source": source(dest / "summary.json"),
                             "teacher": {key: value for key, value in read(credit).items() if key != "outputs"}}
    splits = {"dev50": a25_eval.a19.stage_d.problems(), "H300": a25_eval.h300()}
    evaluations = {}
    for step in (4, 8) if arm == SWARM else (8,):
        for split, items in splits.items():
            gold = dict(annotations({item.id for item in items})) if arm == SWARM else None
            aliases = a25_training.held_aliases(items, gold) if gold else None
            for mode in ("full", "wave1") if arm == SWARM else ("full",):
                dest = folder / f"evaluation_{step}" / split / mode
                path = dest / "summary.json"
                if path.is_file():
                    label = f"u{step} {split} {mode}"
                    evaluations[label] = (a25_training.readout(dest, items, gold, aliases) if gold
                                          else {"summary": read(path), "source": source(path)})
    return {"updates": updates, "evaluations": evaluations, "gpu_lock_seconds": gpu_seconds(f"a28_{arm}_link*.log")}


def compare():
    if not (T3 / "summary.json").is_file():
        return None
    baseline = a25_eval.OUT / "E1"
    paths = {entry["label"]: baseline / f"checkpoint_{index:02}/H300/a25_summary.json"
             for index, entry in enumerate(a25_eval.plan("E1")["checkpoints"], 1)
             if entry["label"] in CONTROLS}
    paths.update({arm: T3 / arm / "a25_summary.json" for arm in ARMS})
    scores = {arm: read(path) for arm, path in paths.items()}
    ids = read(a25_eval.MANIFEST)["ids"]
    bootstrap = {n: Bootstrap.create(ids[:n], seed=a25_eval.SEED) for n in (100, 300)}
    treatment = {task: row["em"] for task, row in scores[SWARM]["tasks"].items()}
    probe_reference = mean(scores["S"]["probe_seconds_per_step"])
    table = {}
    for arm, result in scores.items():
        rows, probes = result["tasks"], result["probe_seconds_per_step"]
        table[arm] = {"n": len(rows), "em": mean(row["em"] for row in rows.values()),
                      "f1": mean(row["f1"] for row in rows.values()),
                      "mean_seconds": result["mean_seconds"],
                      "normalized_seconds": mean(row["seconds"] * probe_reference / probes[row["block"] - 1]
                                                 for row in rows.values()),
                      "paired_difference": paired(bootstrap[len(rows)], treatment,
                                                  {task: row["em"] for task, row in rows.items()}),
                      "serial_tasks": result["serial_tasks"], "source": source(paths[arm])}
    aliases = T3 / SWARM / "board_alias.json"
    return {"rows": table, "order": read(T3 / "summary.json")["order"], "probe_reference": probe_reference,
            "board_alias_share": read(aliases)["share"], "board_alias_source": source(aliases),
            "gpu_lock_seconds": gpu_seconds("a28_t3.log")}


def predictions(notes, gate, heldout):
    z = {f"Z{n}": None for n in range(1, 9)}
    if notes:
        z["Z1"] = check(notes["kept_share"], .55, .72)["passed"]
    if gate:
        p, classes = gate["probabilities"], gate["classes"]
        z["Z2"] = status([check(p["All"]["teacher"], lower=.45)["passed"],
                          check(p["Other recorded output"]["teacher"], lower=.35)["passed"]])
        values = [classes[name]["mean_rho_sum"] for name in (CLASSES[0], *CLASSES[2:5])]
        z["Z3"] = status([None if value is None else (value > 0 if index == 0 else value < 0)
                          for index, value in enumerate(values)])
    if heldout:
        rows = heldout["rows"]
        em, aliases = rows[SWARM]["em"], heldout["board_alias_share"]
        z["Z4"] = .43 <= em <= .53 and .02 <= rows["S"]["paired_difference"]["mean"] <= .12
        z["Z5"] = rows[SWARM]["mean_seconds"] <= 1.6
        z["Z6"] = aliases >= .62 and aliases - em <= .12
        z["Z7"] = .32 <= rows[SINGLE]["em"] <= .40 and rows[SINGLE]["paired_difference"]["mean"] >= .07
        z["Z8"] = -.20 <= rows["long-thinking"]["paired_difference"]["mean"] <= -.08
    return z


def render(data):
    lines = [HEADER, ""]
    if notes := data.get("notes"):
        lines.extend(["### T0 — Notes and teacher check", "",
                      f'{len(notes["task_ids"])} tasks. Kept share {fmt(notes["kept_share"])}. '
                      f'Cut share {fmt(notes["cut_share"])}. Mean and median completion tokens '
                      f'{fmt(notes["mean_completion_tokens"])} and {fmt(notes["median_completion_tokens"])}. '
                      f'Note generation used {notes["gpu_lock_seconds"]:.0f} GPU-lock seconds.', ""])
    if gate := data.get("gate"):
        lines.extend(["| Reader cohort | N | Teacher p at T=1 | Rollout p at T=1 | E5a rollout p at T=0.7 | Δ at T=1 [95% CI] |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for label, row in gate["probabilities"].items():
            values = " | ".join(fmt(row[field]) for field in ("teacher", "old", "old_temperature_0_7"))
            interval = " [" + ", ".join(fmt(edge) for edge in row["ci95"]) + "]" if row["ci95"] else ""
            lines.append(f'| {label} | {row["n"]} | {values} | {fmt(row["teacher_minus_old"])}{interval} |')
        lines.extend(["", "| Output class | N | Mean Σρ (nats) |", "| --- | ---: | ---: |"])
        lines.extend(f'| {label} | {row["n"]} | {fmt(row["mean_rho_sum"])} |'
                     for label, row in gate["classes"].items())
        outcome = "passed" if gate["gate_passed"] else "failed. Training stopped at T0"
        lines.extend(["", f'The teacher gate {outcome}. The paired mean difference was '
                      f'{fmt(gate["gate_delta"])} against a threshold of {GATE:.2f}. '
                      f'Teacher scoring used {gate["gpu_lock_seconds"]:.0f} GPU-lock seconds.', ""])
    for arm, result in data["training"].items():
        part = "T1" if arm == SWARM else "T2"
        lines.extend([f"### {part} — {arm}", "",
                      f'{len(result["updates"])} updates and {result["gpu_lock_seconds"]:.0f} GPU-lock seconds.',
                      "", "| Readout | EM | F1 | Mean task s | Completion tokens/task | Exact | Sentence | Echo | Other | NONE |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for label, record in result["evaluations"].items():
            row = record["summary"]
            classes = " | ".join(str(record.get("classes", {}).get(name, "—")) for name in a25_training.CLASSES)
            lines.append(f'| {label} | {fmt(row["accuracy"]["em"]["mean"])} | {fmt(row["accuracy"]["f1"]["mean"])} | '
                         f'{fmt(row["timing"]["task"]["mean"])} | {row["completion_tokens"] / row["tasks"]:.1f} | {classes} |')
        lines.extend(["", "| Update | Mean ρ per scored token | Mean Σρ per call | Share of calls with teacher |",
                      "| --- | ---: | ---: | ---: |"])
        for step, row in result["updates"].items():
            log = row["teacher"]
            lines.append(f'| {step} | {fmt(log["mean_rho_applied_tokens"])} | '
                         f'{fmt(log["mean_rho_per_call"])} | {fmt(log["teacher_call_share"])} |')
        lines.append("")
    if heldout := data.get("heldout"):
        lines.extend(["### T3 — Held-out comparison", "",
                      "Probe-normalized seconds use the recorded S probe mean as the reference. Long-thinking "
                      "time is mean per-task latency for concurrent blocks of ten on its 100 tasks.", "",
                      "| Arm | N | EM | F1 | Mean task s | Probe-normalized s | S-TW minus row EM [95% CI] |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | --- |"])
        for arm in ("S", SWARM, a25_eval.SINGLE, SINGLE, *a25_eval.REFERENCES):
            row = heldout["rows"][arm]
            pair = row["paired_difference"]
            low, high = pair["ci95"]
            lines.append(f'| {arm} | {row["n"]} | {fmt(row["em"])} | {fmt(row["f1"])} | {fmt(row["mean_seconds"])} | '
                         f'{fmt(row["normalized_seconds"])} | {pair["mean"]:+.3f} [{low:+.3f}, {high:+.3f}] |')
        lines.extend(["", f'S-TW final-board alias share was {fmt(heldout["board_alias_share"])}.', ""])
    lines.extend(["| Prediction | Outcome |", "| --- | --- |"])
    for name, passed in data["predictions"].items():
        outcome = "passed" if passed else "failed" if passed is False else "unmeasured"
        lines.append(f"| {name} | {outcome} |")
    return "\n".join(lines) + "\n"


def main():
    if not NOTE_FILE.is_file():
        return
    notes = read(NOTE_FILE)
    data = {"notes": {**{key: value for key, value in notes.items() if key != "rows"},
                      "task_ids": [row["problem"] for row in notes["rows"]], "source": source(NOTE_FILE),
                      "gpu_lock_seconds": gpu_seconds("a28_t0_notes.log")},
            "training": {arm: training_rows(arm) for arm in ARMS if (OUT / arm).is_dir()},
            "inputs": [source(AMENDMENT)],
            "scripts": [source(Path(__file__).with_name(name)) for name in
                        ("ours_a28_report.py", "ours_a28_eval.py", "ours_a28_teacher.py", "ours_a28_train.py")]}
    if (path := T0 / "summary.json").is_file():
        data["gate"] = {**read(path), "source": source(path), "gpu_lock_seconds": gpu_seconds("a28_t0_teacher.log")}
    if heldout := compare():
        data["heldout"] = heldout
    data["predictions"] = predictions(data["notes"], data.get("gate"), data.get("heldout"))
    machine = ROOT / "results/report_data.json"
    previous = read(machine)
    previous["train_a13"]["amendment_28"] = data
    write_json(machine, previous)
    report = ROOT / "TRAIN_A13_REPORT.md"
    existing = report.read_text().partition("\n" + HEADER)[0].rstrip()
    report.write_text(f"{existing}\n\n{render(data)}")


if __name__ == "__main__":
    guarded(main)
