"""Report Amendment 33 evaluations using the frozen E1 questions."""

import argparse
from pathlib import Path
from statistics import mean

from .information import Bootstrap
from .ours_a13 import row_file
from .ours_a22_report import CLASSES
from .ours_a25_cpu import MANIFEST, OUT as A25, SEED, h300
from .ours_a25_report import evaluate_e1, fmt, paired, task_metrics
from .ours_a33 import OUT, PARTIAL, X2, X2_SEEDS, x2_hold_seconds
from .ours_v3 import read, source
from .ours_v4_train import problems
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

HEADER = "## Amendment 33"
X1 = OUT / "X1"


def predictions(rows, comparisons, untrained_em):
    primary = [label for label in rows if label not in {*PARTIAL, "S"}]
    checks = {}
    if len(primary) == 5:
        checks["Z1"] = all(.28 <= rows[label]["em"] <= .39 for label in primary)
        checks["Z2"] = (all(comparisons[label]["mean"] >= .03 for label in primary)
                        and sum(comparisons[label]["ci95"][0] > 0 for label in primary) >= 3)
        exact = [rows[label]["woken_holder_exact_share"] for label in primary]
        checks["Z3"] = all(share is not None and share <= .10 for share in exact)
    if PARTIAL <= rows.keys():
        checks["Z4"] = all(abs(rows[label]["em"] - untrained_em) <= .05 for label in PARTIAL)
    return checks


def gather():
    plan_path = X1 / "plan.json"
    plan = read(plan_path)
    saved = read(A25 / "E1/plan.json")["checkpoints"]
    references = {entry["label"]: A25 / "E1" / f"checkpoint_{i:02}/H300/a25_summary.json"
                  for i, entry in enumerate(saved, 1) if entry["label"] in ("S", "D0′ (a′)")}
    measured = {"S": read(references["S"])}
    inputs = [source(plan_path), source(MANIFEST), *map(source, references.values())]
    dev = problems()
    dev_boot = Bootstrap.create([item.id for item in dev], seed=SEED)
    s_dev_paths = [row_file((ROOT / plan["s_u8"]["path"]).parent, item) for item in dev]
    s_dev = {item.id: read(path)["em"] for item, path in zip(dev, s_dev_paths, strict=True)}
    dev_rows, wave1 = {}, {}
    for index, entry in enumerate(plan["checkpoints"], 1):
        label = entry["label"]
        folder = X1 / f"checkpoint_{index:02}"
        if (adapter := folder / "adapter.json").is_file():
            inputs.extend(read(adapter))
        for split in entry["splits"]:
            if (path := folder / split / "a25_summary.json").is_file():
                full = read(path)
                inputs.append(source(path))
                if split == "H300":
                    measured[label] = full
                else:
                    dev_rows[label] = {**full, **task_metrics(full), "paired_em": paired(
                        dev_boot, s_dev, {task: row["em"] for task, row in full["tasks"].items()})}
            if (path := folder / f"{split}_wave1/a25_summary.json").is_file():
                wave1.setdefault(label, {})[split] = mean(row["em"] for row in read(path)["tasks"].values())
                inputs.append(source(path))
    if dev_rows:
        inputs.extend(map(source, s_dev_paths))
    comparison = evaluate_e1(read(MANIFEST), measured)
    holds = list(gpu_holds(ROOT / "logs", "a33_x1_link*.log"))
    inputs.extend(source(path) for path, _, _ in holds)
    split_rows = {"H300": measured, "dev50": dev_rows}
    complete = all(entry["label"] in split_rows[split] and split in wave1.get(entry["label"], {})
                   for entry in plan["checkpoints"] for split in entry["splits"])
    untrained_em = task_metrics(read(references["D0′ (a′)"]))["em"]
    return {"plan": plan, "H300": comparison["rows"], "dev50": dev_rows, "wave1": wave1,
            "paired_h300_em": comparison["paired_s_minus_other_em"], "h300_timing": comparison["s_task_time_over_other"],
            "gpu_lock_seconds": sum(int((end - start).total_seconds()) + 1 for _, start, end in holds),
            "complete": complete, "predictions": predictions(comparison["rows"], comparison["paired_s_minus_other_em"],
                                                            untrained_em),
            "inputs": inputs, "scripts": [source(Path(__file__)), source(ROOT / "code/swarm/ours_a33.py"),
                                           source(ROOT / "code/swarm/ours_a25_eval.py"),
                                           source(ROOT / "code/swarm/ours_a25_report.py")]}


def render(data):
    lines = ["### X1. Held-out evaluations of seven baselines", "",
             f'GPU-lock time was {data["gpu_lock_seconds"] / 3600:.3f} hours. Fresh engines used the recorded '
             "order with seed 20261207. Intervals use 10,000 paired question resamples against S u8. The wave-1 "
             "answerer uses the matched full run's terminal seed. S timing ratios use its recorded E1 H300 run.", "",
             "| Order | Checkpoint | Split | Questions | EM | F1 | S minus row EM [95% CI] | Exact woken share | Holder counts (exact / sentence / echo / other / NONE / not woken) | Wave-1 EM | Mean s | Median s | TTFT ms | ms/step | S time / row time | Probe-normalized | Cut | Unparsable |",
             "| ---: | --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for index, entry in enumerate(data["plan"]["checkpoints"], 1):
        arm, step = entry["label"], entry["step"]
        label = f"{arm} (after {step} {'update' if step == 1 else 'updates'})" if arm in PARTIAL else f"{arm} u{step}"
        for split in entry["splits"]:
            row = data[split].get(arm)
            if row is None:
                lines.append(f"| {index} | {label} | {split} |" + " — |" * 15)
                continue
            delta = data["paired_h300_em"][arm] if split == "H300" else row["paired_em"]
            contrast = f'{delta["mean"]:+.3f} [{delta["ci95"][0]:+.3f}, {delta["ci95"][1]:+.3f}]'
            timing = data["h300_timing"].get(arm, {}) if split == "H300" else {}
            classes = row["woken_holder_classes"]
            counts = " / ".join(str(classes.get(kind, 0)) for kind in (*CLASSES, "not_woken"))
            measures = [len(row["tasks"]), fmt(row["em"]), fmt(row["f1"]), contrast,
                        fmt(row["woken_holder_exact_share"]), counts, fmt(data["wave1"].get(arm, {}).get(split)),
                        fmt(row["mean_seconds"]), fmt(row["median_seconds"]), f'{row["mean_first_batch_ttft"] * 1000:.1f}',
                        f'{row["median_first_batch_seconds_per_step"] * 1000:.1f}', fmt(timing.get("raw")),
                        fmt(timing.get("probe_normalized")), fmt(row["cut_share"]), fmt(row["unparsable_share"])]
            lines.append(f"| {index} | {label} | {split} | " + " | ".join(map(str, measures)) + " |")
    lines.extend(["", "Exact woken share uses the five output classes as its denominator. The last count gives "
                  "holders absent from the reader batch at their first eligible board.", ""])
    h300 = data["H300"]
    primary = {arm: row for arm, row in h300.items() if arm not in {*PARTIAL, "S"}}
    observations = {}
    if data["complete"]:
        lowest_em_arm = min(primary, key=lambda arm: primary[arm]["em"])
        highest_em_arm = max(primary, key=lambda arm: primary[arm]["em"])
        observations["Z1"] = (f"H300 EM ranged from {primary[lowest_em_arm]['em']:.3f} for {lowest_em_arm} "
                              f"to {primary[highest_em_arm]['em']:.3f} for {highest_em_arm}.")
        positive = sum(data["paired_h300_em"][arm]["ci95"][0] > 0 for arm in primary)
        lowest = min(data["paired_h300_em"][arm]["mean"] for arm in primary)
        observations["Z2"] = f"The smallest S advantage was {lowest:+.3f}, with {positive}/5 paired intervals above zero."
        under_limit = sum(row["woken_holder_exact_share"] is not None and row["woken_holder_exact_share"] <= .10
                          for row in primary.values())
        observations["Z3"] = f"{under_limit}/5 checkpoints met the 0.10 exact-share threshold."
        observations["Z4"] = f"H300 EM was {h300['BL-COSAC']['em']:.3f} for COSAC and {h300['BL-C3-8']['em']:.3f} for C3."
    for number in ("Z1", "Z2", "Z3", "Z4"):
        value = data["predictions"].get(number)
        status = "pending" if value is None else "met" if value else "missed"
        lines.append(f"- {number} {status}. {observations.get(number, '')}".rstrip())
    return "\n".join(lines) + "\n"


def x2_predictions(seeds, contrasts):
    checks = {}
    if {"dev50", "H300"} <= seeds.get("S-s3", {}).keys():
        dev, held = (seeds["S-s3"][split] for split in ("dev50", "H300"))
        checks["Z5"] = (.37 <= held["em"] <= .46 and .40 <= dev["em"] <= .56
                        and (held["woken_holder_exact_share"] or 0) >= .20)
    baseline = [label for label, (arm, _) in X2_SEEDS.items() if arm != "S"]
    if all("H300" in seeds.get(label, {}) for label in baseline):
        rows = [seeds[label]["H300"] for label in baseline]
        checks["Z6"] = all(.32 <= row["em"] <= .40 and row["woken_holder_exact_share"] is not None
                           and row["woken_holder_exact_share"] <= .12 for row in rows)
    if "BL-CCPO" in contrasts:
        checks["Z8"] = contrasts["BL-CCPO"]["ci95"][0] > 0
        if "BL-SHARP" in contrasts:
            checks["Z7"] = contrasts["BL-CCPO"]["mean"] >= .03 and contrasts["BL-SHARP"]["mean"] >= .02
    return checks


def gather_x2():
    plan_path = X2 / "plan.json"
    e1_plan = A25 / "E1/plan.json"
    references = {entry["label"]: (index, entry) for index, entry in enumerate(read(e1_plan)["checkpoints"], 1)}
    items = {"dev50": problems(), "H300": h300()}
    boot = {split: Bootstrap.create([item.id for item in tasks], seed=SEED) for split, tasks in items.items()}
    inputs = [source(path) for path in (plan_path, MANIFEST, e1_plan)]
    seeds, means, contrasts, comparisons = {}, {}, {}, {}

    def recorded(folder, split):
        summary = read(folder / "summary.json")
        inputs.extend([source(folder / "summary.json"), *summary["inputs"]])
        tasks = {item.id: read(row_file(folder, item)) for item in items[split]}
        return {"tasks": {key: {field: row[field] for field in ("em", "f1")} for key, row in tasks.items()},
                "em": summary["accuracy"]["em"]["mean"], "f1": summary["accuracy"]["f1"]["mean"]}

    for label in ("S", "BL-CCPO", "BL-SHARP"):
        index, entry = references[label]
        path = A25 / "E1" / f"checkpoint_{index:02}/H300/a25_summary.json"
        held = read(path)
        inputs.append(source(path))
        seeds[label] = {"update": entry["step"], "dev50": recorded((ROOT / entry["evaluation"]["path"]).parent, "dev50"),
                        "H300": {**held, **task_metrics(held)}}
    s2 = A25 / "E4/S-s2/evaluation_8"
    seeds["S-s2"] = {"update": 8, **{split: recorded(s2 / split / "full", split) for split in items}}
    for label in X2_SEEDS:
        folder = X2 / "evaluation" / label
        seeds[label] = {"training_gpu_lock_seconds": x2_hold_seconds(f"a33_x2_{label}_train_link*.log")}
        if (adapter := folder / "adapter.json").is_file():
            inputs.extend(read(adapter))
        for split in items:
            path = folder / split / "a25_summary.json"
            if path.is_file():
                row = read(path)
                inputs.append(source(path))
                seeds[label].update({"update": row["checkpoint"]["step"], split: {**row, **task_metrics(row)}})
    for split, plan_boot in boot.items():
        s = {key: row["em"] for key, row in seeds["S"][split]["tasks"].items()}
        comparisons[split] = {label: paired(plan_boot, s, {key: row["em"] for key, row in runs[split]["tasks"].items()})
                              for label, runs in seeds.items() if split in runs}
        for arm, labels in (("S", ("S", "S-s2", "S-s3")),
                            ("BL-CCPO", ("BL-CCPO", "BL-CCPO-s2", "BL-CCPO-s3")),
                            ("BL-SHARP", ("BL-SHARP", "BL-SHARP-s2", "BL-SHARP-s3"))):
            if all(split in seeds[label] for label in labels):
                means.setdefault(arm, {})[split] = {
                    key: {stat: mean(seeds[label][split]["tasks"][key][stat] for label in labels)
                          for stat in ("em", "f1")} for key in plan_boot.problems}
    for arm in ("BL-CCPO", "BL-SHARP"):
        if all("H300" in means.get(label, {}) for label in ("S", arm)):
            a, b = ({key: row["em"] for key, row in means[label]["H300"].items()} for label in ("S", arm))
            contrasts[arm] = paired(boot["H300"], a, b)
    held = {label: runs["H300"] for label, runs in seeds.items() if "H300" in runs and label != "S-s2"}
    timings = evaluate_e1(read(MANIFEST), held)["s_task_time_over_other"]
    holds = list(gpu_holds(ROOT / "logs", "a33_x2_*_link*.log"))
    inputs.extend(source(path) for path, _, _ in holds)
    return {"seeds": seeds, "means": means, "comparisons": comparisons, "contrasts": contrasts, "timings": timings,
            "gpu_lock_seconds": x2_hold_seconds("a33_x2_*_link*.log"), "predictions": x2_predictions(seeds, contrasts),
            "complete": all(set(items) <= seeds[label].keys() for label in X2_SEEDS),
            "inputs": inputs, "scripts": [source(Path(__file__)), source(ROOT / "code/swarm/ours_a33.py"),
                                          source(ROOT / "code/swarm/ours_a25_eval.py"),
                                          source(ROOT / "code/swarm/ours_a25_report.py")]}


def render_x2(data):
    lines = ["### X2. Three seeds for S, CCPO and SHARP", "",
             f'New training and evaluation used {data["gpu_lock_seconds"] / 3600:.3f} GPU-lock hours. '
             "The pooled means include the original S, CCPO and SHARP runs and the saved A25 S-s2 run. "
             "The five new adapters use fresh engines under the E1 protocol. Each paired interval uses "
             "10,000 resamples of questions with seed 20261207. The pooled intervals average over seeds within each question.", "",
             "| Checkpoint | Train GPU-h | Split | Questions | EM | F1 | S u8 minus row EM [95% CI] | Exact woken share | Mean s | Median s | TTFT ms | ms/step | S time / row time | Probe-normalized | Cut | Unparsable |",
             "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]

    def interval(row):
        return f'{row["mean"]:+.3f} [{row["ci95"][0]:+.3f}, {row["ci95"][1]:+.3f}]'

    for label in X2_SEEDS:
        runs = data["seeds"][label]
        for split in ("dev50", "H300"):
            if split not in runs:
                continue
            row = runs[split]
            timing = data["timings"].get(label, {}) if split == "H300" else {}
            measures = [len(row["tasks"]), fmt(row["em"]), fmt(row["f1"]), interval(data["comparisons"][split][label]),
                        fmt(row["woken_holder_exact_share"]), fmt(row["mean_seconds"]), fmt(row["median_seconds"]),
                        f'{row["mean_first_batch_ttft"] * 1000:.1f}', f'{row["median_first_batch_seconds_per_step"] * 1000:.1f}',
                        fmt(timing.get("raw")), fmt(timing.get("probe_normalized")), fmt(row["cut_share"]),
                        fmt(row["unparsable_share"])]
            step = runs["update"]
            checkpoint = f"{label} (after {step} {'update' if step == 1 else 'updates'})"
            train_hours = runs["training_gpu_lock_seconds"] / 3600
            lines.append(f"| {checkpoint} | {train_hours:.3f} | {split} | " + " | ".join(map(str, measures)) + " |")
    lines.extend(["", "| Method | Split | Seed 1 EM | Seed 2 EM | Seed 3 EM | Mean EM | Mean F1 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm, splits in data["means"].items():
        for split, tasks in splits.items():
            ems = [data["seeds"][label][split]["em"] for label in (arm, f"{arm}-s2", f"{arm}-s3")]
            fields = [*ems, *(mean(row[metric] for row in tasks.values()) for metric in ("em", "f1"))]
            lines.append(f"| {arm} | {split} | " + " | ".join(map(fmt, fields)) + " |")
    lines.append("")
    for arm, row in data["contrasts"].items():
        lines.append(f"- H300, S minus {arm} over three seeds: {interval(row)}.")
    for number in ("Z5", "Z6", "Z7", "Z8"):
        value = data["predictions"].get(number)
        lines.append(f'- {number} {"pending" if value is None else "met" if value else "missed"}.')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?", choices=("X1", "X2"), default="X1")
    part = parser.parse_args().part
    data = gather() if part == "X1" else gather_x2()
    write_json(OUT / part / "summary.json", data)
    machine = ROOT / "results/report_data.json"
    previous = read(machine)
    previous["train_a13"].setdefault("amendment_33", {})[part] = data
    write_json(machine, previous)
    report = ROOT / "TRAIN_A13_REPORT.md"
    before, section, after = report.read_text().partition(f"\n{HEADER}\n")
    x1, x2, x2_after = after.partition("\n### X2.")
    if part == "X1":
        x1 = render(data)
        x2_after = x2 + x2_after
    else:
        if not section:
            raise ValueError("X1 report is missing")
        x2_after = "\n" + render_x2(data)
    report.write_text(f"{before.rstrip()}\n\n{HEADER}\n\n{x1.strip()}\n{x2_after}")


if __name__ == "__main__":
    guarded(main)
