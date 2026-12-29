"""Report Amendment 34 readouts, paired seed means, and registered predictions."""

from pathlib import Path
from statistics import mean

from . import ours_a34 as a34, ours_a34_audit as audit
from .information import Bootstrap
from .ours_a13_report import D1_HEADER, d1_row, interval
from .ours_a24_report import check, status
from .ours_a25_report import paired
from .ours_a25_training_report import held_aliases, readout
from .ours_v3 import read, source
from .ours_v4_report import fmt
from .ours_v4_stage_a import ANNOTATION, annotations
from .runtime import ROOT, guarded, write_json

SEED = 20261207
CARD_ONLY = tuple(label for label, (arm, _) in a34.ARMS.items() if arm == "F-CS")
GROUP = ("F-GS", "F-GS-s2", "F-GS-s3")
ONE_WAVE = tuple(label for label, (arm, _) in a34.ARMS.items() if arm == "W1-S")
CONE = a34.REFERENCES[:3]
PAIRS = {"Cone − card-only": (CARD_ONLY, "full"), "Cone − group": (GROUP, "full"),
         "Cone full − one-wave": (ONE_WAVE, "wave1")}


def evaluate_cells(items):
    gold = dict(annotations({item.id for tasks in items.values() for item in tasks}))
    cells, inputs = {}, [source(ANNOTATION)]
    for split, tasks in items.items():
        aliases = held_aliases(tasks, gold)
        cells[split] = {}
        for label in (*a34.REFERENCES, *a34.ARMS):
            for mode in ("full", "wave1"):
                if label in a34.REFERENCES:
                    if mode != "full":
                        continue
                    folder = a34.saved_full(label, split)
                else:
                    folder = a34.OUT / "evaluation" / label / mode / split
                    if not (folder / "a25_summary.json").is_file():
                        continue
                    inputs.append(source(folder / "a25_summary.json"))
                cell = readout(folder, tasks, gold, aliases)
                rows = [read(ROOT / entry["path"]) for entry in cell["summary"]["inputs"]]
                cell["bridge"] = a34.bridge_counts(rows, tasks, gold)
                if mode == "wave1":
                    cell["woken_exact_share"] = None
                inputs.extend([cell["source"], *cell["summary"]["inputs"]])
                cells[split].setdefault(label, {})[mode] = cell
    return cells, inputs


def seed_mean(cells, labels, mode, statistic):
    rows = [cells.get(label, {}).get(mode) for label in labels]
    if any(row is None for row in rows):
        return None
    values = [statistic(row) for row in rows]
    return mean(values) if all(value is not None for value in values) else None


def pooled(cells, items):
    result = {}
    for split, rows in cells.items():
        boot = Bootstrap.create([item.id for item in items[split]], seed=SEED)
        cone = {key: seed_mean(rows, CONE, "full", lambda row: row["tasks"][key]["em"]) for key in boot.problems}
        result[split] = {}
        for title, (labels, mode) in PAIRS.items():
            other = {key: seed_mean(rows, labels, mode, lambda row: row["tasks"][key]["em"]) for key in boot.problems}
            if None not in other.values():
                result[split][title] = paired(boot, cone, other)
    return result


def predictions(cells, pairs, rerun):
    def em(row):
        return row["summary"]["accuracy"]["em"]["mean"]

    def woken(row):
        return row["woken_exact_share"]

    def bridge(row):
        return row["bridge"]["share"]

    def gap(labels, fn):
        first = seed_mean(cells, CONE, "full", fn)
        second = seed_mean(cells, labels, "full", fn)
        return first - second if first is not None and second is not None else None

    pair = {key: value.get("mean") for key, value in pairs.items()}
    group = [cells.get(label, {}).get("full") for label in GROUP[1:]]
    uniform = rerun.get("metrics", {}).get("uniform", {})
    duplicates = rerun.get("metrics", {}).get("duplicate_re_admitted", {})
    return {
        "Y1": {"Card-only mean EM": check(seed_mean(cells, CARD_ONLY, "full", em), .37, .43)},
        "Y2": {"Cone − card-only EM": check(pair.get("Cone − card-only"), -.02, .05)},
        "Y3": {"Cone − card-only bridge exact share": check(gap(CARD_ONLY, bridge), .05)},
        "Y4": {"Cone − card-only woken exact share": check(gap(CARD_ONLY, woken), -.08, .08)},
        "Y5": {measure: value for label, row in zip(GROUP[1:], group, strict=True) for measure, value in (
            (f"{label} EM", check(em(row) if row else None, .33, .41)),
            (f"{label} woken exact share", check(woken(row) if row else None, upper=.20)))},
        "Y6": {"Cone − group EM": check(pair.get("Cone − group"), .03),
               "Interval lower endpoint": check(pairs.get("Cone − group", {}).get("ci95", [None])[0], lower=1e-15)},
        "Y7": {"One-wave EM": check(seed_mean(cells, ONE_WAVE, "wave1", em), .35, .42)},
        "Y8": {"Cone full − one-wave EM": check(pair.get("Cone full − one-wave"), -.02, .06)},
        "Y9": {"One-wave full woken exact share": check(seed_mean(cells, ONE_WAVE, "full", woken), upper=.15)},
        "Y10": {"Uniform sign agreement": check(uniform.get("sign_agreement"), .85),
                "Uniform Spearman": check(uniform.get("spearman"), .70)},
        "Y11": {"Gradient cosine": check(rerun.get("gradient", {}).get("cosine"), .80)},
        "Y12": {"Duplicate-class sign agreement": check(duplicates.get("sign_agreement"), upper=.75)},
    }


def gather():
    sample = a34.freeze_sample()
    items = a34.splits()
    cells, inputs = evaluate_cells(items)
    pairs = pooled(cells, items)
    audit_path = audit.OUT / "summary.json"
    rerun = read(audit_path) if audit_path.is_file() else {}
    if rerun:
        inputs.append(source(audit_path))
    runs = {}
    for label in a34.ARMS:
        step = a34.update(label)
        folder = a34.OUT / "training" / label
        updates = [read(folder / f"update_{i}/summary.json") for i in range(1, step + 1)]
        runs[label] = {"update": step, "steps": sum(len(row["optimizer_steps"]) for row in updates),
                       "train_gpu_lock_seconds": a34.a25.hold_seconds(f"a34_{label}_train_link*.log"),
                       "advantages": [row["credit"]["advantages"] for row in updates]}
    return {"evaluations": cells, "seed_pooled_em": pairs, "training": runs,
            "audit": rerun, "sample": {"source": source(a34.SAMPLE), "drawn": sample["drawn"],
                                       "available": sample["available"], "unique": len(sample["cards"])},
            "predictions": predictions(cells["H300"], pairs["H300"], rerun),
            "no_wake_check": a34.check_no_wake()["identical_deletions"], "bootstrap_seed": SEED,
            "gpu_lock_seconds": a34.a25.hold_seconds("a34_*_link*.log"),
            "bootstrap_draws": 10_000, "inputs": [source(a34.REGISTRATION),
                                               source(a34.OUT / "no_wake_check.json"), *inputs],
            "scripts": [source(Path(__file__)), source(Path(a34.__file__)), source(Path(audit.__file__))]}


def render(result):
    sample = result["sample"]
    lines = ["## Amendment 34", "",
             f'{result["gpu_lock_seconds"]:,} of {a34.TOTAL_CAP:,} GPU-lock seconds charged.', "",
             "### Parts 1 and 2. Card-only, group, and one-wave training", "",
             f'For all {result["no_wake_check"]:,} saved S cards that woke no reader, '
             'card-only and cone deletion produced identical boards and therefore the same credit.', "", *D1_HEADER]
    rows = [(f'{label} u{result["training"].get(label, {}).get("update", 8)} {split} {mode}', row)
            for split, cells in result["evaluations"].items() for label, modes in cells.items()
            for mode, row in modes.items()]
    lines.extend(d1_row(label, row["summary"]) for label, row in rows)
    lines += ["", "| Readout | Bridge-holder exact count | Bridge-holder outputs | Bridge-holder exact share | Woken-holder exact share |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, row in rows:
        bridge = row["bridge"]
        lines.append(f'| {label} | {bridge["exact"]} | {bridge["holders"]} | {fmt(bridge["share"])} | '
                     f'{fmt(row["woken_exact_share"])} |')
    lines += ["", "| Arm | Updates | Optimizer steps | Training GPU-lock s |", "| --- | ---: | ---: | ---: |"]
    for label, row in result["training"].items():
        if row["update"]:
            lines.append(f'| {label} | {row["update"]} | {row["steps"]} | {row["train_gpu_lock_seconds"]:,} |')
    lines += ["", "The paired intervals average EM across seeds within each question, then resample questions "
              "10,000 times using seed 20261207.", "", "| Split | Comparison | EM difference [95% CI] |",
              "| --- | --- | ---: |"]
    for split, pairs in result["seed_pooled_em"].items():
        lines.extend(f"| {split} | {label} | {interval(value)} |" for label, value in pairs.items())
    lines += ["", "### Part 3. Sampled rerun audit", "",
              f'The frozen sample contains {sample["unique"]} distinct cards. Its SHA-256 is '
              f'`{sample["source"]["sha256"]}`. Class (c) uses A25 E0’s changed recorded MORE prompt.', "",
              "Signed differences subtract rerun credit from rescore credit.", "",
              "| Sample | Eligible | Drawn | Nonzero rerun | Sign agreement | Spearman | Mean absolute difference | Mean signed difference | Mean rerun SD |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    group_names = ("Uniform", "(a) Duplicate re-admitted", "(b) Multiple wake values", "(c) MORE prompt changed")
    for key, label in zip(sample["drawn"], group_names, strict=True):
        row = result["audit"].get("metrics", {}).get(key, {})
        values = [fmt(row.get(field)) for field in ("sign_agreement", "spearman", "mean_absolute_difference",
                                                    "mean_signed_difference", "mean_rerun_sd")]
        lines.append(f'| {label} | {sample["available"][key]} | {sample["drawn"][key]} | '
                     f'{row.get("nonzero_rerun", "—")} | ' + " | ".join(values) + " |")
    if gradient := result["audit"].get("gradient"):
        lines += ["", f'Across the {gradient["cards"]} uniform cards, the LoRA gradient cosine was '
                  f'{fmt(gradient["cosine"])} and the rescore/rerun norm ratio was {fmt(gradient["norm_ratio"])}. '
                  f'The action likelihood sums over the possible stop tokens for '
                  f'{gradient["terminal_tokens_marginalized"]} saved actions whose stop token ID was omitted.']
    lines += ["", "| Prediction | Observed | Result |", "| --- | --- | --- |"]
    for name, measures in result["predictions"].items():
        value = status([row["passed"] for row in measures.values()])
        observed = ", ".join(f'{label} {fmt(row["observed"])}' for label, row in measures.items())
        lines.append(f'| {name} | {observed} | {"n/a" if value is None else "met" if value else "missed"} |')
    return "\n".join(lines) + "\n"


def main():
    result = gather()
    write_json(a34.OUT / "summary.json", result)
    machine = ROOT / "results/report_data.json"
    write_json(machine, {**read(machine), "amendment_34": result})
    report = ROOT / "TRAIN_A13_REPORT.md"
    before, _, after = report.read_text().partition("\n## Amendment 34\n")
    following = after.find("\n## ")
    report.write_text(before.rstrip() + "\n\n" + render(result) + (after[following:] if following >= 0 else ""))


if __name__ == "__main__":
    guarded(main)
