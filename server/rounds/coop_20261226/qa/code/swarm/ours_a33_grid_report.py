"""Readouts for the Amendment 33 HotpotQA and Qwen3.8 runs."""

import argparse
from collections import Counter
from statistics import mean

from .information import Bootstrap
from . import ours_a19_train as a19, ours_a25_eval as e1
from .ours_a13 import row_file
from .ours_a25_cpu import MANIFEST
from .ours_a25_report import evaluate_e1, fmt, paired, task_metrics
from .ours_a25_train import hold_seconds
from .ours_a27_data import HOTPOT_PLAN
from .ours_a33 import AMENDMENT, SEED, X3, X3_ARMS, X3_EVALUATIONS, X4
from .ours_v3 import read, source
from .prepare_data import HOTPOT_CACHE
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .smoke_budget import gpu_holds
from .tasks import load_problems

BENCHMARK = a19.stage_d.HOTPOT
KINDS = ("bridge", "comparison")
HEADING = "\n## Amendment 33 X3 · HotpotQA on Qwen3.5-9B\n"
X4_HEADING = "\n## Amendment 33 X4 · MuSiQue on Qwen3.8-27B\n"


def hotpot_labels(items):
    from pyarrow.parquet import ParquetFile

    by_id = {item.id: item for item in items}
    files = sorted(HOTPOT_CACHE.glob("train-*.parquet"))
    files.extend(sorted(HOTPOT_CACHE.glob("validation-*.parquet")))
    kinds = {}
    for path in files:
        for batch in ParquetFile(path).iter_batches(columns=["id", "type"]):
            kinds.update({f"hotpot:{row['id']}": row["type"] for row in batch.to_pylist() if f"hotpot:{row['id']}" in by_id})
    titles = {item.id: {item.evidence[index].partition("\n")[0] for index in item.supporting}
              for split in {item.split for item in items} for item in load_problems(BENCHMARK, split)
              if item.id in by_id}
    assert kinds.keys() == titles.keys() == by_id.keys() and set(kinds.values()) <= set(KINDS)
    return kinds, titles


def holder_exact(row, item, supporting_titles):
    hands = item.policy_input().policy_evidence_indices(row["share_count"])
    holders = {slot for slot, hand in enumerate(hands) if any(
        item.evidence[index].partition("\n")[0] in supporting_titles for index in hand)}
    aliases = {qa_normalize(answer) for answer in item.answers} - {""}
    exact = total = 0
    for wave in row["waves"][1:]:
        for write in wave["readers"]:
            if write["reader"] not in holders or not write.get("triggers"):
                continue
            total += 1
            prefix, _, value = write["call"]["text"].strip().partition(":")
            exact += prefix.upper() == "VALUE" and qa_normalize(value) in aliases
    return exact, total


def split_metrics(folder, split, items, kinds, titles):
    path = folder / split / "a25_summary.json"
    data = read(path)
    tasks = data["tasks"]
    wave1 = folder / f"{split}_wave1/a25_summary.json"
    adapter = folder / "adapter.json"
    exact, total = Counter(), Counter()
    for item in items:
        if item.id not in tasks:
            continue
        if wave1.is_file():
            counts = holder_exact(read(row_file(folder / split, item)), item, titles[item.id])
            for kind in ("all", kinds[item.id]):
                exact[kind] += counts[0]
                total[kind] += counts[1]
    groups = {}
    for kind in ("all", *KINDS):
        selected = [row for item, row in tasks.items() if kind == "all" or kinds[item] == kind]
        groups[kind] = {"n": len(selected), "em": mean(row["em"] for row in selected) if selected else None,
                        "f1": mean(row["f1"] for row in selected) if selected else None,
                        "exact": exact[kind], "woken": total[kind],
                        "exact_share": exact[kind] / total[kind] if total[kind] else None}
    return {**task_metrics(data), "woken_holder_exact_share": groups["all"]["exact_share"],
            "tasks": tasks, "groups": groups, "checkpoint": data["checkpoint"],
            "mean_seconds": data["mean_seconds"],
            "completion_tokens_per_task": mean(row["completion_tokens"] for row in tasks.values()),
            "wave1_em": mean(row["em"] for row in read(wave1)["tasks"].values()) if wave1.is_file() else None,
            "inputs": [source(path), *([source(wave1)] if wave1.is_file() else []),
                       *(read(adapter) if adapter.is_file() else [])]}


def predictions(rows):
    def em(label):
        return rows[label]["H300"]["em"]

    change = rows["S"]["H300"]["paired_em"][e1.BASE]
    exact = {label: rows[label]["H300"]["groups"]["bridge"]["exact_share"] for label in X3_ARMS}
    return {
        "Z9": change["mean"] >= 0.04 and change["ci95"][0] > 0,
        "Z10": all(em("S") >= em(label) for label in X3_ARMS),
        "Z11": (exact["S"] >= 2 * max(exact[label] for label in X3_ARMS if label != "S")
                if None not in exact.values() else None),
        "Z12": em(e1.BASE) < em("default-thinking"),
    }


def gather():
    cohorts = {"dev50": a19.stage_d.problems(BENCHMARK), "H300": a19.stage_d.heldout_problems(BENCHMARK)}
    kinds, titles = hotpot_labels([item for items in cohorts.values() for item in items])
    rows = {label: {split: split_metrics(X3 / "evaluation" / label, split, items, kinds, titles)
                    for split, items in cohorts.items()} for label in X3_EVALUATIONS}
    for split, items in cohorts.items():
        bootstraps = {len(items): Bootstrap.create((item.id for item in items), seed=SEED)}
        if split == "H300":
            bootstraps[100] = Bootstrap.create((item.id for item in items[:100]), seed=SEED)
        for entry in rows.values():
            result = entry[split]
            tasks = result["tasks"]
            bootstrap = bootstraps[len(tasks)]
            result["paired_em"] = {reference: paired(bootstrap, {key: row["em"] for key, row in tasks.items()},
                                                     {key: row["em"] for key, row in rows[reference][split]["tasks"].items()})
                                   for reference in (e1.BASE, "BL-CCPO")}
    holds = list(gpu_holds(ROOT / "logs", "a33_x3_*_link*.log"))
    return {"rows": rows, "predictions": predictions(rows), "inputs": [source(AMENDMENT), source(HOTPOT_PLAN),
             source(ROOT / "data/hotpot/manifest.json"), *(source(log) for log, _, _ in holds)],
            "scripts": [source(ROOT / "code/swarm" / name) for name in
                        ("ours_a33.py", "ours_a33_grid_report.py", "ours_a25_eval.py", "ours_a25_report.py")],
            "gpu_lock_seconds": sum(int((end - start).total_seconds()) + 1 for _, start, end in holds), "bootstrap_seed": SEED,
            "bootstrap_resamples": 10_000}


def render(result):
    def number(value):
        return f"{value:.3f}" if value is not None else "—"

    def difference(cell):
        lo, hi = cell["ci95"]
        return f"{cell['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lines = [HEADING, f"GPU lock time was {result['gpu_lock_seconds'] / 3600:.3f} hours. "
             "All training rollouts started with an empty board. HotpotQA uses the Qwen3.5-9B Table 1 settings. "
             "The long-thinking H300 row covers its first 100 questions. Paired comparisons use its matched subset.", "",
             "| Checkpoint | dev50 EM / F1 | H300 EM / F1 | H300 ΔEM vs untrained | H300 ΔEM vs CCPO | H300 mean s | H300 tokens/task | H300 wave-1 EM |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, splits in result["rows"].items():
        dev, held = splits["dev50"], splits["H300"]
        step = held["checkpoint"]["step"]
        name = f"{label} u{step}" if step else label
        lines.append(f"| {name} | {dev['em']:.3f} / {dev['f1']:.3f} | {held['em']:.3f} / {held['f1']:.3f} | "
                     f"{difference(held['paired_em'][e1.BASE])} | {difference(held['paired_em']['BL-CCPO'])} | "
                     f"{held['mean_seconds']:.3f} | {held['completion_tokens_per_task']:.1f} | {number(held['wave1_em'])} |")
    lines += ["", "Results by question type. A woken holder is a triggered reader with a supporting-fact title in its "
              "hand. An exact output is a `VALUE` matching the normalized final answer.", "",
              "| Checkpoint | Split | Bridge EM / F1 | Bridge exact / woken | Comparison EM / F1 | Comparison exact / woken |",
              "|---|---|---:|---:|---:|---:|"]
    for label, splits in result["rows"].items():
        for split, metrics in splits.items():
            cells = []
            for kind in KINDS:
                row = metrics["groups"][kind]
                cells.extend((f"{number(row['em'])} / {number(row['f1'])} (n={row['n']})",
                              f"{row['exact']}/{row['woken']} ({number(row['exact_share'])})" if row["woken"] else "—"))
            lines.append(f"| {label} | {split} | " + " | ".join(cells) + " |")
    lines.append("")
    held = {label: splits["H300"] for label, splits in result["rows"].items()}
    ours = held["S"]
    top_baseline = max((label for label in X3_ARMS if label != "S"), key=lambda label: held[label]["em"])
    exact = {label: held[label]["groups"]["bridge"]["exact_share"] for label in X3_ARMS}
    best_bridge_share = max((share for label, share in exact.items() if label != "S" and share is not None),
                            default=None)
    observations = {
        "Z9": f"Paired S minus untrained EM was {difference(ours['paired_em'][e1.BASE])}.",
        "Z10": f"S scored {ours['em']:.3f} EM. {top_baseline} led the baselines at {held[top_baseline]['em']:.3f}.",
        "Z11": f"Bridge exact woken shares were {number(exact['S'])} for S and "
               f"{number(best_bridge_share)} for the strongest baseline.",
        "Z12": f"Untrained swarm EM was {held[e1.BASE]['em']:.3f} and default-thinking EM was "
               f"{held['default-thinking']['em']:.3f}.",
    }
    for prediction, status in result["predictions"].items():
        lines.append(f"- {prediction} {'met' if status else 'missed' if status is False else 'unavailable'}. "
                     f"{observations[prediction]}")
    return "\n".join(lines) + "\n"


def x4_predictions(held, delta):
    ours, ccpo = held["S"], held["BL-CCPO"]
    exact = ours["woken_holder_exact_share"], ccpo["woken_holder_exact_share"]
    return {"Z13": delta["mean"] >= 0.04 and delta["ci95"][0] > 0,
            "Z14": ours["em"] >= ccpo["em"],
            "Z15": exact[0] >= 0.20 and exact[1] <= 0.12 if None not in exact else None}


def gather_x4():
    plan_path = X4 / "plan.json"
    plan = read(plan_path)
    inputs = [source(plan_path), source(MANIFEST)]
    rows = {"dev50": {}, "H300": {}}
    for label in plan["evaluation_order"]:
        folder = X4 / "evaluation" / label
        if (adapter := folder / "adapter.json").is_file():
            inputs.extend(read(adapter))
        for split, collection in rows.items():
            path = folder / split / "a25_summary.json"
            result = read(path)
            inputs.append(source(path))
            result.update(task_metrics(result))
            result["completion_tokens_per_task"] = mean(row["completion_tokens"] for row in result["tasks"].values())
            if (wave1 := folder / f"{split}_wave1/a25_summary.json").is_file():
                relay = folder / split / "summary.json"
                audit = read(relay)
                inputs.extend((source(wave1), source(relay)))
                result["wave1_em"] = task_metrics(read(wave1))["em"]
                result["p_last"] = audit["audit"]["last_on_board"]["share"]
                result["q_last"] = audit["audit"]["last_on_board_em"]["true"]["share"]
                result["relay_fill"] = audit["stage_d_metrics"]["relay_fill"]["share"]
            collection[label] = result
    held = evaluate_e1(read(MANIFEST), rows["H300"])
    for collection in rows.values():
        tasks = list(collection["S"]["tasks"])
        plans = {n: Bootstrap.create(tasks[:n], seed=SEED) for n in {len(row["tasks"]) for row in collection.values()}}
        em = {label: {task: row["em"] for task, row in result["tasks"].items()}
              for label, result in collection.items()}
        for label, result in collection.items():
            result["paired_em"] = {ref: paired(plans[len(em[label])], em[label], em[ref])
                                   for ref in (e1.BASE, "BL-CCPO")}
    logs = ROOT / "logs"
    training_holds = "a33_x4_*_link*.log"
    for pattern in ("a27_fit_qwen38*.log", training_holds):
        inputs.extend(source(log) for log, _, _ in gpu_holds(logs, pattern))
    return {"plan": plan, "rows": rows, "gpu_lock_seconds": hold_seconds(training_holds),
            "fit_gpu_lock_seconds": hold_seconds("a27_fit_qwen38*.log"), "inputs": inputs,
            "scripts": [source(ROOT / "code/swarm" / name) for name in
                        ("ours_a33.py", "ours_a33_x4_train.py", "ours_a33_grid_report.py", "ours_a25_eval.py")],
            "timing": held["s_task_time_over_other"],
            "predictions": x4_predictions(rows["H300"], rows["H300"]["S"]["paired_em"][e1.BASE]),
            "bootstrap_seed": SEED, "bootstrap_resamples": 10_000}


def render_x4(result):
    def difference(cell):
        lo, hi = cell["ci95"]
        return f"{cell['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    plan = result["plan"]
    settings = plan["settings"]
    lines = [X4_HEADING, f"Training and evaluation used {result['gpu_lock_seconds'] / 3600:.3f} GPU-hours. "
             f"The fit smoke used {result['fit_gpu_lock_seconds'] / 3600:.3f} GPU-hours. Its projection was "
             f"{plan['projected_seconds_per_update']:.0f} seconds per full update. Both arms used separate serving "
             f"and trainer phases, vLLM memory fraction {settings['vllm_memory_fraction']:.2f}, gradient checkpointing "
             f"and {settings['replay_microbatch_actions']} action per replay microbatch. MuSiQue uses the frozen "
             "initial boards. Evaluation uses fresh engines in the recorded seeded order. Paired 95% intervals "
             "use 10,000 question resamples. Long-thinking H300 uses its first 100 questions.", "",
             "| Order | Checkpoint | Set | EM / F1 | ΔEM vs untrained | ΔEM vs CCPO | Wave-1 EM | P(L) | q_L | Relay fill | Exact woken share | Mean / median s | Tokens/task | Cut / unparsable |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for index, label in enumerate(plan["evaluation_order"], 1):
        for split, collection in result["rows"].items():
            row = collection[label]
            step = row["checkpoint"]["step"]
            name = f"{label} u{step}" if step else label
            relay = " | ".join(fmt(row.get(key)) for key in ("wave1_em", "p_last", "q_last", "relay_fill",
                                                              "woken_holder_exact_share"))
            timing = f"{row['mean_seconds']:.3f} / {row['median_seconds']:.3f}" if row["serial_tasks"] else "—"
            lines.append(f"| {index} | {name} | {split} | {row['em']:.3f} / {row['f1']:.3f} | "
                         f"{difference(row['paired_em'][e1.BASE])} | {difference(row['paired_em']['BL-CCPO'])} | "
                         f"{relay} | {timing} | {row['completion_tokens_per_task']:.1f} | "
                         f"{row['cut_share']:.3f} / {row['unparsable_share']:.3f} |")
    lines += ["", "| H300 checkpoint | TTFT ms | ms/step | S time / row time | Probe-normalized |",
              "|---|---:|---:|---:|---:|"]
    for label, timing in result["timing"].items():
        row = result["rows"]["H300"][label]
        lines.append(f"| {label} | {1000 * row['mean_first_batch_ttft']:.1f} | "
                     f"{1000 * row['median_first_batch_seconds_per_step']:.1f} | "
                     f"{timing['raw']:.3f} | {timing['probe_normalized']:.3f} |")
    lines.append("")
    ours, ccpo = (result["rows"]["H300"][label] for label in ("S", "BL-CCPO"))
    observations = {
        "Z13": f"Paired S minus untrained EM was {difference(ours['paired_em'][e1.BASE])}.",
        "Z14": f"EM was {ours['em']:.3f} for S and {ccpo['em']:.3f} for CCPO.",
        "Z15": f"Exact woken shares were {fmt(ours['woken_holder_exact_share'])} for S and "
               f"{fmt(ccpo['woken_holder_exact_share'])} for CCPO.",
    }
    for prediction, status in result["predictions"].items():
        lines.append(f"- {prediction} {'met' if status else 'missed' if status is False else 'unavailable'}. "
                     f"{observations[prediction]}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", nargs="?", default="X3", choices=("X3", "X4"))
    part = parser.parse_args().part
    result, heading, renderer = ((gather_x4(), X4_HEADING, render_x4) if part == "X4"
                                 else (gather(), HEADING, render))
    path = ROOT / "results/report_data.json"
    report_data = read(path)
    report_data.setdefault("amendment_33", {})[part] = result
    write_json(path, report_data)
    report = ROOT / "GRID_REPORT.md"
    prior = report.read_text().replace("The training initialization for HotpotQA is pending Q44.",
                                       "Q44 starts every HotpotQA training rollout with an empty board.")
    head, _, tail = prior.partition(heading)
    _, split, remaining = tail.partition("\n## ")
    report.write_text(head.rstrip() + "\n" + renderer(result) + (split + remaining if split else ""))


if __name__ == "__main__":
    guarded(main)
