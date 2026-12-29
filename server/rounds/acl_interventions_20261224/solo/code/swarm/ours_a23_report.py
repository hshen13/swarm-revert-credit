"""Report the registered coupling and distraction predictions."""

from collections import defaultdict
from statistics import mean

import numpy as np

from .ours_a21_report import decision
from .ours_a21_response import CONTRASTS, OUT as A21_B, cell_path
from .ours_a23 import AMENDMENT, CAP, OUT, READOUTS, SAMPLE_SEEDS, VARIANTS
from .ours_v4_report import clustered, fmt, interval
from .runtime import ROOT
from .smoke_budget import gpu_holds

VARIANT_NAMES = {"full": "Full", "gold_only": "Gold hops only", "half_removed": "Random half removed"}


def board_measures(rows, bootstrap):
    def statistic(pairs):
        values = defaultdict(list)
        for problem, value in pairs:
            values[problem].append(value)
        return clustered(values, bootstrap)

    measures = {}
    for variant in VARIANTS:
        values = [(row["problem"], row["variants"][variant]) for row in rows]
        calls = [call for _, v in values for call in v["calls"]]
        measures[variant] = {
            "em": statistic((problem, mean(call["em"] for call in v["calls"])) for problem, v in values),
            "s_sync": statistic((problem, v["s_sync"]) for problem, v in values),
            "cards_removed": sum(len(v["removed"]) for _, v in values),
            "cap_cut": sum(call["finish"] == "length" for call in calls) / len(calls),
            "unparsable": sum(call["answer"] is None for call in calls) / len(calls),
            "distinct_outputs": mean(v["distinct_outputs"] for _, v in values),
            "scoring_paths": sorted({v["score_path"] for _, v in values}),
        }
    differences = defaultdict(list)
    for row in rows:
        full, gold = (row["variants"][name] for name in ("full", "gold_only"))
        delta_em = mean(call["em"] for call in gold["calls"]) - mean(call["em"] for call in full["calls"])
        delta_sync = gold["s_sync"] - full["s_sync"]
        differences[row["problem"]].append((delta_em, delta_sync, len(gold["removed"])))
    paired = statistic((problem, em) for problem, entries in differences.items() for em, _, _ in entries)
    blocks = np.array([np.asarray(differences[p]).sum(axis=0) if p in differences else (0., 0., 0.)
                       for p in bootstrap.problems])
    totals = blocks.sum(axis=0)
    drawn = blocks[bootstrap.draws].sum(axis=1)
    drawn = drawn[drawn[:, 2] > 0]
    per_card = {
        name: {"mean": float(totals[i] / totals[2]),
               "ci95": np.quantile(drawn[:, i] / drawn[:, 2], [0.025, 0.975]).tolist()} if totals[2] else None
        for i, name in enumerate(("em", "s_sync"))
    }
    return {"boards": len(rows), "saved_nonfinal": sum(not row["saved_answerer_final"] for row in rows),
            "variants": measures, "gold_only_minus_full_em": paired, "effect_per_card": per_card}


def predictions(coupling, distraction):
    results = dict.fromkeys(("K-a", "K-b", "K-c", "D-a", "D-b", "D-c", "D-d", "D-e"))

    def record(identifier, observed, passed):
        results[identifier] = {"observed": observed, "passed": bool(passed)}

    if first := coupling.get("K1"):
        p1, p2 = (first[f"P{i} VALUE − NONE"]["mean"] for i in (1, 2))
        record("K-a", p2, p2 >= 0.58)
        record("K-b", p1, 1.56 <= p1 <= 2.36)
    if second := coupling.get("K2"):
        p1, p2 = (second[f"P{i} VALUE − NONE"]["mean"] for i in (1, 2))
        record("K-c", [p1, p2], max(abs(p1), abs(p2)) <= 0.35)
    if s4 := distraction.get("S u4"):
        delta4 = s4["gold_only_minus_full_em"]["mean"]
        record("D-b", delta4, delta4 >= 0.08)
        if s8 := distraction.get("S u8"):
            delta8 = s8["gold_only_minus_full_em"]["mean"]
            record("D-c", [delta8, delta4], delta8 < delta4)
    if pooled := distraction.get("Pooled"):
        delta = pooled["gold_only_minus_full_em"]["mean"]
        record("D-a", delta, delta >= 0.04)
        full, gold, half = (pooled["variants"][name]["em"]["mean"] for name in VARIANTS)
        record("D-d", [full, half, gold], min(full, gold) <= half <= max(full, gold))
        em, sync = (pooled["effect_per_card"][name] for name in ("em", "s_sync"))
        if em and sync:
            record("D-e", [sync["mean"], em["mean"]], 0 < sync["mean"] <= 0.5 * em["mean"])
    return results


def gather(load, record, bootstrap):
    record(AMENDMENT)
    fixed = load(cell_path("E5", 8))
    probes = load(A21_B / "probes.json")["probes"]
    coupling, mask_counts = {}, {}
    for label, row in (("Full E5", fixed), *((cell, load(OUT / f"{cell}.json")) for cell in ("K1", "K2"))):
        if not row:
            continue
        if label != "Full E5":
            mask_counts[label] = [row["credited_outputs"], row["all_e5_nonzero"]]
        coupling[label] = {}
        for name, (kind, yes, no, _) in CONTRASTS.items():
            values = defaultdict(list)
            for probe, change in zip(probes, row["probe_changes"], strict=True):
                if probe["type"] == kind:
                    values[probe["problem"]].append(change[yes] - (change[no] if no else 0.))
            row_stats = row["contrasts"][name]
            coupling[label][name] = {**row_stats, "ci95": clustered(values, bootstrap)["ci95"]}

    all_boards, distraction, per_board = [], {}, {}
    for key, label, _, _, _ in READOUTS:
        if saved := load(OUT / "D" / key / "summary.json"):
            boards = saved["rows"]
            distraction[label] = board_measures(boards, bootstrap)
            per_board[label] = {
                row["problem"]: {variant: {"em": mean(call["em"] for call in data["calls"]),
                                           "s_sync": data["s_sync"], "removed": data["removed"]}
                                 for variant, data in row["variants"].items()}
                for row in boards
            }
            all_boards.extend(boards)
    if len(distraction) == len(READOUTS):
        distraction["Pooled"] = board_measures(all_boards, bootstrap)

    lock_seconds = dict.fromkeys(("K1", "K2", "D"), 0)
    for cell in lock_seconds:
        for logfile, start, stop in gpu_holds(ROOT / "logs", f"a23_{cell}_link*.log"):
            record(logfile)
            lock_seconds[cell] += int((stop - start).total_seconds()) + 1
    return {"coupling": coupling, "mask_counts": mask_counts, "distraction": distraction, "per_board": per_board,
            "lock_seconds": lock_seconds, "predictions": predictions(coupling, distraction),
            "cap_seconds": CAP, "seeds": list(SAMPLE_SEEDS)}


def render(result):
    names = ("P1 VALUE − NONE", "P2 VALUE − NONE", "P3 exact − sentence",
             "P3 exact − echo", "P3 exact − NONE", "P4 gold")
    lines = ["", "## Amendment 23", "", "### Coupling", "",
             "All cells use the same 64-rollout batch and eight optimizer steps. "
             "Entries are mean changes in log probability with paired 95% bootstrap intervals over problems.", "",
             "| Credit | " + " | ".join(names) + " |",
             "| --- |" + " ---: |" * len(names)]
    for label, contrasts in result["coupling"].items():
        lines.append("| " + " | ".join([label, *(interval(contrasts[name]) for name in names)]) + " |")
    lines.append("")
    for label, (kept, all_nonzero) in result["mask_counts"].items():
        lines.append(f"{label} retained {kept}/{all_nonzero} nonzero E5 credits.")

    if result["distraction"]:
        lines += ["", "### Distraction", "",
                  "Each board variant uses the readout's adapter and eight answerer draws with seeds 0–7. "
                  "The full board and both deletions use the I8⁗ final-answer instruction. "
                  "The random half uses a task-keyed seed and removes the floor of half the non-hop cards. "
                  "Paired 95% bootstrap intervals cluster by problem, including across readouts.", "",
                  "| Readout | Boards | Rebuild | Cards removed | Sampled EM | s_sync | Cut | Unparsable | Mean distinct outputs / 8 |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, data in result["distraction"].items():
            for variant, values in data["variants"].items():
                lines.append(f'| {label} | {data["boards"]} | {VARIANT_NAMES[variant]} | {values["cards_removed"]} | '
                             f'{interval(values["em"])} | {interval(values["s_sync"])} | '
                             f'{values["cap_cut"]:.1%} | {values["unparsable"]:.1%} | '
                             f'{values["distinct_outputs"]:.2f} |')
        lines.extend(["", "| Readout | Gold-only minus full EM | EM effect per card | s_sync effect per card | "
                      "Saved calls allowing MORE | s_sync path |",
                      "| --- | ---: | ---: | ---: | ---: | --- |"])
        for label, data in result["distraction"].items():
            methods = sorted({path for v in data["variants"].values() for path in v["scoring_paths"]})
            lines.append(f'| {label} | {interval(data["gold_only_minus_full_em"])} | '
                         f'{interval(data["effect_per_card"]["em"])} | {interval(data["effect_per_card"]["s_sync"])} | '
                         f'{data["saved_nonfinal"]} | {", ".join(methods)} |')

    lines += ["", "| Prediction | Outcome | Observed |", "| --- | --- | --- |"]
    for name, row in result["predictions"].items():
        observed = row["observed"] if row else None
        value = ", ".join(fmt(v) for v in observed) if isinstance(observed, list) else fmt(observed)
        lines.append(f'| {name} | {decision(row["passed"] if row else None)} | {value} |')
    wall = result["lock_seconds"]
    lines += ["", f'GPU-lock seconds were {wall["K1"]} for K1 and {wall["K2"]} for K2 '
              f'({wall["K1"] + wall["K2"]}/{result["cap_seconds"]} combined), '
              f'and {wall["D"]}/{result["cap_seconds"]} for D.']
    return lines
