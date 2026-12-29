"""Compute and render the registered Amendment 09 smoke measurements."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import isfinite
from statistics import mean, median

import numpy as np
from scipy.optimize import nnls

from .baseline_report import interval
from .information import Bootstrap
from .ours_v3 import CELLS, OUT, PLAN, REFERENCES, read
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .smoke_budget import LOCK_EVENT, gpu_holds
from .smoke_report import hash_file, local
from .tasks import load_problems

POSITIONS = ("first", "middle", "last")
REFERENCE_NAMES = {
    "no_thinking": "no thinking", "default": "default", "long_thinking": "long thinking",
}


def gold_hops():
    """Preserve the QA label aliases and retain the annotation's hop order."""
    path = ROOT / "data/raw/musique_dev.jsonl"
    labels = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            hops = []
            for index, hop in enumerate(row["question_decomposition"]):
                answers = [hop["answer"]]
                if hop["answer"] == row["answer"]:
                    answers.extend(row["answer_aliases"])
                position = "first" if index == 0 else "last" if index == len(row["question_decomposition"]) - 1 else "middle"
                aliases = {normalized for answer in answers if (normalized := qa_normalize(answer))}
                hops.append((position, hop["paragraph_support_idx"], aliases))
            labels[f"musique:{row['id']}"] = hops
    return labels


def matches(aliases, text):
    normalized = f" {qa_normalize(text)} "
    return any(f" {alias} " in normalized for alias in aliases)


def hop_summary(entries, *, wave_histogram=False):
    result = {}
    for position in POSITIONS:
        waves = [wave for name, wave in entries if name == position]
        found = [wave for wave in waves if wave is not None]
        result[position] = {"matched": len(found), "total": len(waves), "share": len(found) / len(waves) if waves else None}
        if wave_histogram:
            result[position]["waves"] = dict(sorted(Counter(found).items()))
    return result


def v2_hops(rows, records, labels):
    entries = []
    for row in rows:
        key = row["problem"]
        hands = records[key].policy_input().policy_evidence_indices(4)
        for position, paragraph, aliases in labels[key]:
            owner, = (slot for slot, hand in enumerate(hands) if paragraph in hand)
            kept = [trial["card"] for trial in row["attempts"] if trial["kept"] and trial["position"] == owner]
            entries.append((position, 0 if any(matches(aliases, card) for card in kept) else None))
    return hop_summary(entries)


def v3_hops(rows, records, labels):
    entries, groups = [], defaultdict(list)
    for row in rows:
        key = row["problem"]
        hands = records[key].policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
        board = row["waves"][-1]["board"]
        found_waves = []
        for position, paragraph, aliases in labels[key]:
            owner, = (slot for slot, hand in enumerate(hands) if paragraph in hand)
            found = next((card["wave"] for card in board if card["reader"] == owner
                          and matches(aliases, card["answer"] + "\n" + card["quote"])), None)
            entries.append((position, found))
            found_waves.append(found)
        groups["all_hops" if all(wave is not None for wave in found_waves) else "other"].append(row["em"])
    return hop_summary(entries, wave_histogram=True), {
        group: {"items": len(values), "em": mean(values) if values else None}
        for group in ("all_hops", "other") for values in (groups[group],)
    }


def calls(wave):
    return [reader["call"] for reader in wave["readers"]] + ([wave["answerer"]] if wave["answerer"] else [])


def wave_features(wave):
    lengths = np.array([call["completion_tokens"] for call in calls(wave)])
    contexts = np.array([call["prompt_tokens"] for call in calls(wave)])
    prompt_read = sum(call["prompt_tokens"] - call["cached_prompt_tokens"] for call in calls(wave))
    # Sum live context over decode steps. This is the longest length times
    # the mean live context of the active sequences in that wave.
    return [int(max(lengths)), int(sum(contexts * lengths + lengths * (lengths + 1) // 2)), prompt_read]


def fit_timing(cells):
    data = [(wave_features(wave), max(call["sequence_end"] for call in calls(wave)) - wave["start"])
            for rows in cells for row in rows for wave in row["waves"]]
    if not data:
        return None
    features, elapsed = zip(*data)
    matrix = np.asarray(features, dtype=float)
    scales = np.maximum(np.linalg.norm(matrix, axis=0), 1)
    scaled = matrix / scales
    weights, _ = nnls(scaled, np.asarray(elapsed))
    return {"W": float(weights[0] / scales[0]), "kappa": float(weights[1] / scales[1]),
            "prefill": float(weights[2] / scales[2]), "wave_count": len(data),
            "rank": int(np.linalg.matrix_rank(scaled))}


def timing_summary(rows, fit):
    weights = np.array([fit[key] for key in ("W", "kappa", "prefill")])
    predicted, serial_zero, time_credit, lengths = [], [], [], []
    reader_path, batch_path = [], []
    for row in rows:
        predicted.append(sum(float(np.dot(wave_features(wave), weights)) for wave in row["waves"]))
        max_plus_readout, wave_max = 0, 0
        for wave in row["waves"]:
            sequences = calls(wave)
            by_sequence = [call["completion_tokens"] for call in sequences]
            longest = max(by_sequence)
            second_longest = sorted(by_sequence, reverse=True)[1] if len(sequences) > 1 else 0
            unique_longest = by_sequence.count(longest) == 1
            max_plus_readout += max((r["call"]["completion_tokens"] for r in wave["readers"]), default=0)
            max_plus_readout += wave["answerer"]["completion_tokens"] if wave["answerer"] else 0
            wave_max += longest
            for call, length in zip(sequences, by_sequence, strict=True):
                extra = length - second_longest if unique_longest and length == longest else 0
                serial_seconds = fit["W"] * extra
                serial_zero.append(serial_seconds == 0)
                time_credit.append(fit["kappa"] * (call["prompt_tokens"] * length + length * (length + 1) / 2)
                                   + serial_seconds)
                lengths.append(length)
        reader_path.append(max_plus_readout)
        batch_path.append(wave_max)
    pearson = np.corrcoef(time_credit, lengths)[0, 1] if len(set(time_credit)) > 1 and len(set(lengths)) > 1 else None
    return {
        "predicted_seconds_mean": mean(predicted), "predicted_seconds_median": median(predicted),
        "prediction_minus_observed_mean": mean(p - r["seconds"] for p, r in zip(predicted, rows, strict=True)),
        "critical_tokens_mean": mean(reader_path), "critical_tokens_median": median(reader_path),
        "batch_path_tokens_mean": mean(batch_path), "batch_path_tokens_median": median(batch_path),
        "zero_serial_share": mean(serial_zero), "zero_serial_count": sum(serial_zero), "sequences": len(lengths),
        "time_credit_pearson": float(pearson) if pearson is not None and isfinite(pearson) else None,
    }


def accuracy(rows, reference, bootstrap):
    by_id = {row["problem"]: row for row in rows}
    output = {}
    for metric in ("em", "f1"):
        values = np.array([by_id[key][metric] for key in bootstrap.problems])
        output[metric] = interval(values, bootstrap)
        if reference.keys() >= by_id.keys():
            paired = np.array([reference[key][metric] for key in bootstrap.problems])
            output[f"paired_{metric}"] = interval(values - paired, bootstrap)
    return output


def interval_between(a, b, value, axis):
    if a[axis] == b[axis]:
        return min(a[1 - axis], b[1 - axis])
    fraction = (value - a[axis]) / (b[axis] - a[axis])
    return a[1 - axis] + fraction * (b[1 - axis] - a[1 - axis])


def one_agent_curve(i7, references):
    points = sorted((ref["median_seconds"], ref["em"]["mean"]) for ref in references.values())
    measured = (i7["median_seconds"], i7["em"]["mean"])
    answer = {}
    for metric, axis in (("equal_accuracy_speed_ratio", 1), ("equal_time_em_ratio", 0)):
        value = measured[axis]
        matches = [interval_between(a, b, value, axis) for a, b in zip(points, points[1:])
                   if min(a[axis], b[axis]) <= value <= max(a[axis], b[axis])]
        nearest = min(points, key=lambda p: (abs(p[axis] - value), p[0]))
        equivalent = min(matches) if matches else nearest[1 - axis]
        numerator, denominator = (equivalent, measured[0]) if axis == 1 else (measured[1], equivalent)
        answer[metric] = {"ratio": numerator / denominator if denominator else None,
                          "outside": not matches, "nearest_point": None if matches else nearest}
    return answer


def sequence_totals(sequences):
    return {key: sum(c[key] for c in sequences) for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}


def swarm_summary(rows, records, labels, reference, fit, bootstrap):
    reader_calls = [entry for row in rows for wave in row["waves"] for entry in wave["readers"]]
    outcomes = Counter(entry["check"] for entry in reader_calls)
    posted = sum(entry["used"] and entry["check"] == "posted" for entry in reader_calls)
    reads = [call for row in rows for wave in row["waves"] for call in calls(wave)]
    reader_waves = [sum(bool(wave["readers"]) for wave in row["waves"]) for row in rows]
    early = [row["em"] for row in rows if row["parsable"] and len(row["waves"]) < 4]
    hops, hop_outcomes = v3_hops(rows, records, labels)
    return {
        **accuracy(rows, reference, bootstrap), "hop_coverage": hops, "hop_outcomes": hop_outcomes,
        "items": len(rows), "parsability": mean(row["parsable"] for row in rows),
        "early_count": len(early), "early_share": len(early) / len(rows), "early_em": mean(early) if early else None,
        "waves_mean": mean(reader_waves), "waves": dict(sorted(Counter(reader_waves).items())),
        "reader_sequences": len(reader_calls), "card_outputs": len(reader_calls) - outcomes["none"],
        "checked_cards": len(reader_calls) - outcomes["none"] - outcomes["format"],
        "posted": posted, "unused_valid": outcomes["posted"] - posted,
        "card_outcomes": dict(outcomes), "none_share": outcomes["none"] / len(reader_calls),
        "mean_seconds": mean(row["seconds"] for row in rows), "median_seconds": median(row["seconds"] for row in rows),
        "engine_mean_seconds": mean(row["engine_seconds"] for row in rows),
        "cut_share": mean(call["finish"] == "length" for call in reads),
        "sequence_tokens": sequence_totals(reads), "time_model": timing_summary(rows, fit),
    }


def reference_summary(rows, reference, bootstrap):
    timed = [row["seconds"] for row in rows if row["seconds"] is not None]
    return {**accuracy(rows, reference, bootstrap), "items": len(rows), "timed_items": len(timed),
            "mean_seconds": mean(timed), "median_seconds": median(timed),
            "parsability": mean(row["parsable"] for row in rows),
            "cut_share": mean(row["call"]["finish"] == "length" for row in rows),
            "sequence_tokens": sequence_totals([row["call"] for row in rows])}


def gather():
    sources = {}

    def recorded(path):
        sources[local(path)] = hash_file(path)
        return read(path)

    plan = recorded(PLAN)
    bootstrap = Bootstrap.create(plan["items"])
    labels = gold_hops()
    records = {item.id: item for item in load_problems("musique", "dev")}
    for name in ("data/raw/musique_dev.jsonl", "data/musique/dev.jsonl"):
        path = ROOT / name
        sources[name] = hash_file(path)
    results = {}
    for base, widths in CELLS.items():
        folder = OUT / base
        engine_path = folder / "engine.json"
        engine = recorded(engine_path) if engine_path.is_file() else None
        raw = {label: [recorded(path) for path in sorted((folder / label).glob("*.json"))]
               for label in (*REFERENCES, *(f"b{width}" for width in widths))}
        for rows in raw.values():
            assert len({row["problem"] for row in rows}) == len(rows)
            assert {row["problem"] for row in rows} <= set(plan["items"])
        counts = {key: len(rows) for key, rows in raw.items()}
        default = {row["problem"]: row for row in raw["default"]}
        refs = {label: reference_summary(raw[label], default, bootstrap)
                for label in REFERENCES if counts[label] == len(plan["items"])}
        caps = plan["reference_settings"][base]
        path = ROOT / caps["default_source"]["path"]
        old = v2_hops(recorded(path)["rows"], records, labels)
        sources[caps["cap_source"]["path"]] = caps["cap_source"]["sha256"]
        complete = {f"b{width}": raw[f"b{width}"] for width in widths if counts[f"b{width}"] == len(plan["items"])}
        fit = fit_timing(complete.values())
        swarms = {cell: swarm_summary(rows, records, labels, default, fit, bootstrap)
                  for cell, rows in complete.items()}
        if len(refs) == len(REFERENCES):
            for cell in swarms.values():
                cell["curve"] = one_agent_curve(cell, refs)
        criteria = None
        if "b16" in swarms and "default" in refs:
            cell, ref = swarms["b16"], refs["default"]
            def hop_fraction(row):
                return Fraction(row["matched"], row["total"])

            changes = {position: hop_fraction(cell["hop_coverage"][position]) - hop_fraction(old[position])
                       for position in ("middle", "last")}
            criteria = {
                "P1": all(change >= Fraction(15, 100) for change in changes.values()),
                "hop_changes": {position: float(change) for position, change in changes.items()},
                "P2": cell["em"]["mean"] >= ref["em"]["mean"],
                "P3": cell["median_seconds"] <= ref["median_seconds"],
            }
        exit_file = ROOT / f"queue/smoke_v3_{base}.exit"
        exit_code = None
        if exit_file.is_file():
            sources[local(exit_file)] = hash_file(exit_file)
            exit_code = int(exit_file.read_text())
        results[base] = {"engine": engine, "counts": counts, "refs": refs, "swarms": swarms,
                         "v2_hops": old, "fit": fit, "criteria": criteria, "reference_settings": caps,
                         "default_em_target": 1.5 * refs["default"]["em"]["mean"] if "default" in refs else None,
                         "exit_code": exit_code}
    holds = {}
    for path, start, end in gpu_holds(ROOT / "logs", "smoke_v3_*.log"):
        sources[local(path)] = hash_file(path)
        holds[path.stem] = (end - start).total_seconds()
        base = path.stem.removeprefix("smoke_v3_")
        if base in results:
            with path.open() as log:
                for line in log:
                    event = LOCK_EVENT.match(line)
                    if event and event[2].startswith("done rc="):
                        results[base]["gpu_exit_code"] = int(event[2].removeprefix("done rc=").rstrip(":"))
    scripts = ["ours_v3.py", "ours_v3_report.py", "engine.py", "episodes.py", "tasks.py", "scoring.py",
               "information.py", "baseline_report.py", "runtime.py", "ours_v2.py"]
    return {"results": results, "locked_seconds": sum(holds.values()), "holds": holds, "input_sha256": sources,
            "script_sha256": {local(path): hash_file(path) for name in scripts
                              for path in (ROOT / "code/swarm" / name,)}}


def fmt(value):
    return "—" if value is None else f"{value:.4g}"


def fmt_interval(value):
    if value is None:
        return "—"
    low, high = value["ci95"]
    return f"{fmt(value['mean'])} [{fmt(low)}, {fmt(high)}]"


def render(data):
    lines = [
        "# I7 MuSiQue smoke", "",
        f"Amendment 09 used {data['locked_seconds'] / 3600:.3f} of 3 GPU-hours across completed holds. "
        "The cells use development items 51–100 and one task at a time for timing.", "",
        "The engine finished the readers already in flight when an answer arrived. Their outputs were logged "
        "and discarded. Task latency ends at the answerer’s last token. The timing fit and token and credit "
        "counts include completed reader sequences. The reader maxima plus answerer column sums the longest "
        "reader in each wave and all answerer tokens. The wave maxima column counts the answerer in its batch.",
        "", "The I6 comparison counts each annotated hop separately in the scored v2 repeat. A hop is covered "
        "when its assigned share’s card contains a normalized alias for that hop. These recomputed I6 rates are "
        "the inputs to P1 and differ from the summary in the amendment background.",
    ]
    for base, values in data["results"].items():
        swarms, refs = values["swarms"], values["refs"]
        lines += ["", f"## {base}", "",
                  "| Row | Items | EM (95% CI) | F1 (95% CI) | Δ EM vs default | Δ F1 vs default | "
                  "Median s/task | Mean s/task | Timed items | Parse share | Cut share |",
                  "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|"]
        for key, row in {**swarms, **refs}.items():
            label = f"I7 B={key[1:]}" if key in swarms else f"reference: one agent, {REFERENCE_NAMES[key]}"
            cells = [label, str(row["items"])] + [fmt_interval(row.get(k)) for k in ("em", "f1", "paired_em", "paired_f1")]
            cells += [fmt(row[k]) for k in ("median_seconds", "mean_seconds")]
            cells += [str(row.get("timed_items", row["items"])), fmt(row["parsability"]), fmt(row["cut_share"])]
            lines.append("| " + " | ".join(cells) + " |")
        for key, count in values["counts"].items():
            if key not in swarms and key not in refs:
                status = "pending" if values["exit_code"] is None else "incomplete"
                lines.append(f"| {key} {status} | {count} | | | | | | | | | |")
        if values["exit_code"] not in (None, 0):
            gpu_exit = values.get("gpu_exit_code")
            if gpu_exit is not None and gpu_exit != values["exit_code"]:
                lines += ["", f"The GPU command exited {gpu_exit}. The detached wrapper exited {values['exit_code']}."]
            else:
                lines += ["", f"The detached GPU job exited {values['exit_code']}."]
        if values["reference_settings"]["cap_provisional"]:
            cap = values["reference_settings"]["no_thinking_cap"]
            lines += ["", f"The no-thinking reference used the provisional I0 cap of {cap} tokens. Its P-1 cap "
                      "was pending when Amendment 09 started."]
        lines += ["", "| Row | First hop | Middle hop | Last hop | Posted wave counts (first / middle / last) | "
                  "EM with all hops | EM on other items |", "|---|---|---|---|---|---|---|"]
        for key, hops in {"I6 B=16": values["v2_hops"],
                          **{f"I7 B={k[1:]}": r["hop_coverage"] for k, r in swarms.items()}}.items():
            cover = [f"{fmt(hops[p]['share'])} ({hops[p]['matched']}/{hops[p]['total']})" for p in POSITIONS]
            if key.startswith("I7"):
                outcomes = swarms[f"b{key.split('=')[1]}"]["hop_outcomes"]
                groups = [f"{fmt(v['em'])} (n={v['items']})" for v in outcomes.values()]
                detail = " / ".join(", ".join(f"w{wave}={count}" for wave, count in hops[p]["waves"].items()) or "—"
                                    for p in POSITIONS)
            else:
                groups, detail = ["—", "—"], "—"
            lines.append("| " + " | ".join([key, *cover, detail, *groups]) + " |")
        if swarms:
            lines += ["", "| I7 width | Reader waves by count | Mean waves | Early stop share | Early EM | "
                      "Card outputs | Posted | Format | Quote outside share | Answer outside quote | Duplicate | "
                      "Valid cards discarded | NONE share |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for key, row in swarms.items():
                counts = row["card_outcomes"]
                wave_counts = ", ".join(f"{wave}={count}" for wave, count in row["waves"].items())
                cells = [key[1:], wave_counts] + [fmt(row[k]) for k in ("waves_mean", "early_share", "early_em")]
                cells += [str(row["card_outputs"]), str(row["posted"])]
                cells += [str(counts.get(k, 0)) for k in ("format", "quote_outside_share", "answer_outside_quote", "duplicate")]
                cells += [str(row["unused_valid"]), fmt(row["none_share"])]
                lines.append("| " + " | ".join(cells) + " |")
            fit = values["fit"]
            lines += ["", f"The nonnegative timing fit used {fit['wave_count']} waves (design rank {fit['rank']}). "
                      f"W = {fmt(fit['W'])} s per step, κ = {fmt(fit['kappa'])} s per context token per step, "
                      f"prefill = {fmt(fit['prefill'])} s per uncached prompt token.", "",
                      "| I7 width | Prompt tokens | Cached tokens | Completion tokens | Reader maxima + answerer "
                      "(median / mean) | Wave maxima (median / mean) | Predicted s/task (median / mean) | "
                      "Mean predicted − observed s | Zero serial share | Time credit Pearson r |",
                      "|---|---:|---:|---:|---|---|---|---:|---:|---:|"]
            for key, row in swarms.items():
                model = row["time_model"]
                cells = [key[1:], *(str(n) for n in row["sequence_tokens"].values())]
                for group in ("critical_tokens", "batch_path_tokens", "predicted_seconds"):
                    cells.append(f"{fmt(model[group + '_median'])} / {fmt(model[group + '_mean'])}")
                cells.extend(fmt(model[k]) for k in ("prediction_minus_observed_mean", "zero_serial_share", "time_credit_pearson"))
                lines.append("| " + " | ".join(cells) + " |")
        if any("curve" in row for row in swarms.values()):
            lines += ["", "| I7 width | Equal-EM speed ratio | Equal-time EM ratio | 1.5 × default EM |",
                      "|---|---|---|---:|"]
            for key, row in swarms.items():
                cells = [key[1:]]
                for value in row["curve"].values():
                    fallback = ""
                    if value["outside"]:
                        seconds, em = value["nearest_point"]
                        fallback = f" (outside curve, nearest {fmt(seconds)} s / {fmt(em)} EM)"
                    cells.append(fmt(value["ratio"]) + fallback)
                cells.append(fmt(values["default_em_target"]))
                lines.append("| " + " | ".join(cells) + " |")
        if criteria := values["criteria"]:
            passes = {key: "PASS" if criteria[key] else "FAIL" for key in ("P1", "P2", "P3")}
            changes = criteria["hop_changes"]
            lines += ["", f"B=16 P1 {passes['P1']} (middle Δ {fmt(changes['middle'])}, last Δ {fmt(changes['last'])}). "
                      f"P2 {passes['P2']} (EM). P3 {passes['P3']} (median seconds)."]
        else:
            lines += ["", "The B=16 pass criteria are pending the swarm and default reference measurements."]
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    if not data["holds"] and not any(any(base["counts"].values()) for base in data["results"].values()):
        return
    path = ROOT / "results/report_data.json"
    prior = read(path) if path.is_file() else {}
    data["combinations_status"] = "held by A32"
    grid = None
    if any((ROOT / "logs").glob("grid_09a_*.log")):
        from .ours_v3_grid_report import gather_grid, render_grid, save_scatter

        grid = gather_grid()
    if grid:
        data["combinations"] = grid
    data = json.loads(json.dumps(data, allow_nan=False))
    if data != prior.get("smoke_v3"):
        if grid and data["combinations"] != prior.get("smoke_v3", {}).get("combinations"):
            save_scatter(grid)
        write_json(OUT / "summary.json", data)
        write_json(path, {**prior, "smoke_v3": data})
        hold = "\nAmendment 09a is held under A32.\n"
        (ROOT / "SMOKE_V3_REPORT.md").write_text(render(data) + hold + (render_grid(grid) if grid else ""))


if __name__ == "__main__":
    guarded(main)
