"""Measure the registered I8 Stage A outcomes from saved task records."""
from collections import Counter, defaultdict
from functools import partial
import json
import re
from statistics import mean, median

import numpy as np

from .information import Bootstrap
from .ours_v3 import OUT as I7, REFERENCES, problems, read, source
from .ours_v3_report import matches, one_agent_curve
from .ours_v4 import contains, value_verified_indices
from .ours_v4_credit import reader_writes, supports_anchor, value_anchors
from .ours_v4_stage_a import (ANNOTATION, BASES, CROSS_BASE_A4, FRONTIER_RUNTIME, LARGE_BASES, OUT, PRIME_OUT,
                              annotations, hop_fact, interface_paths)
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .smoke_budget import gpu_holds

POSITIONS = ("first", "middle", "last")


def fraction(count, total):
    return {"count": count, "total": total, "share": count / total if total else None}


def clustered(values, bootstrap):
    """Resample the registered tasks; retain every matched observation of a selected task."""
    if not values:
        return None
    blocks = np.asarray([(sum(values.get(p, ())), len(values.get(p, ()))) for p in bootstrap.problems])
    totals = blocks[bootstrap.draws].sum(axis=1)
    draws = totals[totals[:, 1] > 0]
    return {"mean": float(blocks[:, 0].sum() / blocks[:, 1].sum()),
            "ci95": np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist()}


def scores(rows, bootstrap, reference=None):
    pairs = [row for row in rows if reference is None or row["problem"] in reference]
    return {
        metric: clustered({row["problem"]: [row[metric] - (reference[row["problem"]][metric] if reference else 0)]
                           for row in pairs}, bootstrap)
        for metric in ("em", "f1")
    }


def injection_effect(injected, unassisted, gold, bootstrap):
    def last_posted(row):
        hop = gold[row["problem"]][-1]
        return int(any(card["wave"] == 1 and hop_fact(card, hop) for card in row["waves"][0]["board"]))

    without = {row["problem"]: last_posted(row) for row in unassisted}
    with_card = {row["problem"]: last_posted(row) for row in injected if not row.get("skipped")}
    pairs = without.keys() & with_card.keys()
    return {"unassisted": fraction(sum(without[p] for p in pairs), len(pairs)),
            "injected": fraction(sum(with_card[p] for p in pairs), len(pairs)),
            "delta": clustered({p: [with_card[p] - without[p]] for p in pairs}, bootstrap),
            "skipped": sum(bool(row.get("skipped")) for row in injected)}


def verified_indices(board, answers):
    gold = {qa_normalize(answer) for answer in answers} - {""}
    verified = {i for i, card in enumerate(board) if qa_normalize(card["value"]) in gold}
    while True:
        found = {i for i, card in enumerate(board) if any(
            card["reader"] != board[j]["reader"] and contains(card["value"], board[j]["key"])
            for j in verified
        )}
        if found <= verified:
            return verified
        verified |= found


def label_precision(rows, items, gold):
    """Compare posted-card labels to the annotated hop facts after generation."""
    totals = {position: Counter() for position in POSITIONS}
    correct = {position: Counter() for position in POSITIONS}
    unannotated = Counter()
    for row in rows:
        item = items[row["problem"]]
        hands = item.policy_input().policy_evidence_indices(row["share_count"])
        owners = {paragraph: slot for slot, hand in enumerate(hands) for paragraph in hand}
        gold_by_share = defaultdict(list)
        for hop in gold[item.id]:
            gold_by_share[owners[hop["paragraph"]]].append(hop)
        board = row["waves"][-1]["board"]
        answers = {qa_normalize(answer) for answer in item.answers} - {""}
        anchors = {}
        for _, write in reader_writes(row):
            if not write["posted"]:
                continue
            reader, share, card = write["reader"], write["share"], write["card"]
            if reader not in anchors:
                anchors[reader] = value_anchors(board, item.evidence, item.answers, hands[share], reader)
            links = anchors[reader]
            if qa_normalize(card["value"]) in answers or any(supports_anchor(card, link, item.evidence) for link in links):
                label = "right"
            elif links:
                label = "wrong"
            else:
                continue
            if not gold_by_share[share]:
                unannotated[label] += 1
            for hop in gold_by_share[share]:
                position = hop["position"]
                totals[position][label] += 1
                correct[position][label] += hop_fact(card, hop) == (label == "right")
    return {
        "by_position": {position: {label: fraction(correct[position][label], counts[label])
                                   for label in ("right", "wrong")} for position, counts in totals.items()},
        "unannotated": {label: unannotated[label] for label in ("right", "wrong")},
    }


def audit_task(row, item, hops, *, value_only=False, verified=None):
    hands = item.policy_input().policy_evidence_indices(row["share_count"])
    owners = {paragraph: reader for reader, hand in enumerate(hands) for paragraph in hand}
    owned = {owners[hop["paragraph"]] for hop in hops}
    board = row["waves"][-1]["board"]
    if verified is None:
        verified = (value_verified_indices(board, item.evidence, item.answers) if value_only else
                    verified_indices(board, item.answers))
    hop_rows, chain_cards = [], []
    for index, hop in enumerate(hops):
        owner = owners[hop["paragraph"]]
        hits = {i for i, card in enumerate(board) if hop_fact(card, hop)}
        verified_hits = hits & verified
        first_post = min((board[i]["wave"] for i in hits), default=None)
        hop_rows.append({
            "position": hop["position"], "first_post": first_post, "verified": bool(verified_hits),
            "gold_cards": len(hits), "verified_gold_cards": len(verified_hits),
            "verified_owner_cards": sum(board[i]["share"] == owner for i in verified),
        })
        for wave in row["waves"]:
            guided = index > 0 and any(hop_fact(card, hops[index - 1]) for card in wave["board_before"])
            for write in wave["readers"]:
                if write["share"] == owner:
                    card = write["card"]
                    content = card["value"] if card else write["call"]["text"]
                    chain_cards.append((hop["position"], wave["wave"], guided, matches(hop["aliases"], content),
                                        write["posted"] and hop_fact(card, hop)))
    writes = [write for wave in row["waves"] for write in wave["readers"]]
    by_check = Counter(w["check"] for w in writes)
    nonowners = [w for w in writes if w["share"] not in owned]
    return {"last_on_board": hop_rows[-1]["first_post"] is not None,
            "last_in_wave1": hop_rows[-1]["first_post"] == 1, "checks": by_check,
            "nonowner_none": sum(w["check"] == "none" for w in nonowners), "nonowner_writes": len(nonowners),
            "posted": sum(w["posted"] for w in writes),
            "board_hop_facts": sum(card["wave"] > 0 and any(hop_fact(card, hop) for hop in hops) for card in board),
            "hops": hop_rows, "chain_cards": chain_cards,
            "verified_cards": len(verified), "verified_gold_cards": sum(
                any(hop_fact(board[i], h) for h in hops) for i in verified)}


def aggregate_audit(rows, audits):
    checks = sum((a["checks"] for a in audits), Counter())
    hop_entries = [e for a in audits for e in a["chain_cards"]]
    write_metrics = {}
    for position in POSITIONS:
        selected = [e for e in hop_entries if e[0] == position]
        write_metrics[position] = {}
        for key, entries in [
            ("all", selected), ("guided", [e for e in selected if e[2]]), ("blind", [e for e in selected if not e[2]]),
            *((f"wave{wave}", [e for e in selected if e[1] == wave]) for wave in range(1, 5)),
        ]:
            written, posted = sum(e[3] for e in entries), sum(e[4] for e in entries)
            write_metrics[position][key] = {
                "write": fraction(written, len(entries)), "post": fraction(posted, len(entries)),
                "post_given_write": fraction(sum(e[3] and e[4] for e in entries), written),
            }
    chain = {}
    for name, subset in [
        ("all", audits), ("last_present", [a for a in audits if a["last_on_board"]]),
        ("last_absent", [a for a in audits if not a["last_on_board"]]),
    ]:
        hops = [h for a in subset for h in a["hops"]]
        chain[name] = {}
        for pos in (*POSITIONS, "earlier", "all"):
            these = [h for h in hops if pos == h["position"] or pos == "all" or
                     (pos == "earlier" and h["position"] != "last")]
            verified_gold = sum(h["verified_gold_cards"] for h in these)
            verified = sum(h["verified_owner_cards"] for h in these)
            chain[name][pos] = {
                "coverage": fraction(sum(h["verified"] for h in these), len(these)),
                "precision": fraction(verified_gold, verified),
                "verified_fraction_of_gold": fraction(verified_gold, sum(h["gold_cards"] for h in these)),
            }
        chain[name]["all"]["precision"] = fraction(sum(a["verified_gold_cards"] for a in subset),
                                                    sum(a["verified_cards"] for a in subset))
    return {
        "checks": dict(checks), "parse": fraction(checks.total() - checks["format"], checks.total()),
        "posted": fraction(sum(a["posted"] for a in audits), checks.total()),
        "nonowner_none": fraction(sum(a["nonowner_none"] for a in audits), sum(a["nonowner_writes"] for a in audits)),
        "last_in_wave1": fraction(sum(a["last_in_wave1"] for a in audits), len(rows)),
        "last_on_board": fraction(sum(a["last_on_board"] for a in audits), len(rows)),
        "last_on_board_em": {str(present).lower(): fraction(
            sum(row["em"] for row, audit in zip(rows, audits, strict=True) if audit["last_on_board"] == present),
            sum(a["last_on_board"] == present for a in audits)) for present in (True, False)},
        "first_post_by_hop": {position: dict(Counter(str(h["first_post"]) if h["first_post"] is not None else "absent"
                                                   for a in audits for h in a["hops"] if h["position"] == position))
                              for position in POSITIONS},
        "owner_write": write_metrics, "chain": chain,
    }


def timing(rows):
    parts = defaultdict(list)
    prompt = cached = cut = 0
    distinct = {}
    for row in rows:
        waves = row["waves"]
        first = waves[0]
        first_calls = [w["call"] for w in first["readers"]]
        first_at = min(c.get("first_token_time") or c["sequence_end"] for c in first_calls)
        parts["task"].append(row["seconds"])
        parts["engine"].append(row["engine_seconds"])
        parts["first_prefill"].append(max(0.0, first_at - first["start"]))
        last_at = max(c.get("last_token_time") or c["sequence_end"] for c in first_calls)
        parts["first_decode"].append(max(0.0, last_at - first_at))
        parts["later"].append(max(0.0, waves[-1]["task_end"] - first["engine_end"]))
        parts["reader_waves"].append(sum(bool(w["readers"]) for w in waves))
        readouts = [w["answerer"] for w in waves if w["answerer"]]
        parts["answerer"].append(sum(c["wall_seconds"] for c in readouts))
        parts["answer_tokens"].append(sum(c["completion_tokens"] for c in readouts))
        readers = [w for wave in waves for w in wave["readers"]]
        parts["used_tokens"].append(sum(w["call"]["completion_tokens"] for w in readers if w["used"]))
        parts["unused_tokens"].append(sum(w["call"]["completion_tokens"] for w in readers if not w["used"]))
        calls = [w["call"] for w in readers] + readouts
        prompt += sum(c["prompt_tokens"] for c in calls)
        cached += sum(c["cached_prompt_tokens"] for c in calls)
        cut += sum(w["call"]["finish"] == "length" for w in readers)
        distinct[row["problem"]] = [len({w["call"]["text"] for w in wave["readers"]}) for wave in waves
                                    if wave["readers"]]
    return {**{name: {"mean": mean(values), "median": median(values)} for name, values in parts.items()},
            "cache_hit_share": fraction(cached, prompt), "reader_cap_cuts": cut,
            "distinct_reader_outputs_per_wave": distinct}


def summarize_wrong_card(rows, bootstrap):
    matched = defaultdict(list)
    for row in rows:
        if row["status"] == "scored":
            matched[row["problem"]].append(row)
    return {"status": dict(Counter(row["status"] for row in rows)), "paired_tasks": len(matched),
            "without": clustered({p: [r["without"] for r in rr] for p, rr in matched.items()}, bootstrap),
            "with": clustered({p: [r["with"] for r in rr] for p, rr in matched.items()}, bootstrap),
            "added_minus_original": clustered({p: [r["with"] - r["without"] for r in rr]
                                               for p, rr in matched.items()}, bootstrap)}


def status(value, predicate):
    return "undefined" if value is None else "pass" if predicate(value) else "fail"


def parse_gate(cells, *, prime=False):
    cohorts = [cells.get(f"A1/k{width}") for width in ((16,) if prime else (16, 4))]
    if not all(cell and cell["tasks"] == 50 for cell in cohorts):
        return None
    parsed = [cell["audit"]["parse"] for cell in cohorts]
    totals = fraction(sum(row["count"] for row in parsed), sum(row["total"] for row in parsed))
    return {**totals, "threshold": 0.9, "passed": totals["share"] >= 0.9}


def predictions(cells, probe):
    headline = cells.get("A1/k16")
    if not headline or headline["tasks"] < 50:
        return {}
    audit = headline["audit"]
    facts = audit["owner_write"]["last"]["all"]["post_given_write"]
    time = headline["timing"]["task"]["mean"]
    match = headline["vs_i7"]["em"]
    chain = audit["chain"]["last_present"]["earlier"]["verified_fraction_of_gold"]
    return {
        "S1": status(facts["share"], lambda v: v >= 0.8),
        "S2": status(time, lambda v: v <= 2.5),
        "S3": status(match and match["mean"], lambda v: v >= 0),
        "S4": status(chain["share"], lambda v: v >= 0.5),
        "S5": status(probe["mean"], lambda v: v > 0) if probe is not None and
        cells["A3/k16"]["tasks"] + cells["A3/k16"]["skipped"] == 50 else "pending",
    }


def summarize_prime_a4(rows, bootstrap):
    outcomes = {row["problem"]: row.get("outcomes", {}) for row in rows}
    em = {name: {p: values[name]["em"] for p, values in outcomes.items() if name in values}
          for name in ("empty", "right", "right_wrong")}
    delta_plus = clustered({p: [em["right"][p] - score] for p, score in em["empty"].items()}, bootstrap)
    delta_minus = clustered({p: [em["right"][p] - score] for p, score in em["right_wrong"].items()}, bootstrap)
    denominator = delta_plus["mean"] + delta_minus["mean"] if delta_plus and delta_minus else 0
    return {"status": dict(Counter(row["status"] for row in rows)),
            "boards": {name: {"items": len(scores), "em": clustered({p: [v] for p, v in scores.items()}, bootstrap)}
                       for name, scores in em.items()},
            "delta_plus": delta_plus, "delta_minus": delta_minus,
            "c_star": delta_minus["mean"] / denominator if denominator else None}


def prime_predictions(cells, a4):
    headline = cells.get("A1/k16")
    result = {}
    if gate := parse_gate(cells, prime=True):
        result.update(P1=status(gate["share"], lambda v: v >= 0.90),
                      P2=status(headline["audit"]["owner_write"]["last"]["all"]["post_given_write"]["share"],
                                lambda v: v >= 0.80),
                      P3=status(headline["accuracy"]["em"]["mean"], lambda v: v >= 11 / 50))
    if sum(a4["status"].values()) == 50:
        delta = a4["delta_plus"] and a4["delta_plus"]["mean"]
        result["P4"] = ("undefined" if delta is None or a4["c_star"] is None else
                        "pass" if delta > 0 and a4["c_star"] < 0.5 else "fail")
    return result


def value_predictions(base, cells):
    gate = parse_gate(cells, prime=True)
    if gate is None:
        return {}
    headline = cells["A1/k16"]
    wave1 = headline["audit"]["owner_write"]["first"]["wave1"]["post"]["count"]
    if base == BASES[1]:
        return {"Q4": status(wave1, lambda v: v <= 5)}
    return {"Q1": status(gate["share"], lambda v: v >= 0.9),
            "Q2": status(wave1, lambda v: v >= 19),
            "Q3": status(headline["accuracy"]["em"]["mean"], lambda v: v >= 11 / 50)}


def compare_interface(original, updated, bootstrap):
    originals = {row["problem"]: row for row in original}
    updated = [row for row in updated if row["problem"] in originals]
    if not updated:
        return None

    def metrics(rows):
        writes = [w for row in rows for wave in row["waves"] for w in wave["readers"]]
        return {"parse": fraction(sum(w["check"] != "format" for w in writes), len(writes)),
                "posted": fraction(sum(w["posted"] for w in writes), len(writes)),
                "em": fraction(sum(row["em"] for row in rows), len(rows))}

    old, new = metrics([originals[row["problem"]] for row in updated]), metrics(updated)
    return {"I8": old, "I8_prime": new,
            "change": {key: new[key]["share"] - old[key]["share"] for key in new},
            "em_change": scores(updated, bootstrap, originals)["em"]}


def gather(*, prime=False, value_only=False):
    plan_path, out, a6_path = interface_paths(prime, value_only)
    unnumbered = prime or value_only
    plan = read(plan_path)
    records = {p.id: p for p in problems()}
    labels = dict(annotations(set(records)))
    bootstrap = Bootstrap.create(records)
    inputs = {}

    def load(path):
        if path.is_file():
            inputs[str(path.relative_to(ROOT))] = source(path)["sha256"]
            return read(path)
        return None

    def rows(folder):
        return [load(path) for path in sorted(folder.glob("*.json"))]

    def cache_layout(base, cell):
        path = ROOT / f"logs/{out.name}_{cell}_{base}.log"
        if value_only and cell == "A6" and base == "gemma4_31b":
            retry = path.with_stem(f"{path.stem}_retry")
            if retry.is_file():
                path = retry
        if path.is_file():
            layout = re.findall(r"kv cache group sizes (\[[0-9, ]+\])", path.read_text())
            if layout:
                return json.loads(layout[-1])
        return None

    bases = (*BASES, *LARGE_BASES)
    data = {}
    for base in bases:
        folder = out / base
        modes = (("A1", 16), ("A1", 4), ("A3", 16), ("A2", 16)) if base in BASES else (("A6", 16),)
        references = {label: rows(folder / "A6" / label) or rows(I7 / base / label) for label in REFERENCES}
        default = {r["problem"]: r for r in references["default"]}
        curve = {label: {**scores(rr, bootstrap), "tasks": len(rr),
                         "median_seconds": median(r["seconds"] for r in rr
                                                                         if r["seconds"] is not None)}
                 for label, rr in references.items() if rr and any(r["seconds"] is not None for r in rr)}
        cells, audit_by_id = {}, {}
        for cell, width in modes:
            key = f"{cell}/k{width}"
            saved = rows(folder / key)
            rollouts = [r for r in saved if not r.get("skipped")]
            if not rollouts:
                continue
            runtime = rollouts[0].get("runtime")
            assert all(row.get("runtime") == runtime for row in rollouts)
            audits = []
            for row in rollouts:
                item = records[row["problem"]]
                credited = None
                if runtime == FRONTIER_RUNTIME:
                    from .ours_a13_credit import backward_set

                    aliases = {qa_normalize(answer) for answer in item.answers} - {""}
                    credited = backward_set(row["waves"][-1]["board"], item.evidence, aliases, through_title=True)
                audits.append(audit_task(row, item, labels[item.id], value_only=value_only, verified=credited))
            audit_by_id[key] = {r["problem"]: a for r, a in zip(rollouts, audits, strict=True)}
            i7 = {r["problem"]: r for r in rows(I7 / base / f"b{width}")}
            time = timing(rollouts)
            accuracy = scores(rollouts, bootstrap)
            cells[key] = {
                "tasks": len(rollouts), "skipped": len(saved) - len(rollouts),
                "engine": load(folder / cell / "engine.json"), "cache_group_sizes": cache_layout(base, cell),
                "accuracy": accuracy,
                "vs_default": scores(rollouts, bootstrap, default), "vs_i7": scores(rollouts, bootstrap, i7),
                "audit": aggregate_audit(rollouts, audits), "timing": time,
                "injection_keys": dict(Counter(r["waves"][0]["board_before"][0].get("key_source") for r in rollouts))
                if cell == "A3" else {},
            }
            if runtime:
                cells[key]["runtime"] = runtime
            if unnumbered and cell == "A1":
                cells[key]["vs_i8"] = compare_interface(rows(OUT / base / key), rollouts, bootstrap)
                if value_only:
                    cells[key]["vs_i8_prime"] = compare_interface(rows(PRIME_OUT / base / key), rollouts, bootstrap)
            if (cell != "A6" and len(curve) == 3) or (
                cell == "A6" and all(curve.get(label, {}).get("tasks") == 50 for label in REFERENCES[:2])
            ):
                cells[key]["one_agent_curve"] = one_agent_curve(
                    {"median_seconds": time["task"]["median"], "em": accuracy["em"]}, curve)
        a1, a3 = (audit_by_id.get(f"{cell}/k16", {}) for cell in ("A1", "A3"))
        probe = clustered({problem: [int(a3[problem]["last_in_wave1"]) - int(a1[problem]["last_in_wave1"])]
                           for problem in a1.keys() & a3.keys()}, bootstrap)
        wrong = rows(folder / "A4/k16") + rows(folder / "A4/k4")
        train = rows(folder / "A5/k16")
        skipped = load(folder / "A6/skipped.json") if base in LARGE_BASES else None
        if cells or wrong or train or skipped:
            a4 = (summarize_prime_a4 if unnumbered else summarize_wrong_card)(wrong, bootstrap)
            if value_only and base == BASES[1]:
                cross = rows(folder / CROSS_BASE_A4 / "k16")
                if len(cross) == len(records):
                    a4 = {**summarize_prime_a4(cross, bootstrap), "donor_rule": "Qwen A1″ K=16, first non-gold VALUE",
                          "prior_same_base": a4}
            if value_only and base in BASES:
                pred = value_predictions(base, cells)
            elif prime:
                pred = prime_predictions(cells, a4) if base == BASES[0] else {}
            else:
                pred = predictions(cells, probe) if base in BASES else {}
            if base != BASES[0]:
                pred.pop("S2", None)
            data[base] = {
                "cells": cells, "references": curve, "A4": a4,
                "a5_saved": len(train), "A3_wave1_delta": probe, "predictions": pred,
                "stage_c_parse_gate": parse_gate(cells, prime=unnumbered), "A6_skipped": skipped,
            }
    a6_plan = load(a6_path) if any(base in data for base in LARGE_BASES) else None
    for path in (plan_path, ANNOTATION):
        inputs[str(path.relative_to(ROOT))] = source(path)["sha256"]
    holds = list(gpu_holds(ROOT / "logs", f"{out.name}_A[1-6]_*.log"))
    lock_seconds = Counter()
    for path, start, stop in holds:
        name = str(path.relative_to(ROOT))
        inputs[name] = source(path)["sha256"]
        lock_seconds[name] += (stop - start).total_seconds()
    script_names = ["ours_v4", "ours_v4_stage_a", "ours_v4_report"]
    if a6_plan and a6_plan.get("runtime") == FRONTIER_RUNTIME:
        script_names.extend(("ours_a13_relay", "ours_a13_credit"))
    scripts = [source(ROOT / f"code/swarm/{name}.py") for name in script_names]
    return {"bases": data, "train_positions": plan["train_positions_one_based"], "inputs": inputs,
            "A6_reference_settings": a6_plan and a6_plan["reference_settings"],
            "scripts": scripts, "holds": dict(lock_seconds)}


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def interval(value):
    return "—" if value is None else f'{fmt(value["mean"])} [{", ".join(map(fmt, value["ci95"]))}]'


def proportion(data):
    return f'{data["count"]}/{data["total"]} ({fmt(data["share"])})'


def render(data, *, prime=False, value_only=False):
    first, last = data["train_positions"]
    unnumbered = prime or value_only
    interface = "I8″" if value_only else "I8′" if prime else "I8"
    lines = [f"# {interface} keyed-relay smoke", "",
             f"A5 uses training-pool positions {first}–{last} in registered order. "
             + ("A4′ uses the first eligible posted card whose VALUE contains no gold hop alias. "
                "A40 selects Gemma’s donor from the same item’s Qwen A1″ K=16 board; "
                "the Qwen row uses its own A1′ board." if value_only else
                "A4′ adds the first A1′ card whose value contains no gold hop alias."
                if unnumbered else "A4 uses donors from the other A1 width because its registered slot precedes A2."), "",
             "Accuracy differences subtract the named reference. Intervals resample problems 10,000 times. "
             "Answerer timing overlaps reader timing when they share a batch.", ""]
    for base, stats in data["bases"].items():
        lines.extend([f"## {base}", ""])
        if stats["A6_skipped"]:
            lines.extend(["A6 skipped because the pinned weights were absent or incomplete.", ""])
            continue
        if gate := stats["stage_c_parse_gate"]:
            cohort = "A1″, K=16" if value_only else "A1′, K=16" if prime else "A1, both widths"
            lines.extend([f'Stage C parse gate ({cohort}) {proportion(gate)}. '
                          f'{"Passed" if gate["passed"] else "Failed"} at {gate["threshold"]:.0%}.', ""])
        if settings := (data["A6_reference_settings"] or {}).get(base):
            lines.extend([f'A6 reference caps are {settings["no_thinking_cap"]} tokens for no thinking and '
                          f'{settings["default_cap"]} for default, whose settings come from '
                          f'{settings["default_settings_model"]}.', ""])
        lines.extend([
                      "| Cell | Tasks | EM | F1 | ΔEM vs default | ΔF1 vs default | ΔEM vs I7 | ΔF1 vs I7 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        cells = [(f'{key} ({cell["runtime"]})' if "runtime" in cell else key, cell)
                 for key, cell in stats["cells"].items()]
        for key, cell in cells:
            values = [interval(group[metric]) for group in (cell["accuracy"], cell["vs_default"], cell["vs_i7"])
                      for metric in ("em", "f1")]
            lines.append(f'| {key} | {cell["tasks"]} | ' + " | ".join(values) + " |")
        lines.extend(["", "| Reference | Tasks | EM | F1 | Median seconds |", "| --- | ---: | ---: | ---: | ---: |"])
        for label, row in stats["references"].items():
            lines.append(f'| {label} | {row["tasks"]} | {interval(row["em"])} | {interval(row["f1"])} | {fmt(row["median_seconds"])} |')
        lines.extend(["", "| Cell | Last hop in wave 1 | Last hop by end | EM with last hop | EM without last hop | Parsed | Nonowner NONE |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key, cell in cells:
            audit = cell["audit"]
            values = (audit["last_in_wave1"], audit["last_on_board"], audit["last_on_board_em"]["true"],
                      audit["last_on_board_em"]["false"], audit["parse"], audit["nonowner_none"])
            lines.append(f'| {key} | ' + " | ".join(map(proportion, values)) + " |")
        for key, cell in cells:
            audit, time = cell["audit"], cell["timing"]
            stack = (cell["engine"] or {}).get("stack", {})
            cache_groups = cell["cache_group_sizes"]
            lines.extend(["", f"### {key}", "",
                          f'Cache block requested {stack.get("block_size", "—")}, '
                          f'configured {stack.get("cache_block_size", "—")}. '
                          + (f'KV group block sizes {cache_groups}. ' if cache_groups else "") +
                          f'Cached prompt tokens {proportion(time["cache_hit_share"])}. '
                          f'Reader caps reached {time["reader_cap_cuts"]}.',
                          "", "Checks by condition. " + ", ".join(f"{name} {count}" for name, count in sorted(audit["checks"].items())) + ".",
                          "", "| Hop | Outputs | Fact written | Fact posted | Posted given written |",
                          "| --- | --- | ---: | ---: | ---: |"])
            for pos, grouped in audit["owner_write"].items():
                for group, values in grouped.items():
                    lines.append(f'| {pos} | {group} | ' + " | ".join(proportion(values[k]) for k in
                                 ("write", "post", "post_given_write")) + " |")
            lines.extend(["", "| Last-hop state | Hop | Verified coverage | Verified precision | Gold cards verified |",
                          "| --- | --- | ---: | ---: | ---: |"])
            for state, positions in audit["chain"].items():
                for pos, row in positions.items():
                    lines.append(f'| {state} | {pos} | ' + " | ".join(proportion(row[k]) for k in
                                 ("coverage", "precision", "verified_fraction_of_gold")) + " |")
            lines.extend(["", "| Timing and tokens | Mean | Median |", "| --- | ---: | ---: |"])
            for metric, field in (("Task seconds", "task"), ("Engine seconds", "engine"), ("First wave before first token", "first_prefill"),
                                  ("First-wave decoding", "first_decode"), ("Later waves", "later"), ("Answerer calls", "answerer"),
                                  ("Reader waves", "reader_waves"), ("Used reader tokens", "used_tokens"),
                                  ("Unused reader tokens", "unused_tokens"), ("Answerer tokens", "answer_tokens")):
                lines.append(f'| {metric} | {fmt(time[field]["mean"])} | {fmt(time[field]["median"])} |')
            for label, outcome in cell.get("one_agent_curve", {}).items():
                suffix = " (nearest measured point, outside the reference range)" if outcome["outside"] else ""
                lines.extend(["", f'{label.replace("_", " ").capitalize()} {fmt(outcome["ratio"])}{suffix}.'])
            if cell["injection_keys"]:
                keys = ", ".join(f"{key} {n}" for key, n in sorted(cell["injection_keys"].items()))
                lines.extend(["", f'A3 key sources {keys}. Skipped items {cell["skipped"]}.'])
            if comparison := cell.get("vs_i8"):
                prime_comparison = cell.get("vs_i8_prime")
                column = " I8′ |" if value_only else ""
                lines.extend(["", f"| A1 measure | I8 |{column} {interface} | Change from I8 |",
                              "| --- | ---: |" + (" ---: |" if value_only else "") + " ---: | ---: |"])
                for metric in ("parse", "posted", "em"):
                    change = interval(comparison["em_change"]) if metric == "em" else fmt(comparison["change"][metric])
                    previous = (proportion(prime_comparison["I8"][metric]) if prime_comparison else "—")
                    lines.append(f'| {metric} | {proportion(comparison["I8"][metric])} | '
                                 + (f"{previous} | " if value_only else "") +
                                 f'{proportion(comparison["I8_prime"][metric])} | {change} |')
        if base in BASES:
            a4 = stats["A4"]
            if unnumbered:
                lines.extend(["", "| A4′ board | Tasks | EM |", "| --- | ---: | ---: |"])
                for name, label in (("empty", "Empty"), ("right", "Right only"), ("right_wrong", "Right plus wrong")):
                    row = a4["boards"][name]
                    lines.append(f'| {label} | {row["items"]} | {interval(row["em"])} |')
                if not value_only:
                    lines.extend(["", f'Paired Δ⁺ {interval(a4["delta_plus"])}. '
                                  f'Paired Δ⁻ {interval(a4["delta_minus"])}. c* {fmt(a4["c_star"])}.'])
            else:
                lines.extend(["", f'A4 paired tasks {a4["paired_tasks"]}. Original EM {interval(a4["without"])}. '
                              f'EM with added card {interval(a4["with"])}. Paired change {interval(a4["added_minus_original"])}.'])
            lines.extend(["A4 record counts. " + (", ".join(f"{k} {v}" for k, v in sorted(a4["status"].items())) or "Pending") + ".",
                          f'A3 minus A1 last-hop posting in wave 1 {interval(stats["A3_wave1_delta"])}.',
                          f'A5 saved {stats["a5_saved"]} of 128 training-pool rollouts.', ""])
        if stats["predictions"]:
            lines.append("Predictions. " + ", ".join(f"{key} {value}" for key, value in stats["predictions"].items()) + ".")
            lines.append("")
    if value_only:
        lines.extend(["## A4′ answerer effects", "", "| Answerer | Donor rule | Right/wrong pairs | No donor | Δ⁺ | Δ⁻ | c* |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for base in BASES:
            if base not in data["bases"]:
                continue
            a4 = data["bases"][base]["A4"]
            rule = a4.get("donor_rule", "Same-base A1′ K=16")
            lines.append(f'| {base} | {rule} | {a4["boards"]["right_wrong"]["items"]} | '
                         f'{a4["status"].get("no_wrong_card", 0)} | {interval(a4["delta_plus"])} | '
                         f'{interval(a4["delta_minus"])} | {fmt(a4["c_star"])} |')
        if BASES[1] in data["bases"] and "donor_rule" not in data["bases"][BASES[1]]["A4"]:
            lines.extend(["", "Gemma’s A40 cross-base donor measurement is pending."])
        lines.append("")
    lines.extend(["## GPU lock time", "", "| Job | Seconds |", "| --- | ---: |"])
    lines.extend(f"| {job} | {seconds:.0f} |" for job, seconds in sorted(data["holds"].items()))
    return "\n".join(lines) + "\n"


def main(*, prime=False, value_only=False):
    _, out, _ = interface_paths(prime, value_only)
    options = {"prime": prime, "value_only": value_only}
    data = json.loads(json.dumps(gather(**options), allow_nan=False))
    if not data["bases"]:
        return
    path = ROOT / "results/report_data.json"
    prior = read(path) if path.is_file() else {}
    if data != prior.get(out.name):
        write_json(out / "summary.json", data)
        write_json(path, {**prior, out.name: data})
        (ROOT / f"{out.name.upper()}_REPORT.md").write_text(render(data, **options))


if __name__ == "__main__":
    import sys

    guarded(partial(main, prime="--prime" in sys.argv[1:], value_only="--value-only" in sys.argv[1:]))
