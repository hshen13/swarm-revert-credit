"""Amendment 07c tables and matched-batching timing."""
import argparse
from collections import Counter, defaultdict
import json
from itertools import islice
from statistics import mean, median

from .derived_setup import read
from .ours_v2 import BASES, CARD_CAPS, CELLS, OUT, WIDTH, batch, request, rollout, score_rows
from .ours_v2_metrics import qa_gold_labels
from .runtime import ROOT, guarded, write_json
from .smoke import qualified_engine
from .tasks import load_problems

MATCHED_CELLS = ((BASES[0], "musique"), (BASES[0], "AIME26"), (BASES[1], "musique"))
PHASES = ("plan", "parts:1", "parts:2", "check", "merge")
MATCHED = OUT / "matched"


def qa_losses(rows, records):
    groups = defaultdict(list)
    rounds = defaultdict(list)
    right, wrong = [], []
    outcome = defaultdict(list)
    for row, labels in zip(rows, qa_gold_labels(rows, records), strict=True):
        by_part = defaultdict(list)
        for attempt, (correct, has_hop) in zip(row["attempts"], labels, strict=True):
            if has_hop:
                by_part[attempt["position"]].append((attempt, correct))
                rounds[attempt["round"]].append(correct)
                (right if correct else wrong).append(attempt["s0"] >= 0.5)
        for attempts in by_part.values():
            first = min(attempts, key=lambda trial: (trial[0]["round"], trial[0]["slot"]))
            kept, = [correct for attempt, correct in attempts if attempt["kept"]]
            groups["first"].append(first[1])
            groups["kept"].append(kept)
            groups["any"].append(any(correct for _, correct in attempts))
        all_kept = bool(by_part) and all(any(a["kept"] and correct for a, correct in attempts)
                                        for attempts in by_part.values())
        outcome["all_hops_right" if all_kept else "other"].append((row["merge"]["em"], row["reference"]["em"]))

    def share(values):
        return {"count": len(values), "share": mean(values) if values else None}

    return {"parts": {key: share(values) for key, values in groups.items()},
            "passing": {"right": share(right), "wrong": share(wrong)},
            "rounds": {turn: share(values) for turn, values in sorted(rounds.items())},
            "outcome": {group: {"items": len(pairs), "merge_em": mean(p[0] for p in pairs) if pairs else None,
                                "reference_em": mean(p[1] for p in pairs) if pairs else None}
                        for group in ("all_hops_right", "other") for pairs in (outcome[group],)}}


def plan_failure(call, width):
    if call["finish"] == "length":
        return "cut at cap"
    text = call["text"]
    if "[" not in text or "]" not in text:
        return "no part delimiter"
    try:
        candidate = json.loads(text[text.index("["):text.rindex("]") + 1])
    except ValueError:
        return "other"
    if isinstance(candidate, list):
        if len(candidate) > width:
            return "more parts than B"
        if any(isinstance(part, dict) and not part.get("questions") for part in candidate):
            return "missing acceptance questions"
    return "other"


def get_calls(rows, phase):
    return [call for row in rows for call in row["phases"].get(phase, ())]


def totals(rows, phases):
    return sum(call["completion_tokens"] for phase in phases for call in get_calls(rows, phase))


def cpu_cell(repeats, records):
    first = repeats[0]
    rows, base, dataset, width = (first[k] for k in ("rows", "base", "dataset", "width"))
    cell = {"base": base, "dataset": dataset, "width": width}
    reference = totals(rows, ("reference",))
    plan_merge = totals(rows, ("plan", "merge"))
    serial = {**cell, "items": len(rows), "plan_plus_merge_tokens": plan_merge,
              "reference_tokens": reference, "plan_merge_share": plan_merge / reference,
              "merge_tokens_per_task": totals(rows, ("merge",)) / len(rows)}
    result = {"serial_share": serial}
    if dataset == "musique" and width == WIDTH:
        result["where_t1_loses"] = {**cell, **qa_losses(rows, records)}
    elif dataset != "musique":
        selected = [row for repeat in repeats for row in repeat["rows"]
                    if base == BASES[1] or row["plan_status"] == "fallback"]
        reasons = Counter(plan_failure(c, width) for c in get_calls(selected, "plan") if not c["plan_parsed"])
        result["plan_fallback"] = {**cell, "items": len(selected), "failed_calls": reasons.total(), "reasons": dict(reasons)}
    return result


def decode_width(engine, rows, base, dataset, mode):
    """Compare equal-length bursts at one attempt and B attempts per active task."""
    groups = [row["phases"]["parts:1"] for row in (rows[:1] if mode == "serial" else rows)]
    tokens = 32
    result = {}
    for width in (1, WIDTH):
        assert engine.reset_cache()
        queries = [request(c["problem"], f"07c:g:{base}:{dataset}:{mode}:{width}", c["action"], "", tokens,
                           input_ids=c["prompt_ids"], min_tokens=tokens) for group in groups for c in group[:width]]
        calls = engine.generate(queries)
        assert all(c["completion_tokens"] == tokens for c in calls)
        span = max(c["last_token_time"] for c in calls) - min(c["first_token_time"] for c in calls)
        fields = ("problem", "action", "seed", "prompt_tokens", "cached_prompt_tokens", "completion_tokens",
                  "wall_seconds", "gpu_seconds")
        result[str(width)] = {"seconds_per_step": span / (tokens - 1),
                              "calls": [{key: c[key] for key in fields} for c in calls]}
    return result


def matched_run(base, dataset):
    source = OUT / "protocol" / base / dataset / f"b{WIDTH}/repeat0.json"
    saved = read(source)
    directory = MATCHED / base / dataset
    attempt, merge = saved["attempt_cap"], saved["merge_cap"]
    split, count = CELLS[dataset]
    problems = list(islice(load_problems(dataset, split), count))
    assert [p.id for p in problems] == [row["problem"] for row in saved["rows"]]
    for row in saved["rows"]:
        for phase in (*PHASES, "reference"):
            for c in row["phases"].get(phase, ()):
                if c["action"].endswith(":labels"):
                    continue
                assert c["seed"] == request(row["problem"], f"{base}:{dataset}:b{WIDTH}:0", c["action"], "", 1).seed
    run = f"{base}:{dataset}:b{WIDTH}:0"
    processors = ["swarm.ours_v2_card_stop:CardLimitProcessor"] if attempt > CARD_CAPS[problems[0].task] else None
    engine = qualified_engine(base, prefix_cache=True, text_stops=True, max_context=saved["inference_stack"]["max_model_len"],
                              record_token_timing=True, logprobs_mode="processed_logprobs", logits_processors=processors)
    try:
        assert engine.stack == saved["inference_stack"]
        saturated_path = directory / "saturated.json"
        if not saturated_path.is_file():
            assert engine.reset_cache()
            rows, seconds, _ = rollout(engine, problems, attempt, merge, run, compare=False, judge_limit=0,
                                       batch_parts=True)
            score_rows(rows, problems, base, saturated_path)
            probes = decode_width(engine, rows, base, dataset, "saturated")
            write_json(saturated_path, {"rows": rows, "phase_seconds": seconds, "decode_width": probes,
                                        "load_seconds": engine.load_seconds, "inference_stack": engine.stack})
            print(saturated_path.relative_to(ROOT), flush=True)
        for index, (item, prior) in enumerate(zip(problems, saved["rows"], strict=True)):
            path = directory / "serial" / f"{index:02d}.json"
            if path.is_file():
                continue
            assert engine.reset_cache()
            rows, seconds, _ = rollout(engine, [item], attempt, merge, run, compare=False, judge_limit=0)
            reference, = prior["phases"]["reference"]
            query = request(item.id, run, "reference", "", reference["cap"], input_ids=reference["prompt_ids"],
                            thinking=reference["thinking"], temperature=reference["temperature"])
            assert engine.reset_cache()
            seconds["reference"] = batch(engine, [query], {item.id: rows[0]}, "reference")
            score_rows(rows, [item], base, path)
            probes = decode_width(engine, rows, base, dataset, "serial") if index == 0 else None
            write_json(path, {"row": rows[0], "phase_seconds": seconds, "decode_width": probes,
                              "load_seconds": engine.load_seconds, "inference_stack": engine.stack})
            print(path.relative_to(ROOT), flush=True)
    finally:
        engine.close()


def timing_tables(read_input):
    cells = []
    for base, dataset in MATCHED_CELLS:
        directory = MATCHED / base / dataset
        saturated = directory / "saturated.json"
        if not saturated.is_file():
            continue
        rerun = read_input(saturated)
        saved = read_input(OUT / "protocol" / base / dataset / f"b{WIDTH}/repeat0.json")
        rows, original = rerun["rows"], saved["rows"]
        assert rerun["inference_stack"] == saved["inference_stack"]
        assert [r["problem"] for r in rows] == [r["problem"] for r in original]
        modes = {"saturated": (rows, rerun["phase_seconds"], rerun["decode_width"], original,
                               saved["phase_seconds"]["reference"])}
        serial = [read_input(path) for path in sorted((directory / "serial").glob("*.json"))]
        if len(serial) == len(rows):
            assert all(sample["inference_stack"] == rerun["inference_stack"] for sample in serial)
            serial_rows = [sample["row"] for sample in serial]
            assert [r["problem"] for r in serial_rows] == [r["problem"] for r in original]
            seconds = {phase: sum(sample["phase_seconds"].get(phase, 0) for sample in serial)
                       for phase in (*PHASES, "pipeline", "reference")}
            modes["serial"] = (serial_rows, seconds, serial[0]["decode_width"], serial_rows, seconds["reference"])
        for mode, (swarm, seconds, probe, ref, ref_seconds) in modes.items():
            swarm_seconds = seconds["pipeline"]
            rounds = mean(row["part_rounds"] for row in swarm)
            # Normalize total part-phase time by the observed number of task-rounds.
            part_time = sum(seconds.get(p, 0.0) for p in ("parts:1", "parts:2")) / (len(swarm) * rounds)
            sigma = sum(seconds.get(p, 0.0) for p in ("plan", "check", "merge")) / len(swarm) / part_time
            g = probe[str(WIDTH)]["seconds_per_step"] / probe["1"]["seconds_per_step"]
            k = mean(len(r["parts"]) for r in swarm)
            cell = {"base": base, "dataset": dataset, "mode": mode, "items": len(swarm), "K": k, "g": g,
                    "part_rounds": rounds, "sigma": sigma, "predicted_ratio": k / (g * rounds + sigma),
                    "swarm_em": mean(r["merge"]["em"] for r in swarm),
                    "reference_em": mean(r["reference"]["em"] for r in ref), "time_ratio": ref_seconds / swarm_seconds,
                    "swarm_tasks_per_hour": 3600 * len(swarm) / swarm_seconds,
                    "reference_tasks_per_hour": 3600 * len(ref) / ref_seconds,
                    "swarm_tok_s": totals(swarm, PHASES) / swarm_seconds,
                    "reference_tok_s": totals(ref, ("reference",)) / ref_seconds,
                    "phase_seconds": {**{p: seconds.get(p, 0.0) for p in PHASES}, "reference": ref_seconds}}
            if mode == "serial":
                cell.update({f"{arm}_{stat}_seconds_per_task": fn(sample["phase_seconds"][phase] for sample in serial)
                             for arm, phase in (("swarm", "pipeline"), ("reference", "reference"))
                             for stat, fn in (("mean", mean), ("median", median))})
                cell["median_time_ratio"] = cell["reference_median_seconds_per_task"] / cell["swarm_median_seconds_per_task"]
            else:
                cell["serial_items_saved"] = len(serial)
            cells.append(cell)
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=BASES)
    parser.add_argument("dataset", choices=("musique", "AIME26"))
    args = parser.parse_args()
    assert (args.base, args.dataset) in MATCHED_CELLS
    matched_run(args.base, args.dataset)


if __name__ == "__main__":
    guarded(main)
