"""Render Amendment 07 smoke measurements from the saved rows."""
import json
from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np

from .baseline_report import interval
from .derived_setup import read
from .information import Bootstrap
from .ours_v2 import BASES, CELLS, OUT, WIDTH
from .ours_v2_matched import cpu_cell, timing_tables
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds
from .smoke_report import hash_file, local
from .tasks import load_problems


def calls(rows, phase):
    return [call for row in rows for name, entries in row["phases"].items() if name.startswith(phase)
            for call in entries]


def token_totals(rows, phase):
    return {field: sum(c[field] for c in calls(rows, phase))
            for field in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}


def spread(values):
    return {"median": median(values), "min": min(values), "max": max(values), "repeats": len(values)}


def accuracy_intervals(rows, problem_field, metrics):
    by_id = {row[problem_field]: row for row in rows}
    bootstrap = Bootstrap.create(by_id)
    output = {}
    for metric in metrics:
        merged = np.array([by_id[key]["merge"][metric] for key in bootstrap.problems])
        output[metric] = {"I6": interval(merged, bootstrap)}
        if all("reference" in row for row in rows):
            reference = np.array([by_id[key]["reference"][metric] for key in bootstrap.problems])
            output[metric].update(reference=interval(reference, bootstrap),
                                  paired_difference=interval(merged - reference, bootstrap))
    return output


def baseline_rows(base, dataset, rows, read_input, read_pilot_episodes):
    directory = ROOT / "results/pilot/seed" / base / dataset
    ids = {row["problem"] for row in rows}
    answer = {}
    main_plan = ROOT / "plan/pilot/caps" / f"{base}.json"
    plan = read_input(main_plan) if main_plan.is_file() else {}
    placement = plan.get("T1", {}).get("placement", "a")
    for arm in ("I0", "I0-think-long", "I1", "I5"):
        candidates = ([directory / f"I5_{placement}.json", directory / "I5.json"] if arm == "I5"
                      else [directory / f"{arm}.json"])
        for path in candidates:
            if not path.is_file():
                continue
            selected = [e for e in read_pilot_episodes(path) if e["problem"] in ids]
            if selected:
                answer[arm] = {
                    "source": local(path), "items": len(selected), "matched": len({e["problem"] for e in selected}),
                    "em": mean(e["em"] for e in selected),
                    "completion_tokens": sum(e["completion_tokens"] for e in selected),
                    "mean_episode_seconds": mean(e["wall_seconds"] for e in selected),
                }
                break
    return answer


def protocol_data(directory, read_input, read_pilot_episodes, analyze):
    repeats = [read_input(path) for path in sorted(directory.glob("repeat*.json"))]
    if not repeats or repeats[0]["repeat"] != 0:
        return None
    analyze(repeats)
    first = repeats[0]
    rows = first["rows"]
    rounds = mean(row["part_rounds"] for row in rows)
    part_phases = [name for name in ("parts:1", "parts:2") if name in first["phase_seconds"]]
    checks = calls(rows, "check")
    probe_attempt_prefix = {
        (row["problem"], call["action"]): call["prompt_tokens"] + call["completion_tokens"]
        for row in rows for phase, entries in row["phases"].items() if phase.startswith("parts:")
        for call in entries
    }
    attempt_prompt = {
        (row["problem"], call["action"]): call["prompt_tokens"]
        for row in rows for phase, entries in row["phases"].items() if phase.startswith("parts:")
        for call in entries
    }
    widths = directory / "width.json"
    g = {}
    if widths.is_file():
        for width, pairs in read_input(widths)["widths"].items():
            g[int(width)] = spread([run["team"]["seconds_per_step"] / run["one"]["seconds_per_step"] for run in pairs])
    phases = {}
    for phase in ("plan", *part_phases, "check", "merge", "reference", "separate_judge"):
        if calls(rows, phase):
            phases[phase] = {**token_totals(rows, phase), "wall_seconds": first["phase_seconds"][phase],
                             "calls": len(calls(rows, phase))}
    reference_seconds = [saved["phase_seconds"]["reference"] for saved in repeats]
    pipeline_seconds = [saved["phase_seconds"]["pipeline"] for saved in repeats]
    reference_tokens = [token_totals(saved["rows"], "reference")["completion_tokens"] for saved in repeats]
    pipeline_tokens = [sum(token_totals(saved["rows"], phase)["completion_tokens"]
                           for phase in ("plan", "parts:", "check", "merge")) for saved in repeats]
    portion = sum(first["phase_seconds"][phase] for phase in part_phases) / len(part_phases)
    sigma = sum(first["phase_seconds"].get(phase, 0) for phase in ("plan", "check", "merge")) / portion
    k_counts = Counter(len(row["parts"]) for row in rows)
    prediction = None
    width = first["width"]
    if width in g:
        prediction = sum(num * k / (g[width]["median"] * rounds + sigma)
                         for k, num in k_counts.items()) / len(rows)
    attempts = [a for row in rows for a in row["attempts"]]
    check_limit = [c["cached_prompt_tokens"] / probe_attempt_prefix[c["problem"], c["action"].split(":check:")[0]]
                   for c in checks]
    return {
        "base": first["base"], "dataset": first["dataset"], "task": first["task"], "width": first["width"],
        "items": len(rows), "k": dict(sorted(k_counts.items())), "part_rounds": rounds, "sigma": sigma,
        "accuracy": mean(row["merge"]["em"] for row in rows), "f1": mean(row["merge"]["f1"] for row in rows),
        "reference_accuracy": mean(row["reference"]["em"] for row in rows),
        "accuracy_intervals": accuracy_intervals(rows, "problem", ("em", "f1")),
        "plan_status": dict(Counter(row["plan_status"] for row in rows)),
        "card_parse": mean(a["card_parsed"] for a in attempts),
        "card_cut": mean(a["card_cut"] for a in attempts),
        "merge_parse": mean(row["merge"]["parsable"] for row in rows),
        "reference_parse": mean(row["reference"]["parsable"] for row in rows),
        "redo_share": mean(row["part_rounds"] == 2 for row in rows),
        "mean_distinct_attempts_per_part": mean(d for row in rows for d in row["distinct_attempts"]),
        "parts_cut": mean(c["finish"] == "length" for c in calls(rows, "parts:")),
        "merge_cut": mean(c["finish"] == "length" for c in calls(rows, "merge")),
        "probe_any_cache_hit": mean(c["cached_prompt_tokens"] > 0 for c in checks),
        "cache_block_size": first["inference_stack"].get("cache_block_size"),
        "probe_attempt_tail_cache_hit": mean(
            c["cached_prompt_tokens"] > attempt_prompt[c["problem"], c["action"].split(":check:")[0]] for c in checks),
        "probe_mean_attempt_prefix_cache_ratio": mean(min(1, ratio) for ratio in check_limit),
        "phase": phases, "width_g": g, "prediction": prediction, "matharena": first["matharena"],
        "model_load_seconds": first["load_seconds"],
        "pipeline_seconds": spread(pipeline_seconds), "reference_seconds": spread(reference_seconds),
        "pipeline_seconds_per_task": spread([seconds / len(rows) for seconds in pipeline_seconds]),
        "reference_seconds_per_task": spread([seconds / len(rows) for seconds in reference_seconds]),
        "pipeline_tok_s": spread([t / s for t, s in zip(pipeline_tokens, pipeline_seconds, strict=True)]),
        "reference_tok_s": spread([t / s for t, s in zip(reference_tokens, reference_seconds, strict=True)]),
        "time_ratio": spread([r / p for r, p in zip(reference_seconds, pipeline_seconds, strict=True)]),
        "baseline": baseline_rows(first["base"], first["dataset"], rows, read_input, read_pilot_episodes),
    }


def attention_data(read_input):
    rows = {}
    for base in BASES:
        directory = OUT / "attention" / base
        equality, timing, failed = {}, defaultdict(list), defaultdict(set)
        timing_stack = None
        for precision in ("float32", "bfloat16"):
            trials = [read_input(path) for path in sorted((directory / "equality" / precision).glob("*.json"))]
            if trials:
                equality[precision] = {"prefixes": len(trials), "suffixes_per_prefix": trials[0]["suffixes"],
                                       "prefix_tokens": dict(Counter(t["prefix_tokens"] for t in trials)),
                                       "max_abs_logit": max(t["max_abs_logit"] for t in trials),
                                       "mean_abs_logit": mean(t["mean_abs_logit"] for t in trials),
                                       "argmax_matches": sum(t["argmax_matches"] for t in trials)}
        for path in sorted((directory / "timing").glob("*.json")):
            saved = read_input(path)
            stack = {key: value for key, value in saved["inference_stack"].items() if key != "load_seconds"}
            if timing_stack is None:
                timing_stack = stack
            assert stack == timing_stack, f"Incompatible attention timing stack in {path}"
            key = saved["method"], saved["prefix_tokens"], saved["width"]
            if saved.get("failure"):
                failed[saved["method"], saved["prefix_tokens"]].add(saved["width"])
            else:
                timing[key].append(saved["seconds_per_step"])
        cells = [{"method": method, "prefix_tokens": length, "width": width, **spread(timing[method, length, width])}
                 for method, length, width in sorted(timing)]
        fits = {}
        for method in ("stock", "shared"):
            complete = [c for c in cells if c["method"] == method and c["repeats"] == 3]
            x = np.array([[1, c["width"] * 256, c["width"] * c["prefix_tokens"]] for c in complete])
            if len(complete) >= 3 and np.linalg.matrix_rank(x) == 3:
                coefs, _, _, _ = np.linalg.lstsq(x, np.array([c["median"] for c in complete]), rcond=None)
                fits[method] = {"intercept": float(coefs[0]), "b_times_private": float(coefs[1]),
                                "b_times_prefix": float(coefs[2]), "cells": len(complete)}
        if cells or equality or failed:
            memory_failures = []
            for (method, length), widths in sorted(failed.items()):
                matching = [c for c in cells if c["method"] == method and c["prefix_tokens"] == length]
                memory_failures.append({
                    "method": method, "prefix_tokens": length, "failed_widths": sorted(widths),
                    "largest_width_measured": max((c["width"] for c in matching), default=None),
                    "largest_width_complete": max((c["width"] for c in matching if c["repeats"] == 3),
                                                  default=None),
                })
            rows[base] = {"logits": equality, "timing": cells, "fits": fits,
                          "out_of_memory": memory_failures}
    return rows


def speculation_data(read_input):
    directory = OUT / "speculation"
    if not all((directory / f"{mode}.json").is_file() for mode in ("off", "on")):
        return None
    off, on = [read_input(directory / f"{mode}.json") for mode in ("off", "on")]
    assert off["stack"] == {key: value for key, value in on["stack"].items() if key != "speculative_config"}
    matched = []
    for first, second in zip(off["repeats"], on["repeats"], strict=True):
        matches = []
        for a, b in zip(first["calls"], second["calls"], strict=True):
            assert a["prompt_ids"] == b["prompt_ids"] and a["seed"] == b["seed"]
            matches.append(a["completion_ids"] == b["completion_ids"])
        matched.append({"equal": sum(matches), "total": len(matches)})
    return {"off_tok_s": spread([r["tokens"] / r["seconds"] for r in off["repeats"]]),
            "on_tok_s": spread([r["tokens"] / r["seconds"] for r in on["repeats"]]), "matches": matched}


def training_data(read_input):
    directory = OUT / "training"
    output = {"updates": []}
    output["evaluation"] = {}
    replay_path = directory / "card_replay_diagnosis.json"
    if replay_path.is_file():
        output["card_replay_diagnosis"] = read_input(replay_path)
    replay_dir = directory / "replay"
    output["replay"] = {path.stem: read_input(path) for path in sorted(replay_dir.glob("*.json"))}
    replay = output["replay"]
    if all(key in replay for key in ("T1_cache_update_1", "T1_cache_update_2", "T1_dtype_bfloat16", "T1_dtype_float32")):
        contexts = [(str(step), row) for step in (1, 2) for row in replay[f"T1_cache_update_{step}"]["contexts"]]
        dtype_errors = {}
        for dtype in ("bfloat16", "float32"):
            scores = {(step, row["problem"], row["action"]): row["logprob"] for step, rows in
                      replay[f"T1_dtype_{dtype}"]["updates"].items() for row in rows}
            dtype_errors[dtype] = [abs(scores[step, row["problem"], row["action"]] - row["saved_logprob"])
                                   for step, row in contexts]
        output["t1_replay_diagnosis"] = {
            "contexts": len(contexts), "exact_chat_ids": sum(row["chat_template_ids_match"] for _, row in contexts),
            "identical_cold_warm": sum(row["cache_cold"]["logprob"] == row["cache_warm"]["logprob"]
                                       for _, row in contexts),
            "custom_logits_processors": [processor for step in (1, 2)
                                         for processor in replay[f"T1_cache_update_{step}"]["logits_processors"]],
            "fp32_closer": sum(high < low for low, high in zip(*dtype_errors.values(), strict=True)),
            "mean_dtype_error": {dtype: mean(errors) for dtype, errors in dtype_errors.items()},
            "single_sequence_replay_differs": sum(row["cache_cold"]["logprob"] != row["saved_logprob"]
                                                  for _, row in contexts),
        }
    for task in ("T1", "T2", "T4", "T5"):
        for step in (1, 2):
            case = directory / task / f"update_{step}"
            if not (case / "summary.json").is_file():
                continue
            update = read_input(case / "summary.json")
            if task == "T5":
                raw = read_input(OUT / "t5" / BASES[0] / f"train{step}.json")
                update["rollout_seconds"] = raw["timing"][0]["phase_seconds"]
            else:
                raw = read_input(case / "rollout.json")
                update["rollout_seconds"] = raw["phase_seconds"]
            output["updates"].append(update)
        if task == "T5":
            continue
        path = directory / task / "evaluation_16.json"
        if path.is_file():
            raw = read_input(path)
            rows = raw["rows"]
            output["evaluation"][task] = {"items": len(rows), "accuracy": mean(r["merge"]["em"] for r in rows),
                                         "f1": mean(r["merge"]["f1"] for r in rows),
                                         "accuracy_intervals": accuracy_intervals(rows, "problem", ("em", "f1")),
                                         "parse": mean(r["merge"]["parsable"] for r in rows),
                                         "load_seconds": raw["load_seconds"], "rollout_seconds": raw["phase_seconds"],
                                         "adapter": raw["adapter"]}
    return output


def t5_timeout_progress(read_input):
    path = OUT / "t5/qwen35_9b/timeout_progress.json"
    private = ROOT / "data/browsecomp_plus/runs/qwen35_9b/smoke"
    repeat = private / "repeat0.json"
    if not path.is_file() and repeat.is_file():
        saved = read(repeat)
        rows = []
        for row in saved["rows"]:
            phases = row["phases"]
            item = {"query_id": row["problem"]}
            for name, calls, tools in (
                ("I0-tool", phases.get("reference", []), row["reference_tools"]["tool_requests"]),
                ("I6", [c for phase, calls in phases.items() if phase != "reference" for c in calls],
                 sum(a["tool_requests"] for a in row["attempts"])),
            ):
                if calls and (name == "I0-tool" or phases.get("merge")):
                    item[name] = {
                        "tool_calls": tools, "call_span_seconds": max(c["end"] for c in calls)
                        - min(c["start"] for c in calls),
                        **{key: sum(c[key] for c in calls)
                           for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")},
                    }
            rows.append(item)
        timings = {"I0-tool": saved["phase_seconds"]["reference"], "I6": saved["phase_seconds"]["pipeline"]}
        counts = {name: sum(name in item for item in rows) for name in timings}
        write_json(path, {
            "repeat": saved["repeat"], "counts": counts,
            "amortized_seconds_per_query": {name: seconds / counts[name] for name, seconds in timings.items()},
            "rows": rows, "saved": [local(p) for p in sorted(private.glob("*.json"))],
            "input_sha256": {local(repeat): hash_file(repeat)},
        })
    return read_input(path) if path.is_file() else None


def t5_data(read_input, record_input):
    directory = OUT / "t5"
    recall = directory / "bm25_recall.json"
    results = {}
    for base in BASES:
        for case in ("smoke", "evaluation"):
            path = directory / base / f"{case}.json"
            if not path.is_file():
                continue
            saved = read_input(path)
            rows = saved["rows"]
            timing = saved["timing"]
            speed = [row["phase_seconds"]["pipeline"] for row in timing]
            data = {"items": len(rows), "width": saved["width"], "source": local(path),
                    "K": dict(sorted(Counter(row["K"] for row in rows).items())),
                    "redo_share": mean(row["redo"] for row in rows),
                    "card_parse": mean(row["card_parse"] for row in rows),
                    "pipeline_seconds": spread(speed), "case": case, "base": base,
                    "judge_seconds": saved["judge_seconds"], "judge_load_seconds": saved["judge_load_seconds"],
                    "policy_load_seconds": saved["policy_load_seconds"],
                    "parts_cpu_seconds": timing[0]["phase_seconds"].get("tool_cpu"),
                    "official_full_set": False, "judge": saved["judge"], "paper_judge": saved["paper_judge"],
                    "phases": {}, "rows": {},
                    "accuracy_intervals": accuracy_intervals(rows, "query_id", ("em", "normalized_exact_match"))}
            judge_calls = [row[phase]["judge_call"] for row in rows for phase in ("merge", "reference") if phase in row]
            data["judge_tokens"] = {key: sum(call[key] for call in judge_calls)
                                    for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}
            for phase in timing[0]["phase_seconds"]:
                phases = [row["phase_seconds"].get(phase, 0) for row in timing]
                stats = spread(phases)
                for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens"):
                    stats[key] = sum(call[key] for row in rows for call in row["phases"].get(phase, ()))
                data["phases"][phase] = stats
            data["swarm_speed"] = spread([
                sum(count for phase, count in row["completion_tokens"].items() if phase != "reference")
                / row["phase_seconds"]["pipeline"] for row in timing])
            for phase in ("merge", "reference"):
                outcomes = [row[phase] for row in rows if phase in row]
                if outcomes:
                    data["rows"][phase] = {
                        **{key: mean(row[key] for row in outcomes)
                           for key in ("em", "normalized_exact_match", "judge_parsable", "parsable", "tool_calls")},
                        **{key: mean(row[key] for row in outcomes if row[key] is not None)
                           if any(row[key] is not None for row in outcomes) else None
                           for key in ("evidence_open_share", "gold_open_share")},
                    }
            if "reference" in data["rows"]:
                reference = [row["phase_seconds"]["reference"] for row in timing]
                data["reference_speed"] = spread([row["completion_tokens"]["reference"] / elapsed
                                                   for row, elapsed in zip(timing, reference, strict=True)])
                data["time_ratio"] = spread([a / b for a, b in zip(reference, speed, strict=True)])
                phase = timing[0]["phase_seconds"]
                parts = [seconds for key, seconds in phase.items() if key.startswith("parts:")]
                sigma = sum(phase.get(key, 0) for key in ("plan", "check", "merge")) / mean(parts)
                data["sigma"] = sigma
                if saved["width_g"]:
                    g = median(saved["width_g"])
                    rounds = 1 + data["redo_share"]
                    data["width_g"] = spread(saved["width_g"])
                    data["predicted_ratio"] = mean(row["K"] / (g * rounds + sigma) for row in rows)
            results[f"{base}/{case}"] = data
    holds, failures = {}, []
    for path, start, end in gpu_holds(ROOT / "logs", "browsecomp_smoke_*.log"):
        holds[path.stem] = (end - start).total_seconds()
        record_input(path)
        prefix = f"[gpu_run {end:%Y-%m-%dT%H:%M:%SZ}] done rc="
        line = next(line for line in reversed(path.read_text().splitlines()) if line.startswith(prefix))
        code = int(line.removeprefix(prefix).split(":", 1)[0])
        if code:
            failures.append({"log": local(path), "exit_code": code})
    if recall.is_file():
        raw = read_input(recall)
        saved_recall = {key: raw[key] for key in ("items", "mean_recall", "method", "split_sha256")}
    else:
        saved_recall = None
    return {"recall": saved_recall, "cells": results, "holds": holds, "failed_links": failures,
            "timeout_progress": t5_timeout_progress(read_input),
            "locked_seconds": sum(holds.values())}


def gather():
    inputs = {}
    pilot_episodes = {}

    def record_input(path):
        inputs[local(path)] = hash_file(path)

    def read_input(path):
        record_input(path)
        return read(path)

    def read_pilot_episodes(path):
        if path not in pilot_episodes:
            # The MuSiQue widths use the same pilot files. Keep just the fields used in the report.
            fields = ("problem", "em", "completion_tokens", "wall_seconds")
            pilot_episodes[path] = [{key: episode[key] for key in fields}
                                    for episode in read_input(path)["episodes"]]
        return pilot_episodes[path]

    protocol = []
    amendment_07c = {table: [] for table in ("where_t1_loses", "plan_fallback", "serial_share")}
    qa_records = {item.id: item for item in load_problems("musique", "dev")}

    def analyze(repeats):
        for table, row in cpu_cell(repeats, qa_records).items():
            amendment_07c[table].append(row)

    for base in BASES:
        for dataset in CELLS:
            widths = (WIDTH, 4, 8) if (base, dataset) == (BASES[0], "musique") else (WIDTH,)
            for width in widths:
                cell = protocol_data(OUT / "protocol" / base / dataset / f"b{width}", read_input, read_pilot_episodes, analyze)
                if cell:
                    protocol.append(cell)
    offline = {path.stem: read_input(path) for path in sorted((OUT / "offline").glob("*.json"))}
    attention = attention_data(read_input)
    speculation = speculation_data(read_input)
    training = training_data(read_input)
    t5 = t5_data(read_input, record_input)
    if not protocol and not any(attention.values()) and not t5["recall"]:
        return None
    holds = {}
    training["failed_links"] = []
    for path, start, stop in gpu_holds(ROOT / "logs", "smoke_v2_*.log"):
        log = path.read_text()
        events = [line for line in log.splitlines() if line.startswith("[gpu_run ")]
        from hashlib import sha256

        holds[path.stem] = {"locked_seconds": (stop - start).total_seconds(),
                            "lock_events_sha256": sha256("\n".join(events).encode()).hexdigest()}
        if "_train_" in path.stem:
            prefix = f"[gpu_run {stop:%Y-%m-%dT%H:%M:%SZ}] done rc="
            end = next(event for event in reversed(events) if event.startswith(prefix))
            exit_code = int(end.removeprefix(prefix).split(":", 1)[0])
            if exit_code:
                reason = "GPU out of memory" if "torch.OutOfMemoryError" in log else "See job log"
                training["failed_links"].append({"log": local(path), "exit_code": exit_code, "reason": reason})
        inputs[local(path)] = hash_file(path)
    scripts = {local(path): hash_file(path) for pattern in ("ours_v2*.py", "browsecomp_*.py", "policy.py")
               for path in sorted((ROOT / "code/swarm").glob(pattern))}
    if protocol:
        for source in ("data/raw/musique_dev.jsonl", "data/musique/dev.jsonl"):
            record_input(ROOT / source)
        amendment_07c["timing"] = timing_tables(read_input)
        amendment_07c["locked_seconds"] = 0
        for path, start, stop in gpu_holds(ROOT / "logs", "matched_07c_*.log"):
            amendment_07c["locked_seconds"] += (stop - start).total_seconds()
            record_input(path)
    if training["replay"]:
        record_input(ROOT / "data/musique/train.jsonl")
        for task in ("T1", "T2", "T4"):
            record_input(ROOT / "adapters/smoke_v2/qwen35_9b" / task / "update_1/adapter_model.safetensors")
    measured_probes = [r["probe"] for r in offline.values() if r.get("probe")]
    return {"protocol": protocol, "offline": offline, "attention": attention, "speculation": speculation,
            "training": training, "t5": t5, "holds": holds, "amendment_07c": amendment_07c if protocol else {},
            "probe_comparisons": {"cells": len(measured_probes), "slower_than_judge": sum(
                r["seconds_per_probe"] > r["seconds_per_judge"] for r in measured_probes)},
            "tested_lock_seconds": sum(h["locked_seconds"] for h in holds.values()),
            "input_sha256": inputs, "script_sha256": scripts}


def fmt(value, digits=4):
    return "pending" if value is None else f"{value:.{digits}g}"


def fmt_spread(value):
    if value["repeats"] < 3:
        return f"pending ({value['repeats']}/3 repeats)"
    return f"{fmt(value['median'])} [{fmt(value['min'])}, {fmt(value['max'])}], {value['repeats']} repeats"


def fmt_interval(value):
    low, high = value["ci95"]
    return f"{fmt(value['mean'])} [{fmt(low)}, {fmt(high)}]"


def render(data):
    lines = ["# OURS v2 smoke", "",
             f"Amendments 07 and 07a used {data['tested_lock_seconds'] / 3600:.3f} of 11 GPU-hours.",
             "Per-cell inputs, hashes and measurements are in [report_data.json](results/report_data.json).",
             "", "## S2 protocol", "",
             "| Base | Dataset | B | Items | EM | reference: one agent EM | K counts | Card parse | Final parse | Redo | Swarm tok/s | reference: one agent tok/s | Time ratio (mixed batching) | Predicted ratio |",
             "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|---:|"]
    for c in data["protocol"]:
        ks = ", ".join(f"{k}={num}" for k, num in c["k"].items())
        intervals = c["accuracy_intervals"]["em"]
        lines.append(f"| {c['base']} | {c['dataset']} | {c['width']} | {c['items']} | {fmt_interval(intervals['I6'])} |"
                     f" {fmt_interval(intervals['reference'])} | {ks} | {fmt(c['card_parse'])} | {fmt(c['merge_parse'])} |"
                     f" {fmt(c['redo_share'])} | {fmt_spread(c['pipeline_tok_s'])} | {fmt_spread(c['reference_tok_s'])} |"
                     f" {fmt_spread(c['time_ratio'])} | {fmt(c['prediction'])} |")
    complete = {(r["base"], r["dataset"]) for r in data["protocol"] if r["width"] == WIDTH}
    pending = [f"{base}/{dataset}" for base in BASES for dataset in CELLS if (base, dataset) not in complete]
    if pending:
        lines += ["", "Pending protocol cells are " + ", ".join(pending) + "."]
    lines += ["", "Width two is ineligible on T1 because the task uses four evidence shares."]
    lines += ["A28 uses any prefix hit for the S2 plumbing gate. Reuse of sampled attempt tokens is measured separately."]
    for c in data["protocol"]:
        k_g = ", ".join(f"{width}={fmt_spread(g)}" for width, g in c["width_g"].items())
        lines += ["", f"### {c['base']} / {c['dataset']} / B={c['width']}", "",
                  f"Mean part rounds {fmt(c['part_rounds'])}. Sigma {fmt(c['sigma'])}. Width ratios {k_g or 'pending'}.",
                  f"Swarm seconds per task {fmt_spread(c['pipeline_seconds_per_task'])}. "
                  f"reference: one agent seconds per task {fmt_spread(c['reference_seconds_per_task'])}.",
                  f"Model loading took {fmt(c['model_load_seconds'])} seconds.",
                  f"Paired EM difference {fmt_interval(c['accuracy_intervals']['em']['paired_difference'])}.",
                  f"Probe cache hit {fmt(c['probe_any_cache_hit'])}. Hits past the original part prompt "
                  f"{fmt(c['probe_attempt_tail_cache_hit'])}. Mean fraction of the attempt prefix cached "
                  f"{fmt(c['probe_mean_attempt_prefix_cache_ratio'])}. Cache block size {fmt(c['cache_block_size'])} tokens.",
                  f"Part cut {fmt(c['parts_cut'])}. Merge cut {fmt(c['merge_cut'])}. Cards clipped {fmt(c['card_cut'])}. "
                  f"Reference parse {fmt(c['reference_parse'])}. Mean distinct attempts per part "
                  f"{fmt(c['mean_distinct_attempts_per_part'])}. Plan status {c['plan_status']}.",
                  "", "| Phase | Calls | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |",
                  "|---|---:|---:|---:|---:|---:|"]
        for phase, row in c["phase"].items():
            label = "reference: one agent" if phase == "reference" else phase
            lines.append(f"| {label} | {row['calls']} | {row['prompt_tokens']} | {row['cached_prompt_tokens']} |"
                         f" {row['completion_tokens']} | {fmt(row['wall_seconds'])} |")
        if c["matharena"]:
            lines += ["", f"Checker counts {c['matharena']}."]
        lines += ["", "| Saved pilot row | Matched items | EM | Completion tokens | Mean episode seconds |",
                  "|---|---:|---:|---:|---:|"]
        for arm in ("I0", "I0-think-long", "I1", "I5"):
            row = c["baseline"].get(arm)
            if row:
                lines.append(f"| [{arm}]({row['source']}) | {row['matched']} | {fmt(row['em'])} |"
                             f" {row['completion_tokens']} | {fmt(row['mean_episode_seconds'])} |")
            else:
                lines.append(f"| {arm} | pending | | | |")
    if tables := data["amendment_07c"]:
        lines += ["", "## Amendment 07c saved-rollout analysis", "", "### Where T1 loses", "",
                  "The first attempt is the earliest slot for each hop-bearing part. A right card contains the"
                  " registered hop entity or answer under normalized string matching.", "",
                  "| Base | Hop parts | Right first | Right kept | Right at least once | Right attempts passing s0 ≥ 0.5 | Wrong attempts passing s0 ≥ 0.5 | Right by round |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for row in tables["where_t1_loses"]:
            parts, passing = row["parts"], row["passing"]
            by_round = ", ".join(f"{r}: {fmt(v['share'])} ({v['count']})" for r, v in row["rounds"].items())
            first, kept, any_right = (fmt(parts[k]["share"]) for k in ("first", "kept", "any"))
            right, wrong = (f"{fmt(passing[k]['share'])} ({passing[k]['count']})" for k in ("right", "wrong"))
            lines.append(f"| {row['base']} | {parts['first']['count']} | {first} | {kept} | {any_right} | {right} | {wrong} | {by_round} |")
        lines += ["", "| Base | Hop parts with right kept cards | Tasks | Merge EM | reference: one agent EM |",
                  "|---|---|---:|---:|---:|"]
        for row in tables["where_t1_loses"]:
            for key, cell in row["outcome"].items():
                label = "All" if key == "all_hops_right" else "Other tasks"
                lines.append(f"| {row['base']} | {label} | {cell['items']} | {fmt(cell['merge_em'])} | {fmt(cell['reference_em'])} |")
        reasons = ("cut at cap", "no part delimiter", "missing acceptance questions", "more parts than B", "other")
        lines += ["", "### Plan parse failures", "",
                  "Counts cover failed plan calls across saved repeats, including retries. The Qwen rows cover fallback"
                  " tasks. The Gemma rows cover all tasks. Cut takes precedence and the part delimiter is a JSON array.", "",
                  "| Base | Dataset | Task runs | Failed calls | Cut at cap | No part delimiter | Missing acceptance questions | More parts than B | Other |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in tables["plan_fallback"]:
            counts = " | ".join(str(row["reasons"].get(reason, 0)) for reason in reasons)
            lines.append(f"| {row['base']} | {row['dataset']} | {row['items']} | {row['failed_calls']} | {counts} |")
        lines += ["", "### Serial token share", "",
                  "| Base | Dataset | B | Plan and merge tokens | Reference tokens | Plan and merge / reference | Merge tokens per task |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in tables["serial_share"]:
            lines.append(f"| {row['base']} | {row['dataset']} | {row['width']} | {row['plan_plus_merge_tokens']} |"
                         f" {row['reference_tokens']} | {fmt(row['plan_merge_share'])} | {fmt(row['merge_tokens_per_task'])} |")
        lines += ["", "### Matched timing", "",
                  f"Amendment 07c used {tables['locked_seconds'] / 3600:.3f} of 1.5 GPU-hours.",
                  "The saturated reference is copied from repeat 0. The serial reference replays those exact"
                  " input IDs, caps and seeds. Each serial arm starts with a cleared prefix cache."
                  " The swarm uses the saved seeds, caps and prompt construction."
                  " Newly sampled plans and cards can change downstream prompts. The decode probe compares"
                  " a 32-token burst at one versus 16 sequences per task in each mode."]
        if timing := tables["timing"]:
            lines += ["", "| Base | Dataset | Mode | Items | Swarm EM (timing rerun) | Reference EM | Swarm tasks/h | Reference tasks/h | Reference / swarm time | K | g | E[R] | σ | K / (g × E[R] + σ) |",
                      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for row in timing:
                fields = ("swarm_em", "reference_em", "swarm_tasks_per_hour", "reference_tasks_per_hour", "time_ratio",
                          "K", "g", "part_rounds", "sigma", "predicted_ratio")
                base, dataset, mode, n = (row[k] for k in ("base", "dataset", "mode", "items"))
                lines.append(f"| {base} | {dataset} | {mode} | {n} | " + " | ".join(fmt(row[k]) for k in fields) + " |")
            partial = [row for row in timing if row["mode"] == "saturated" and row["serial_items_saved"] < row["items"]]
            if partial:
                progress = ", ".join(f"{row['base']} {row['dataset']} ({row['serial_items_saved']}/{row['items']})"
                                     for row in partial)
                lines += ["", f"Incomplete serial timing checkpoints on disk for {progress}."]
            if serial := [row for row in timing if row["mode"] == "serial"]:
                lines += ["", "| Base | Dataset | Swarm median s/task | Reference median s/task | Median ratio | Swarm mean s/task | Reference mean s/task | Mean ratio | Swarm tok/s | Reference tok/s |",
                          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
                for row in serial:
                    fields = ("swarm_median_seconds_per_task", "reference_median_seconds_per_task", "median_time_ratio",
                              "swarm_mean_seconds_per_task", "reference_mean_seconds_per_task", "time_ratio",
                              "swarm_tok_s", "reference_tok_s")
                    lines.append(f"| {row['base']} | {row['dataset']} | " + " | ".join(fmt(row[k]) for k in fields) + " |")
            lines += ["", "| Base | Dataset | Mode | Plan seconds | Part round 1 seconds | Part round 2 seconds | Check seconds | Merge seconds | Reference seconds |",
                      "|---|---|---|---:|---:|---:|---:|---:|---:|"]
            for row in timing:
                phase_fields = ("plan", "parts:1", "parts:2", "check", "merge", "reference")
                phases = " | ".join(fmt(row["phase_seconds"][key]) for key in phase_fields)
                lines.append(f"| {row['base']} | {row['dataset']} | {row['mode']} | {phases} |")
    lines += ["", "## S1 shared-prefix attention", ""]
    for base, result in data["attention"].items():
        lines += [f"### {base}", "", "| Dtype | Prefixes | Suffixes per prefix | Max logit delta | Argmax matches |",
                  "|---|---:|---:|---:|---:|"]
        for dtype, row in result["logits"].items():
            lines.append(f"| {dtype} | {row['prefixes']} | {row['suffixes_per_prefix']} | {fmt(row['max_abs_logit'])} |"
                         f" {row['argmax_matches']} |")
        lines += ["", "| Method | Prefix tokens | Width | Seconds per step |", "|---|---:|---:|---|"]
        memory_failures = {(row["method"], row["prefix_tokens"], width)
                           for row in result["out_of_memory"] for width in row["failed_widths"]}
        for c in result["timing"]:
            key = c["method"], c["prefix_tokens"], c["width"]
            timing = (f"GPU out of memory ({c['repeats']}/3 successful repeats)"
                      if key in memory_failures else fmt_spread(c))
            lines.append(f"| {c['method']} | {c['prefix_tokens']} | {c['width']} | {timing} |")
        for method, fit in result["fits"].items():
            lines += ["", f"{method} fit on {fit['cells']} cells gives intercept {fmt(fit['intercept'])},"
                       f" b×private coefficient {fmt(fit['b_times_private'])}, and b×prefix coefficient"
                       f" {fmt(fit['b_times_prefix'])}."]
        for row in result["out_of_memory"]:
            lines += ["", f"{row['method']} at prefix {row['prefix_tokens']} ran out of memory at width"
                       f" {row['failed_widths']}. Largest width with any successful repeat"
                       f" {fmt(row['largest_width_measured'])}. Largest width with three successful repeats"
                       f" {fmt(row['largest_width_complete'])}."]
        lines.append("")
    lines += ["## M2, M3 and S4", "", "S4 values are scalar advantage-noise proxies.", ""]
    for family, c in data["offline"].items():
        fit = c["fit"]
        weights = ", ".join(fmt(w) for w in fit["weights"])
        lines += [f"### {family}", "",
                  f"Fitted weights [{weights}], m={fmt(fit['m'])}, Brier {fmt(c['brier'])}, "
                  f"constant Brier {fmt(c['constant_brier'])}. Optimizer convergence {fit['converged']}.", "",
                  "| Bin | Items | Mean prediction | Observed accuracy |", "|---|---:|---:|---:|"]
        for b in c["reliability"]:
            lines.append(f"| {b['bin']} | {b['count']} | {fmt(b['mean_h'])} | {fmt(b['mean_Y'])} |")
        lines += ["", "| Concurrent slots | Team variance | Residual square | Fitted c | At c=1 | At fitted c |",
                  "|---|---:|---:|---:|---:|---:|"]
        for n, row in c["noise"].items():
            lines.append(f"| {n} | {fmt(row['team'])} | {fmt(row['outcome_residual'])} | {fmt(row['c'])} |"
                         f" {fmt(row['c1'])} | {fmt(row['at_fit'])} |")
        if row := c.get("qa_parts"):
            lines += ["", f"T1 part ROC AUC of s0 {fmt(row['s0_roc_auc'])}, fitted s {fmt(row['s_roc_auc'])},"
                       f" and wrong parts passing {fmt(row['wrong_share_passing'])}."]
        if row := c["probe"]:
            lines += ["", f"{row['questions']} paired questions. Sign agreement {fmt(row['sign_agreement'])},"
                       f" Spearman {fmt(row['spearman'])}, probe seconds per check {fmt(row['seconds_per_probe'])},"
                       f" and separate judge seconds per check {fmt(row['seconds_per_judge'])}."]
        lines.append("")
    comparisons = data["probe_comparisons"]
    if comparisons["cells"]:
        lines += [f"The probe took more seconds per check than the separate judge in "
                  f"{comparisons['slower_than_judge']} of {comparisons['cells']} measured cells.", ""]
    lines += ["## M7 merge prompt lookup", ""]
    if spec := data["speculation"]:
        matches = sum(row["equal"] for row in spec["matches"])
        total = sum(row["total"] for row in spec["matches"])
        lines += [f"Speculation off {fmt_spread(spec['off_tok_s'])} tok/s and on {fmt_spread(spec['on_tok_s'])} tok/s.",
                  f"Identical token outputs {matches}/{total}."]
    else:
        lines += ["Pending."]
    lines += ["", "## S5 training", "",
              "| Task | Update | Items | Tokens | Policy loss | Head NLL | Mean absolute log-probability delta | Max absolute log-probability delta | GPU update seconds |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for update in data["training"]["updates"]:
        label = f"{update['update']} (before the fix)" if update["task"] in ("T2", "T4") else update["update"]
        lines.append(f"| {update['task']} | {label} | {update['items']} | {update['trained_tokens']} |"
                     f" {fmt(update['policy_loss_sum'])} | {fmt(update['head_nll'])} |"
                     f" {fmt(update['mean_abs_sampling_logprob_delta'])} |"
                     f" {fmt(update['max_abs_sampling_logprob_delta'])} | {fmt(update['gpu_seconds'])} |")
    diagnosis = data["training"].get("card_replay_diagnosis", {})
    affected = [f"{update['task']} update {update['update']}" for update in data["training"]["updates"]
                if "forced_card_tokens_replayed" not in update
                and diagnosis.get(f"{update['task']}/{update['update']}", {}).get("worst_token_forced")]
    if affected:
        lines += ["", f"The largest log-probability deltas for {', '.join(affected)} occurred at the forced card"
                  " closing delimiter. The serving sampler assigned those tokens probability one and the training"
                  " replay used unmasked logits. The saved adapter evaluations used those updates."]
    lines += ["", "### A28 forward-only replay", ""]
    replay = data["training"]["replay"]
    if any("_update_" in key and "cache" not in key for key in replay):
        lines += ["| Task | Update | Tokens replayed | Forced tokens | Mean absolute delta | Maximum absolute delta |",
                  "|---|---:|---:|---:|---:|---:|"]
        for task in ("T1", "T2", "T4"):
            for step in (1, 2):
                if row := replay.get(f"{task}_update_{step}"):
                    lines.append(f"| {task} | {step} | {row['completion_tokens']} | {row['forced_tokens']} |"
                                 f" {fmt(row['mean_abs_delta'])} | {fmt(row['max_abs_delta'])} |")
    if any(key.startswith("T1_cache_update") for key in replay):
        lines += ["", "The cache test scores the saved target token at its exact saved prefix. The dtype comparison"
                  " uses the same Transformers PyTorch delta-rule reference in both precisions.", "",
                  "| T1 update | Problem | Action | Token position | Saved vLLM log p | Training BF16 log p | Reference BF16 log p | Reference FP32 log p | Cold vLLM log p (cached tokens) | Warm vLLM log p (cached tokens) | Exact chat IDs |",
                  "|---|---|---|---:|---:|---:|---:|---:|---|---|---|"]
        for step in (1, 2):
            stage = replay.get(f"T1_cache_update_{step}", {})
            dtype = {name: {(r["problem"], r["action"]): r["logprob"] for r in
                            replay.get(f"T1_dtype_{name}", {}).get("updates", {}).get(str(step), ())}
                     for name in ("bfloat16", "float32")}
            for row in stage.get("contexts", ()):
                rkey = row["problem"], row["action"]
                low, high = (fmt(dtype[name].get(rkey)) for name in ("bfloat16", "float32"))
                cold, warm = (f"{fmt(row[k]['logprob'])} ({row[k]['cached_prompt_tokens']})"
                              for k in ("cache_cold", "cache_warm"))
                lines.append(f"| {step} | {rkey[0]} | {rkey[1]} | {row['token_index']} | {fmt(row['saved_logprob'])} |"
                             f" {fmt(row['hf_bfloat16_logprob'])} | {low} | {high} | {cold} | {warm} | {row['chat_template_ids_match']} |")
    if diagnosis := data["training"].get("t1_replay_diagnosis"):
        n = diagnosis["contexts"]
        errors = diagnosis["mean_dtype_error"]
        lines += ["", f"The chat template reproduced the full saved token sequence in {diagnosis['exact_chat_ids']}/{n} "
                  f"contexts. Cold and warm vLLM scores were identical in {diagnosis['identical_cold_warm']}/{n}. "
                  f"The sampler used {len(diagnosis['custom_logits_processors'])} custom logits processors. "
                  f"FP32 moved the reference closer in {diagnosis['fp32_closer']}/{n} contexts. Its mean distance from "
                  f"the rollout was {fmt(errors['float32'])}, versus {fmt(errors['bfloat16'])} in BF16. "
                  f"The isolated vLLM forwards differed from the live batch in {diagnosis['single_sequence_replay_differs']}/{n} "
                  "contexts. The targeted checks left the cause unresolved. The recorded T1 updates stand."]
    if not replay:
        lines += ["GPU replay is pending."]
    for task, evaluation in data["training"]["evaluation"].items():
        lines += ["", f"The reloaded {task} adapter scored {fmt(evaluation['accuracy'])} EM and {fmt(evaluation['f1'])}"
                   f" F1 on {evaluation['items']} development problems."]
        if task in ("T2", "T4"):
            lines[-1] += " This two-update smoke scores the adapter from before the fix."
    for failure in data["training"]["failed_links"]:
        lines += ["", f"{failure['reason']} (exit {failure['exit_code']}). Job log `{failure['log']}`."]
    t5 = data["t5"]
    lines += ["", "## T5 BrowseComp-Plus smoke", "",
              f"Amendment 08 used {t5['locked_seconds'] / 3600:.3f} of 4 GPU-hours.",
              "All T5 tables use the registered local split. The accuracy judge is Qwen3.8-27B. "
              "The paper used GPT-4.1.",
              "A document counts as opened when either retrieval tool returns a text window from it."]
    for failure in t5["failed_links"]:
        lines += ["", f"T5 link exited {failure['exit_code']}. Job log `{failure['log']}`."]
    if progress := t5["timeout_progress"]:
        a, b = "I0-tool", "I6"
        lines += ["", f"The Qwen policy saved repeat {progress['repeat']} before its time limit. "
                  f"{a} completed {progress['counts'][a]} queries and {b} completed {progress['counts'][b]}. "
                  f"Batch wall time per completed query was {fmt(progress['amortized_seconds_per_query'][a])} s "
                  f"for {a} and {fmt(progress['amortized_seconds_per_query'][b])} s for {b}.",
                  "", "The local run saved " + ", ".join(f"`{name}`" for name in progress["saved"]) + ".",
                  "The per-query seconds span its first and last engine calls in the original batched rollout.",
                  "", "| Query ID | I0-tool seconds | Tool calls | Prompt tokens | Cached | Written | "
                  "I6 seconds | Tool calls | Prompt tokens | Cached | Written |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in progress["rows"]:
            cells = [f"`{row['query_id']}`"]
            for name in (a, b):
                values = row.get(name, {})
                cells.append(fmt(values.get("call_span_seconds")))
                cells.extend(str(values.get(key, "—")) for key in ("tool_calls", "prompt_tokens",
                                                                  "cached_prompt_tokens", "completion_tokens"))
            lines.append("| " + " | ".join(cells) + " |")
    if recall := t5["recall"]:
        lines += ["", f"BM25 used the query text on {recall['items']} development items.",
                  "", "| Relevance labels | Recall at 5 | Recall at 100 |", "|---|---:|---:|"]
        for label, values in recall["mean_recall"].items():
            lines.append(f"| {label} | {fmt(values['5'])} | {fmt(values['100'])} |")
    for name, cell in t5["cells"].items():
        lines += ["", f"### {name}", "",
                  f"{cell['items']} items at B={cell['width']}. K counts {cell['K']}. Redo share "
                  f"{fmt(cell['redo_share'])}. Parsable cards with a valid citation {fmt(cell['card_parse'])}.",
                  f"Policy loading took {fmt(cell['policy_load_seconds'])} seconds. "
                  f"Judge loading took {fmt(cell['judge_load_seconds'])} seconds. "
                  f"Judging took {fmt(cell['judge_seconds'])} seconds.",
                  "", "| Row | Qwen3.8 accuracy | Normalized EM | Mean tool calls | Gold docids opened | Tok/s |",
                  "|---|---:|---:|---:|---:|---|"]
        for phase, values in cell["rows"].items():
            label = "I6" if phase == "merge" else "reference: one agent"
            rate = cell["swarm_speed"] if phase == "merge" else cell["reference_speed"]
            metrics = cell["accuracy_intervals"]
            arm = "I6" if phase == "merge" else "reference"
            lines.append(f"| {label} | {fmt_interval(metrics['em'][arm])} | "
                         f"{fmt_interval(metrics['normalized_exact_match'][arm])} |"
                         f" {fmt(values['tool_calls'])} | {fmt(values['gold_open_share'])} | {fmt_spread(rate)} |")
        if "time_ratio" in cell:
            lines += ["", f"Measured time ratio {fmt_spread(cell['time_ratio'])}. "
                      f"Predicted time ratio {fmt(cell.get('predicted_ratio'))}."]
        lines += ["", "| Phase | Prompt tokens | Cached prompt tokens | Completion tokens | Seconds |",
                  "|---|---:|---:|---:|---|"]
        for phase, amounts in cell["phases"].items():
            label = "reference: one agent" if phase == "reference" else phase
            lines.append(f"| {label} | {amounts['prompt_tokens']} | {amounts['cached_prompt_tokens']} |"
                         f" {amounts['completion_tokens']} | {fmt_spread(amounts)} |")
        judged = cell["judge_tokens"]
        lines.append(f"| Scoring judge | {judged['prompt_tokens']} | {judged['cached_prompt_tokens']} |"
                     f" {judged['completion_tokens']} | {fmt(cell['judge_seconds'])} |")
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    if data is None:
        return
    # Compare the same representation that is stored on disk, including JSON object keys.
    data = json.loads(json.dumps(data, allow_nan=False))
    path = ROOT / "results/report_data.json"
    prior = read(path) if path.is_file() else {}
    if prior.get("smoke_v2") != data:
        write_json(path, {**prior, "smoke_v2": data})
        report = ROOT / "SMOKE_V2_REPORT.md"
        report.write_text(render(data))


if __name__ == "__main__":
    guarded(main)
