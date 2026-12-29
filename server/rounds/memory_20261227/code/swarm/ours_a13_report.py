"""Build the Amendment 13 report and machine-readable cells from saved outputs."""

from re import IGNORECASE, search
from statistics import mean

from .information import Bootstrap
from .ours_a13 import ARMS, BUDGET, D0_CELLS, GEMMA, OUT, PRIOR, QWEN, row_file, used_seconds
from .ours_a15 import CAP as A15_CAP, OUT as A15, relay_breakdown, used_seconds as a15_seconds
from .ours_a16 import CAP as A16_CAP, OUT as A16
from .ours_a17 import CAP as A17_CAP, OUT as A17
from .ours_a18 import CAP as A18_CAP, OUT as A18, TASK_SECONDS_LIMIT, evaluation_timing, last_hop_in_card_text
from . import ours_a20_report as a20_report
from . import ours_a21_report as a21_report
from . import ours_a22_report as a22_report
from . import ours_a23_report as a23_report
from . import ours_a24_report as a24_report
from . import ours_a25_report as a25_report
from . import ours_a68_report as a68_report
from .ours_v3 import OUT as I7, problems, read, source
from .ours_v4_report import clustered, fmt, fraction, interval, proportion, scores
from .ours_v4_stage_a import ANNOTATION, annotations, hop_fact
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .smoke_budget import gpu_holds


def answerer_misses(rows, gold):
    earlier, off_board, other = 0, 0, 0
    for row in rows:
        board = row["waves"][-1]["board"]
        hops = gold[row["problem"]]
        if row["em"] or not any(hop_fact(card, hops[-1]) for card in board):
            continue
        answer = qa_normalize(row["answer"] or "")
        if any(answer in hop["aliases"] for hop in hops[:-1]):
            earlier += 1
        elif answer and any(answer == qa_normalize(card["value"]) for card in board):
            other += 1
        else:
            off_board += 1
    total = earlier + off_board + other
    return {"earlier_hop": fraction(earlier, total), "no_card_value": fraction(off_board, total),
            "another_card_value": fraction(other, total)}


def response_quality(rows):
    waves = [wave for row in rows for wave in row["waves"]]
    readers = [write["call"] for wave in waves for write in wave["readers"]]
    answerers = [wave["answerer"] for wave in waves if wave["answerer"]]
    return {
        "reader_cuts": fraction(sum(call["finish"] == "length" for call in readers), len(readers)),
        "answerer_cuts": fraction(sum(call["finish"] == "length" for call in answerers), len(answerers)),
        "unparsable_answers": fraction(sum(not row["parsable"] for row in rows), len(rows)),
    }


def gather():
    data = {"bases": {}, "inputs": {}, "scripts": {}}

    def record(path):
        entry = source(path)
        data["inputs"][entry["path"]] = entry["sha256"]

    def load(path):
        if not path.is_file():
            return None
        record(path)
        summary = read(path)
        for entry in summary.get("inputs", []):
            data["inputs"][entry["path"]] = entry["sha256"]
        for key in ("annotation", "rollout", "initial", "adapter_source"):
            if entry := summary.get(key):
                data["inputs"][entry["path"]] = entry["sha256"]
        return summary

    amend = ROOT / "amend/AMENDMENT_13_relay_direction.md"
    record(amend)
    record(ROOT / "amend/AMENDMENT_14_train_the_answerer.md")
    record(ROOT / "plan/train_v4pp.json")
    for name in ("ours_a13", "ours_a13_relay", "ours_a13_credit", "ours_a13_report", "ours_a13_train", "ours_a12", "ours_a42",
                 "ours_v4", "ours_v4_credit", "ours_v4_train", "ours_v4_report"):
        entry = source(ROOT / "code/swarm" / f"{name}.py")
        data["scripts"][entry["path"]] = entry["sha256"]
    items = problems()
    bootstrap = Bootstrap.create(p.id for p in items)
    for base, cells in D0_CELLS.items():
        path = OUT / base
        for logfile, _, _ in gpu_holds(ROOT / "logs", f"train_a13_{base}_*.log"):
            record(logfile)
        d0 = {name: row for name in cells if (row := load(path / "D0" / name / "summary.json"))}
        padding = load(path / "padding.json")
        adapter = load(ROOT / "results/adapter_a42" / base / "summary.json")
        if adapter:
            for entry in (*adapter["rollouts"], adapter["checkpoint"]):
                data["inputs"][entry["path"]] = entry["sha256"]
        critics = {refit.stem.removeprefix("critic_"): load(refit)
                   for refit in sorted((path / "O").glob("critic_*.json"))}
        oa_critics = {refit.stem.removeprefix("critic_"): load(refit)
                      for refit in sorted((path / "OA").glob("critic_*.json"))}
        arms = {}
        for arm in (*ARMS[base], "1A"):
            root = path if arm != "1A" else PRIOR / base
            updates = {str(u): row for u in range(1, 5)
                       if (row := load(root / arm / f"update_{u}" / "summary.json"))}
            arms[arm] = {
                "updates": updates,
                "steps_with_training_actions": {step: fraction(
                    sum(s["actions"] > 0 for s in row["optimizer_steps"]), len(row["optimizer_steps"]))
                    for step, row in updates.items()},
                "evaluations": {str(u): gates for u in (2, 4) if (
                    gates := {g: row for g in ("ungated", "gated")
                              if (row := load(root / arm / f"evaluation_{u}" / g / "summary.json"))})},
                "timing": {str(u): row for u in (2, 4)
                           if (row := load(root / arm / f"evaluation_{u}" / "timing.json"))},
                "policy_change": {str(u): row for u in (2, 4)
                                  if (row := load(root / arm / f"evaluation_{u}" / "policy_change.json"))},
                "injection": {str(u): row for u in (0, 2, 4)
                              if (row := load(root / arm / f"evaluation_{u}" / "injection_probe/summary.json"))},
                "paired": {},
            }
        before, old_o, default, i7, evaluated, quality = {}, {}, {}, {}, {}, {}
        if "a" in d0:
            before = {item.id: load(row_file(path / "D0/a", item)) for item in items}
            default = {item.id: load(row_file(I7 / base / "default", item)) for item in items}
            default = {name: row for name, row in default.items() if row is not None}
            i7 = {item.id: row for item in items if (row := load(row_file(I7 / base / "b16", item)))}
            for name in d0:
                rows = list(before.values()) if name == "a" else [load(row_file(path / "D0" / name, item)) for item in items]
                quality[f"D0 ({name})"] = response_quality(rows)
        reference = None
        if default:
            reference = {"tasks": len(default), "accuracy": scores(list(default.values()), bootstrap),
                         "mean_seconds": sum(row["seconds"] for row in default.values()) / len(default)}
        if base == QWEN and any(key in d0 for key in ("b", "c")):
            old_o = {item.id: load(row_file(PRIOR / base / "O/evaluation_4/ungated", item)) for item in items}
        if "a" in d0:
            for arm in ARMS[base]:
                for step, gates in arms[arm]["evaluations"].items():
                    paired = {}
                    for gate in gates:
                        rows = [load(row_file(path / arm / f"evaluation_{step}" / gate, item)) for item in items]
                        evaluated[arm, step, gate] = rows
                        quality[f"{arm} u{step} {gate}"] = response_quality(rows)
                        paired[gate] = {"vs_D0_a": scores(rows, bootstrap, before),
                                        "vs_one_agent": scores(rows, bootstrap, default) if default else None,
                                        "vs_I7": scores(rows, bootstrap, i7) if i7 else None}
                        if old_o:
                            paired[gate]["vs_A12_O4"] = scores(rows, bootstrap, old_o)
                    arms[arm]["paired"][step] = paired

        predictions = {}
        if "c" in d0 and old_o:
            paired = scores([load(row_file(path / "D0/c", item)) for item in items], bootstrap, old_o)
            seconds = d0["c"]["timing"]["task"]["mean"]
            predictions["D-1"] = {"pass": abs(paired["em"]["mean"]) <= 0.06 + 1e-12 and 1.2 <= seconds <= 1.7,
                                  "difference": paired, "mean_seconds": seconds}
        ours = arms["O"]["evaluations"].get("4", {}).get("ungated")
        if ours:
            fill = ours["stage_d_metrics"]["relay_fill"]
            predictions["D-2"] = {"pass": None if fill["share"] is None else fill["share"] >= 0.30, **fill}
            comparison = arms["O"]["paired"]["4"]["ungated"]
            predictions["D-3"] = {"pass": (comparison["vs_D0_a"]["em"]["mean"] > 0 and
                                            ours["accuracy"]["em"]["mean"] > 17 / 50),
                                  **comparison}
            other = {arm: arms[arm]["evaluations"].get("4", {}).get("ungated")
                     for arm in ARMS[base] if arm not in ("O", "OA")}
            coverage = ours["audit"]["last_on_board"]["share"]
            observed = [row["audit"]["last_on_board"]["share"] for row in other.values() if row]
            decision = False if any(coverage <= x for x in observed) else True if all(other.values()) else None
            predictions["D-4"] = {"pass": decision, "O": coverage,
                                  "comparisons": {arm: row["audit"]["last_on_board"]["share"] if row else None
                                                  for arm, row in other.items()}}
            predictions["targets"] = {"accuracy": ours["accuracy"]["em"]["mean"] >= 0.69,
                                      "speed": ours["timing"]["task"]["mean"] <= 1.64}
        oa_misses = {}
        if base == QWEN and before:
            record(ANNOTATION)
            gold = dict(annotations(set(before)))
            oa_misses = {"D0 (a)": answerer_misses(before.values(), gold)}
            oa = arms["OA"]
            for step, gates in oa["evaluations"].items():
                for gate in gates:
                    rows = evaluated["OA", step, gate]
                    oa_misses[f"OA u{step} {gate}"] = answerer_misses(rows, gold)
                    if reference_rows := evaluated.get(("O", step, gate)):
                        reference_by_id = {row["problem"]: row for row in reference_rows}
                        oa["paired"][step][gate]["vs_O"] = scores(rows, bootstrap, reference_by_id)
            if endpoint := oa["evaluations"].get("4", {}).get("ungated"):
                q_l = endpoint["audit"]["last_on_board_em"]["true"]["share"]
                delta = oa["paired"]["4"]["ungated"].get("vs_O")
                seconds = endpoint["timing"]["task"]["mean"]
                predictions["E-1"] = {"pass": q_l is not None and q_l >= 0.77, "q_L": q_l}
                predictions["E-2"] = {"pass": delta["em"]["mean"] > 0 if delta else None, "difference": delta}
                predictions["E-3"] = {"pass": seconds <= 1.64, "mean_seconds": seconds}
                predictions["OA targets"] = {"accuracy": endpoint["accuracy"]["em"]["mean"] >= 0.69,
                                             "speed": seconds <= 1.64}
        data["bases"][base] = {"D0": d0, "arms": arms, "predictions": predictions, "padding": padding,
                               "critics": critics, "oa_critics": oa_critics, "oa_misses": oa_misses,
                               "response_quality": quality,
                               "one_agent_reference": reference,
                               "dispatch": load(path / "dispatch_complete.json"),
                               "adapter": adapter, "budget_seconds": BUDGET[base],
                               "used_seconds": used_seconds(base), "planned_D0_cells": list(cells)}
    if (A15 / QWEN / "oa_update4_cpu.json").is_file():
        record(ROOT / "amend/AMENDMENT_15_drop_critic_fill_triggered_relay.md")
        record(ROOT / "data/musique/dev.jsonl")
        for path, _, _ in gpu_holds(ROOT / "logs", f"train_a15_{QWEN}_*.log"):
            record(path)
        for name in ("code/swarm/ours_a15.py", "queue/train_a15.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_15"] = gather_a15(load, items, bootstrap)
    if (A16 / QWEN / "p_cpu.json").is_file():
        record(ROOT / "amend/AMENDMENT_16_branch_replay_reader_credit.md")
        record(ROOT / "data/musique/train.jsonl")
        holds = list(gpu_holds(ROOT / "logs", f"train_a16_{QWEN}_*.log"))
        for path, _, _ in holds:
            record(path)
        for name in ("code/swarm/ours_a16.py", "code/swarm/ours_a16_logits.py", "code/swarm/engine.py",
                     "code/tests/test_ours_a16.py", "queue/train_a16.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_16"] = gather_a16(load, record, items, bootstrap)
        data["amendment_16"]["used_seconds"] = sum(int((stop - start).total_seconds()) + 1
                                                    for _, start, stop in holds)
    if any((A17 / QWEN / name).is_file() for name in ("gate.json", "gate_bounded.json", "gate_sync.json")):
        record(ROOT / "amend/AMENDMENT_17_deterministic_branch_evaluator.md")
        holds = list(gpu_holds(ROOT / "logs", f"train_a17_{QWEN}_*.log"))
        for path, _, _ in holds:
            record(path)
        for name in ("code/swarm/ours_a17.py", "code/tests/test_ours_a17.py", "queue/train_a17.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_17"] = gather_a17(load, record, items, bootstrap)
        data["amendment_17"]["used_seconds"] = sum(int((stop - start).total_seconds()) + 1
                                                    for _, start, stop in holds)
        data["amendment_17"]["cuda_failures"] = sum(
            "CUDA error: an illegal memory access was encountered" in path.read_text(errors="replace")
            for path, _, _ in holds)
    holds = list(gpu_holds(ROOT / "logs", f"train_a18_{QWEN}_*.log"))
    if holds or (A18 / QWEN / "repeatability.json").is_file():
        record(ROOT / "amend/AMENDMENT_18_one_update_rule.md")
        for path, _, _ in holds:
            record(path)
        for name in ("code/swarm/ours_a18.py", "code/swarm/ours_a13_train.py",
                     "code/swarm/ours_v4_train.py", "code/tests/test_ours_a18.py", "queue/train_a18.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_18"] = gather_a18(load, record, items, bootstrap)
        data["amendment_18"]["used_seconds"] = sum(int((stop - start).total_seconds()) + 1
                                                    for _, start, stop in holds)
        data["amendment_18"]["cuda_failures"] = sum(
            bool(search("cuda.*illegal memory access", path.read_text(errors="replace"), flags=IGNORECASE))
            for path, _, _ in holds)
    if any((ROOT / "logs").glob(f"train_a20_{QWEN}_L_link*.log")):
        record(ROOT / "amend/AMENDMENT_20_board_as_latent_likelihood.md")
        for name in ("code/swarm/ours_a20.py", "code/swarm/ours_a20_report.py", "code/swarm/ours_a19_train.py",
                     "code/swarm/alias_scoring.py", "code/swarm/engine.py",
                     "code/tests/test_ours_a20.py", "queue/train_a20.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_20"] = a20_report.gather(load, record, items, bootstrap)
    if (ROOT / "results/a21/A.json").is_file():
        record(ROOT / "amend/AMENDMENT_21_tests_of_swarm_rl_laws.md")
        for name in ("swarm/ours_a21.py", "swarm/ours_a21_run.py", "swarm/ours_a21_response.py",
                     "swarm/ours_a21_report.py", "swarm/alias_scoring.py", "tests/test_ours_a21.py"):
            entry = source(ROOT / "code" / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        entry = source(ROOT / "queue/train_a21.sh")
        data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_21"] = a21_report.gather(load, record)
    if any((ROOT / "logs").glob("train_a22_*_link*.log")):
        for name in ("code/swarm/ours_a22.py", "code/swarm/ours_a22_report.py",
                     "code/swarm/ours_a19_train.py", "code/swarm/ours_a19_credit.py",
                     "code/tests/test_ours_a22.py", "queue/train_a22.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_22"] = a22_report.gather(load, record, items, bootstrap, response_quality)
    if any((ROOT / "results/a23").glob("K*.json")) or any((ROOT / "results/a23/D").glob("*/summary.json")):
        for name in ("code/swarm/ours_a23.py", "code/swarm/ours_a23_report.py",
                     "code/swarm/ours_a21_response.py", "code/swarm/alias_scoring.py",
                     "code/tests/test_ours_a23.py", "queue/train_a23.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_23"] = a23_report.gather(load, record, bootstrap)
    if any((ROOT / "queue").glob("train_a24_*.done")):
        for name in ("code/swarm/ours_a24.py", "code/swarm/ours_a24_report.py", "code/swarm/ours_a19_train.py",
                     "code/swarm/ours_a19_mappo.py", "code/swarm/ours_a22_report.py",
                     "code/swarm/training.py", "code/tests/test_ours_a24.py", "queue/train_a24.sh",
                     "queue/wait_gpu_a69.sh"):
            entry = source(ROOT / name)
            data["scripts"][entry["path"]] = entry["sha256"]
        data["amendment_24"] = a24_report.gather(load, record, items, bootstrap)
    if timing := a68_report.gather(data["inputs"], data["scripts"]):
        data["common_session_timing"] = timing
    if (a25_report.OUT / "summary.json").is_file():
        data["amendment_25"] = read(a25_report.OUT / "summary.json")
    return data


def gather_a15(load, items, bootstrap):
    dest = A15 / QWEN
    history = load(dest / "oa_update4_cpu.json")
    old_folder = OUT / QWEN / "OA/evaluation_4/ungated"
    gold = dict(annotations({item.id for item in items}))
    old_rows = [load(row_file(old_folder, item)) for item in items]
    old = {row["problem"]: row for row in old_rows}
    old_relay = relay_breakdown(old_rows, items, gold)
    evaluations, probes = {}, {}
    for label, folder in (("D0′ (a′)", dest / "D0/a"), ("D0′ (b′)", dest / "D0/b"),
                          *((f"P u{step} {gate}", dest / "P" / f"evaluation_{step}" / gate)
                            for step in (4, 8) for gate in ("ungated", "gated"))):
        if summary := load(folder / "summary.json"):
            rows = [load(row_file(folder, item)) for item in items]
            evaluations[label] = {"summary": summary, "relay": relay_breakdown(rows, items, gold),
                                  "vs_OA4": scores(rows, bootstrap, old), "quality": response_quality(rows)}
        if not label.endswith(" gated"):
            probe_dir = folder if label.startswith("D0") else folder.parent
            if probe := load(probe_dir / "injection_probe/summary.json"):
                probes[label] = probe
    updates = {str(step): row for step in range(1, 9)
               if (row := load(dest / "P" / f"update_{step}" / "summary.json"))}
    critics = {str(step): row for step in (4, 8)
               if (row := load(dest / "P" / f"critic_{step}.json"))}
    results = dict.fromkeys(("F-1", "F-2", "F-3", "F-4"))
    if row := evaluations.get("P u4 ungated"):
        results["F-1"] = row["relay"]["first_hop_holder_none_wave1"]["count"] <= 12
    if row := probes.get("P u4 ungated"):
        results["F-2"] = row["injected"]["share"] >= 0.55
    if row := evaluations.get("D0′ (b′)"):
        fill = row["relay"]["relay_fill"]["share"]
        results["F-3"] = fill > old_relay["relay_fill"]["share"] if fill is not None else None
    targets = {}
    if row := evaluations.get("P u8 ungated"):
        seconds = row["summary"]["timing"]["task"]["mean"]
        results["F-4"] = row["vs_OA4"]["em"]["mean"] > 0 and seconds <= 1.64
        targets = {"EM": row["summary"]["accuracy"]["em"]["mean"] >= 0.69, "time": seconds <= 1.64}
    return {"historical": history, "D1_OA_update4_relay": old_relay,
            "registered_D1_OA_first_hop_none": fraction(20, 50),
            "evaluations": evaluations, "probes": probes,
            "updates": updates, "critics": critics, "predictions": results, "targets": targets,
            "used_seconds": a15_seconds(), "cap_seconds": A15_CAP}


def count(row):
    return f'{row["count"]:g}/{row["total"]}'


def gather_a16(load, record, items, bootstrap):
    dest = A16 / QWEN
    gold = dict(annotations({item.id for item in items}))
    history = load(dest / "p_cpu.json")
    factual = load(dest / "factual_replay.json")
    evaluations, probes, predictions, comparisons = {}, {}, dict.fromkeys(("G-1", "G-2", "G-3", "G-4")), {}
    for step in (4, 8):
        label = f"B u{step} ungated"
        parent = dest / "B" / f"evaluation_{step}"
        folder = parent / "ungated"
        if summary := load(folder / "summary.json"):
            rows = [load(row_file(folder, item)) for item in items]
            evaluations[label] = {"summary": summary, "relay": relay_breakdown(rows, items, gold),
                                  "quality": response_quality(rows)}
            if step == 8:
                for name, reference in (("D0′ (b′)", A15 / QWEN / "D0/b"),
                                        ("P u8 ungated", A15 / QWEN / "P/evaluation_8/ungated")):
                    paired = {item.id: load(row_file(reference, item)) for item in items}
                    comparisons[name] = {**scores(rows, bootstrap, paired), "task_seconds": clustered(
                        {row["problem"]: [row["seconds"] - paired[row["problem"]]["seconds"]] for row in rows},
                        bootstrap)}
        if probe := load(parent / "injection_probe/summary.json"):
            probes[label] = probe
    updates = {str(step): row for step in range(1, 9)
               if (row := load(dest / "B" / f"update_{step}" / "summary.json"))}
    for update in updates.values():
        for entry in update["roles"]["reader"]["inputs"]:
            record(ROOT / entry["path"])
    if row := evaluations.get("B u4 ungated"):
        predictions["G-1"] = row["relay"]["first_hop_holder_none_wave1"]["count"] <= 12
    targets = {}
    if row := evaluations.get("B u8 ungated"):
        fill = row["relay"]["relay_fill"]["share"]
        summary = row["summary"]
        seconds = summary["timing"]["task"]["mean"]
        predictions["G-2"] = fill >= 0.25 if fill is not None else None
        predictions["G-3"] = summary["audit"]["last_on_board"]["count"] >= 32
        predictions["G-4"] = comparisons["D0′ (b′)"]["em"]["mean"] > 0 and seconds <= 1.64
        targets = {"EM": summary["accuracy"]["em"]["mean"] >= 0.69, "time": seconds <= 1.64}
    matches = None if factual is None else {
        key: fraction(sum(case[key] for case in factual["cases"]), len(factual["cases"]))
        for key in ("final_board_match", "all_boards_match", "answer_match")}
    return {"historical": history, "factual_replay": matches, "evaluations": evaluations, "probes": probes,
            "updates": updates, "predictions": predictions, "targets": targets, "u8_comparisons": comparisons,
            "cap_seconds": A16_CAP}


def gather_a17(load, record, items, bootstrap):
    dest = A17 / QWEN
    gate_keys = ("passed", "over_threshold", "pair_count", "removal_delta", "gpu_seconds")
    gates = {label: {key: row[key] for key in gate_keys}
             for name, label in (("gate.json", "Original"),
                                 ("gate_bounded.json", "Bounded scoring batches"),
                                 ("gate_sync.json", "Bounded scoring batches with synchronous scheduling"))
             if (row := load(dest / name))}
    gate_label = next(reversed(gates))
    gate = gates[gate_label]
    gold = dict(annotations({item.id for item in items}))
    evaluations, probes, comparisons = {}, {}, {}
    predictions = dict.fromkeys(("H-1", "H-2", "H-3", "H-4"))
    targets = {}
    for step in (4, 8):
        label = f"E u{step} ungated"
        parent = dest / "E" / f"evaluation_{step}"
        folder = parent / "ungated"
        if summary := load(folder / "summary.json"):
            rows = [load(row_file(folder, item)) for item in items]
            evaluations[label] = {"summary": summary, "relay": relay_breakdown(rows, items, gold),
                                  "quality": response_quality(rows)}
            if step == 8:
                seconds = summary["timing"]["task"]["mean"]
                accuracy = summary["accuracy"]["em"]["mean"]
                last = summary["audit"]["last_on_board_em"]["true"]["share"]
                predictions["H-1"] = summary["stage_d_metrics"]["posted_cards_per_task"] <= 5.2
                predictions["H-2"] = last is not None and last >= 0.80
                predictions["H-4"] = accuracy > 25 / 50 and seconds <= 1.64
                targets = {"accuracy": accuracy >= 0.69, "time": seconds <= 1.64}
                for name, reference in (("D0′ (b′)", A15 / QWEN / "D0/b"),
                                        ("P u8 ungated", A15 / QWEN / "P/evaluation_8/ungated"),
                                        ("B u8 ungated", A16 / QWEN / "B/evaluation_8/ungated")):
                    paired = {item.id: load(row_file(reference, item)) for item in items}
                    comparisons[name] = {**scores(rows, bootstrap, paired), "task_seconds": clustered(
                        {row["problem"]: [row["seconds"] - paired[row["problem"]]["seconds"]] for row in rows},
                        bootstrap)}
        if probe := load(parent / "injection_probe/summary.json"):
            probes[label] = probe
    first_hop = [row["relay"]["first_hop_holder_none_wave1"]["count"] for row in evaluations.values()]
    if any(count > 12 for count in first_hop):
        predictions["H-3"] = False
    elif len(first_hop) == 2:
        predictions["H-3"] = True
    updates = {str(step): row for step in range(1, 9)
               if (row := load(dest / "E" / f"update_{step}" / "summary.json"))}
    for step, update in updates.items():
        record(A15 / QWEN / "P" / f"update_{step}" / "rollout.json")
        for entry in update["roles"]["reader"]["inputs"]:
            record(ROOT / entry["path"])
    return {"gate": gate, "gate_label": gate_label, "gates": gates,
            "evaluations": evaluations, "probes": probes, "updates": updates,
            "predictions": predictions, "targets": targets, "u8_comparisons": comparisons,
            "cap_seconds": A17_CAP}


def gather_a18(load, record, items, bootstrap):
    dest = A18 / QWEN
    result = {"cap_seconds": A18_CAP, "updates": {}, "predictions": dict.fromkeys(("G-1", "G-2", "G-3")),
              "evaluations": {}, "probes": {}, "u8_comparisons": {}, "targets": {}, "time_constraint": {}}
    for name in ("repeatability", "final_boards"):
        if diagnostic := load(dest / f"{name}.json"):
            for entry in diagnostic["inputs"]:
                record(ROOT / entry["path"])
            if name == "repeatability":
                result[name] = {"difference_sd": diagnostic["difference_sd"],
                                "pair_count": len(diagnostic["pairs"]), "gpu_seconds": diagnostic["gpu_seconds"]}
            else:
                groups = {}
                last = diagnostic["last_hop_text"]
                for model in ("base", "adapter"):
                    groups[model] = {}
                    for label, present in (("with_last_hop", True), ("without_last_hop", False)):
                        probs = [row["probability"] for row in diagnostic[model]["scores"]
                                 if last[row["problem"]] == present]
                        groups[model][label] = {"mean_probability": mean(probs) if probs else None,
                                                "above_half": fraction(sum(p > 0.5 for p in probs), len(probs))}
                result[name] = {"groups": groups,
                                "gpu_seconds": sum(diagnostic[model]["gpu_seconds"] for model in ("base", "adapter"))}
    for step in range(1, 9):
        if update := load(dest / "F" / f"update_{step}" / "summary.json"):
            result["updates"][str(step)] = update
            record(ROOT / update["rollout"]["path"])
            record(A15 / QWEN / "P" / f"update_{step}" / "rollout.json")
            for entry in update["roles"]["reader"]["inputs"]:
                record(ROOT / entry["path"])
    gold = dict(annotations({item.id for item in items}))
    for step in (4, 8):
        label = f"F u{step} ungated"
        parent = dest / "F" / f"evaluation_{step}"
        folder = parent / "ungated"
        if summary := load(folder / "summary.json"):
            result["time_constraint"][str(step)] = evaluation_timing(summary)
            rows = [load(row_file(folder, item)) for item in items]
            relay = relay_breakdown(rows, items, gold)
            text_rows = [row for row in rows if last_hop_in_card_text(row, gold[row["problem"]][-1])]
            conditional = fraction(sum(row["em"] for row in text_rows), len(text_rows))
            result["evaluations"][label] = {"summary": summary, "relay": relay,
                                            "quality": response_quality(rows), "last_hop_text_em": conditional}
            if step == 8:
                seconds = summary["timing"]["task"]["mean"]
                accuracy = summary["accuracy"]["em"]["mean"]
                rho = relay["relay_fill"]["share"]
                last = conditional["share"]
                result["predictions"] = {"G-1": rho is not None and rho >= 0.30,
                                         "G-2": last is not None and last >= 0.78,
                                         "G-3": accuracy > 25 / 50 and seconds <= TASK_SECONDS_LIMIT}
                result["targets"] = {"accuracy": accuracy >= 0.69, "time": seconds <= TASK_SECONDS_LIMIT}
                for name, reference in (("D0′ (b′)", A15 / QWEN / "D0/b"),
                                        ("P u8 ungated", A15 / QWEN / "P/evaluation_8/ungated"),
                                        ("B u8 ungated", A16 / QWEN / "B/evaluation_8/ungated")):
                    paired = {item.id: load(row_file(reference, item)) for item in items}
                    result["u8_comparisons"][name] = scores(rows, bootstrap, paired)
        if probe := load(parent / "injection_probe/summary.json"):
            result["probes"][label] = probe
            for entry in probe["inputs"]:
                record(ROOT / entry["path"])
    return result


D1_HEADER = [
    "| Readout | EM | F1 | Mean task s | Last hop | EM with last hop | EM without last hop | Relay fill | Answerer calls | Posted cards | Prompt | Cached | Completion |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]


def d1_row(label, row):
    vals = [interval(row["accuracy"][metric]) for metric in ("em", "f1")]
    if metrics := row.get("stage_d_metrics"):
        audit = row["audit"]
        vals += [fmt(row["timing"]["task"]["mean"]), count(audit["last_on_board"]),
                 count(audit["last_on_board_em"]["true"]), count(audit["last_on_board_em"]["false"]),
                 count(metrics["relay_fill"]), fmt(metrics["answerer_calls_per_task"]),
                 fmt(metrics["posted_cards_per_task"]), *(fmt(metrics["tokens_per_task"][key]) for key in
                     ("prompt_tokens", "cached_prompt_tokens", "completion_tokens"))]
    else:
        vals += ["—"] * 10
    return f"| {label} | " + " | ".join(vals) + " |"


def render_a15(result):
    history = result["historical"]
    lines = [
        "## Amendment 15", "",
        f'Qwen3.5-9B used {result["used_seconds"]:,} of {result["cap_seconds"]:,} charged GPU-lock seconds.', "",
        f'Across {history["rollouts"]} saved D1 OA update-4 training rollouts, C1 excludes '
        f'{history["undetermined_actions_excluded"]} of {history["reader_outputs"]:,} reader actions from the '
        f'update baseline and loss. Of those, {history["unlabelled_outputs_dropped"]} previously received critic '
        f'fill and {history["undetermined_fixed_labels"]} retain fixed zero labels for critic fitting. '
        f'R1 would mark {history["duplicate_value"]} outputs on the observed boards before each wave.', "",
    ]
    evaluations = result["evaluations"]
    if evaluations:
        lines.extend(D1_HEADER)
        lines.extend(d1_row(label, row["summary"]) for label, row in evaluations.items())
        lines += ["", "| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                  "| --- | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            quality = row["quality"]
            shares = (proportion(quality[key]) for key in
                      ("reader_cuts", "answerer_cuts", "unparsable_answers"))
            lines.append(f"| {label} | " + " | ".join(shares) + " |")
        lines += ["", "| Readout | First-hop holder NONE at wave 1 | First-hop fact after wave 1 | Last-hop holder woken | "
                  "Woken holder wrote the last-hop value | Relay fill |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, relay in (("D1 OA u4 ungated", result["D1_OA_update4_relay"]),
                             *((label, row["relay"]) for label, row in evaluations.items())):
            lines.append(f"| {label} | " + " | ".join(count(cell) for cell in relay.values()) + " |")
        lines += ["", "The woken and relay-fill denominators are tasks missing the last hop after wave 1.",
                  "Holder correctness uses the woken tasks.", ""]
        strict_none = result["D1_OA_update4_relay"]["first_hop_holder_none_wave1"]
        registered_none = result["registered_D1_OA_first_hop_none"]
        if strict_none != registered_none:
            lines += [f'The saved D1 OA reads contain {count(strict_none)} exact NONE outputs by the wave-1 '
                      f'first-hop holders. The amendment cites {count(registered_none)}. '
                      'F-1 retains its registered threshold of 12/50.', ""]
    if result["probes"]:
        lines += ["| Injection probe | Unassisted last-hop posts | Injected last-hop posts | "
                  "Paired difference [95% CI] | Skipped |", "| --- | ---: | ---: | ---: | ---: |"]
        for label, probe in result["probes"].items():
            lines.append(f'| {label} | {count(probe["unassisted"])} | {count(probe["injected"])} | '
                         f'{interval(probe["delta"])} | {probe["skipped"]} |')
        lines.append("")
    if result["updates"]:
        lines += ["| P update | Reader positive masses | Undetermined actions excluded | Fixed zero labels in undetermined role | "
                  "Duplicate values | Triggered readers and output checks | Answerer kept / drawn | "
                  "Answerer positive mass | Malformed answerer samples |",
                  "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
        for step, update in result["updates"].items():
            roles = update["roles"]
            masses = ", ".join(f'{role} {fmt(roles.get(role, {}).get("positive_mass", 0))}'
                               for role in ("last", "bridge", "none"))
            counts = update["amendment_15"]
            statuses = ", ".join(f"{status} {n}" for status, n in sorted(counts["triggered_outputs"].items()))
            answerer = roles["answerer"]
            lines.append(f'| {step} | {masses} | {counts["undetermined_actions_excluded"]} | '
                         f'{counts["undetermined_fixed_labels"]} | {counts["duplicate_value"]} | '
                         f'{counts["triggered_readers"]} ({statuses}) | {answerer["kept"]}/{answerer["samples"]} | '
                         f'{fmt(answerer["positive_mass"])} | {answerer["malformed"]} |')
        lines.append("")
    for step, critic in result["critics"].items():
        brier = (critic["calibration"] or {}).get("brier")
        lines.append(f'At update {step}, the gated critic used {critic["samples"]} fixed labels. '
                     f'The prior independence filter would exclude {critic["excluded_by_legacy_filter"]}. '
                     f'Task-held-out Brier score was {fmt(brier)}.')
    for name, passed in result["predictions"].items():
        decision = "pending" if passed is None else "passed" if passed else "failed"
        lines += ["", f"**{name} {decision}.**"]
        if name == "F-4" and (row := evaluations.get("P u8 ungated")):
            em = row["vs_OA4"]["em"]
            lines.append(f'Paired EM difference versus D1 OA update 4 was {em["mean"]:+.3f} '
                         f'(95% CI {em["ci95"][0]:+.3f} to {em["ci95"][1]:+.3f}).')
    if result["targets"]:
        targets = ", ".join(f"{key} {'met' if value else 'not met'}" for key, value in result["targets"].items())
        lines += ["", f"Project targets at P update 8 were {targets}."]
    return lines


def render_a16(result, *, historical_timing=True):
    history = result["historical"]
    lines = ["", "## Amendment 16 — Branch replay reader credit", "",
             f'Arm B used {result["used_seconds"]:,} of {result["cap_seconds"]:,} GPU-lock seconds '
             'across completed holds. Its I8⁗ readouts use the shared answerer adapter.',
             "", f'In the P training records, all {history["posted"]:,} posted outputs started with '
             f'VALUE token `{history["value_start_token"]}`. Checks rejected {history["value_started_rejected"]:,} '
             f'outputs that started with VALUE and all {history["other"]:,} outputs with other starts.',
             "", "The CPU inventory uses the first eight saved P update-8 training rollouts. "
             "Under A53, only outputs with another start get a forced VALUE sample. "
             "A forced sample triggers a replay when it passes the card checks. "
             "Each replay uses the recorded prefix and rechecks the other reader outputs in the edited wave.", "",
             "| Training rollout | Removal replays | Forced sample candidates | Maximum replays |",
             "| --- | ---: | ---: | ---: |"]
    for row in history["inventory"]:
        lines.append(f'| {row["problem"]} | {row["posted_replays"]} | {row["forced_candidates"]} | {row["maximum_replays"]} |')
    lines.append("")
    if factual := result["factual_replay"]:
        lines.append(f'The first GPU check used eight saved ungated P update-8 development rollouts. '
                     f'Final boards matched in {count(factual["final_board_match"])}, all wave boards matched in '
                     f'{count(factual["all_boards_match"])}, and answers matched in {count(factual["answer_match"])}.')
    else:
        lines.append("The first GPU factual replay check is pending.")
    if evaluations := result["evaluations"]:
        lines.extend(["", *D1_HEADER])
        lines.extend(d1_row(label, row["summary"]) for label, row in evaluations.items())
        lines += ["", "| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                  "| --- | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            lines.append(f"| {label} | " + " | ".join(proportion(row["quality"][key]) for key in
                         ("reader_cuts", "answerer_cuts", "unparsable_answers")) + " |")
        lines += ["", "| Readout | First-hop holder NONE at wave 1 | First-hop fact after wave 1 | Last-hop holder woken | "
                  "Woken holder wrote the last-hop value | Relay fill |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            lines.append(f"| {label} | " + " | ".join(count(cell) for cell in row["relay"].values()) + " |")
    if probes := result["probes"]:
        lines += ["", "| Injection probe | Unassisted last-hop posts | Injected last-hop posts | "
                  "Paired difference [95% CI] | Skipped |", "| --- | ---: | ---: | ---: | ---: |"]
        for label, probe in probes.items():
            lines.append(f'| {label} | {count(probe["unassisted"])} | {count(probe["injected"])} | '
                         f'{interval(probe["delta"])} | {probe["skipped"]} |')
    if updates := result["updates"]:
        lines += ["", "| B update | Outputs replayed / drawn | Replay GPU s | Forced sample GPU s | "
                  "Wave-1 first-token advantage, supporting / other | Wave-1 NONE, supporting / other | "
                  "Answerer kept / drawn | Answerer positive mass | Malformed answerer samples |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for step, row in updates.items():
            reader, answerer = (row["roles"][key] for key in ("reader", "answerer"))
            wave1 = reader["wave1"]
            first = " / ".join(f'{wave1[group]["mean_first_token_advantage"]:.3g}' for group in ("supporting", "other"))
            none = " / ".join(f'{wave1[group]["none_share"]:.1%}' for group in ("supporting", "other"))
            lines.append(f'| {step} | {reader["replayed"]}/{reader["reader_outputs"]} | '
                         f'{fmt(reader["replay_gpu_seconds"])} | {fmt(reader["force_gpu_seconds"])} | '
                         f'{first} | {none} | {answerer["kept"]}/{answerer["samples"]} | '
                         f'{fmt(answerer["positive_mass"])} | {answerer["malformed"]} |')
        lines += ["", "| B update | Rejected VALUE starts skipped | Forced samples | Other edited-wave checks changed | "
                  "Wave boards changed | Later reader outputs changed / added / removed | "
                  "Later answerer outputs changed / added / removed | Final answers changed |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for step, row in updates.items():
            reader = row["roles"]["reader"]
            diff = reader["differences"]
            outputs = [" / ".join(str(diff.get(f"{role}_outputs_{metric}", 0))
                                  for metric in ("changed", "added", "removed"))
                       for role in ("reader", "answerer")]
            lines.append(f'| {step} | {reader["rejected_value_starts"]} | {reader["forced"]} | '
                         f'{diff.get("other_same_wave_checks_changed", 0)} | {diff.get("boards_changed", 0)} | '
                         f'{outputs[0]} | {outputs[1]} | {diff.get("final_answer_changed", 0)} |')
    if comparisons := result["u8_comparisons"]:
        header = "| B update-8 comparison | Paired EM difference [95% CI] |"
        rule = "| --- | ---: |"
        if historical_timing:
            header += " Paired task seconds [95% CI] |"
            rule += " ---: |"
        lines += ["", header, rule]
        for label, pair in comparisons.items():
            row = f'| {label} | {interval(pair["em"])} |'
            if historical_timing:
                row += f' {interval(pair["task_seconds"])} |'
            lines.append(row)
    status = {None: "pending", True: "passed", False: "failed"}
    lines += ["", ", ".join(f"{key} {status[value]}" for key, value in result["predictions"].items()) + "."]
    if result["targets"]:
        targets = ", ".join(f"{key} {'met' if value else 'not met'}" for key, value in result["targets"].items())
        lines.append(f"Project targets at B update 8 were {targets}.")
    return lines


def render_a17(result):
    gate = result["gate"]
    lines = ["", "## Amendment 17 — Deterministic branch evaluator", "",
             f'Arm E used {result["used_seconds"]:,} of {result["cap_seconds"]:,} GPU-lock seconds '
             'across completed holds.',
             "",
             f'The latest gate {"passed" if gate["passed"] else "failed"}. On eight saved P update-8 development '
             f'rollouts, {gate["over_threshold"]}/{gate["pair_count"]} repeats differed by more than 0.01. '
             f'The allowed share was 5%. The gate used {gate["gpu_seconds"]:.2f} GPU seconds.',
             "", "Removal effect is the factual score minus the score after removing a posted card.", "",
             "| Reader’s share | Posted cards removed | Mean removal effect |", "| --- | ---: | ---: |"]
    for label, group in gate["removal_delta"].items():
        lines.append(f'| {label} | {group["count"]} | {fmt(group["mean"])} |')
    if len(result["gates"]) > 1:
        lines += ["", "| Gate configuration | Repeats above 0.01 | Result |", "| --- | ---: | --- |"]
        for label, prior in result["gates"].items():
            status = "Passed" if prior["passed"] else "Failed"
            lines.append(f'| {label} | {prior["over_threshold"]}/{prior["pair_count"]} | {status} |')
    if not gate["passed"]:
        completed = len(result["updates"])
        progress = "before training"
        if completed:
            updates = "update" if completed == 1 else "updates"
            progress = f"after {completed} completed {updates}"
        lines += ["", f"Arm E stopped {progress} under the registered repeatability rule."]
    if result["cuda_failures"]:
        lines += ["", f'{result["cuda_failures"]} holds stopped during alias scoring with a CUDA '
                  'illegal memory access. Recovery retained the completed update, saved rollout and '
                  'completed branch shards.']
    if evaluations := result["evaluations"]:
        lines.extend(["", *D1_HEADER])
        lines.extend(d1_row(label, row["summary"]) for label, row in evaluations.items())
        lines += ["", "| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                  "| --- | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            lines.append(f"| {label} | " + " | ".join(proportion(row["quality"][metric]) for metric in
                         ("reader_cuts", "answerer_cuts", "unparsable_answers")) + " |")
        lines += ["", "| Readout | First-hop holder NONE at wave 1 | First-hop fact after wave 1 | Last-hop holder woken | "
                  "Woken holder wrote the last-hop value | Relay fill |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            lines.append(f"| {label} | " + " | ".join(count(cell) for cell in row["relay"].values()) + " |")
    if probes := result["probes"]:
        lines += ["", "| Injection probe | Unassisted last-hop posts | Injected last-hop posts | "
                  "Paired difference [95% CI] | Skipped |", "| --- | ---: | ---: | ---: | ---: |"]
        for label, probe in probes.items():
            lines.append(f'| {label} | {count(probe["unassisted"])} | {count(probe["injected"])} | '
                         f'{interval(probe["delta"])} | {probe["skipped"]} |')
    if updates := result["updates"]:
        lines += ["", "| E update | Boards scored | Evaluator calls (alias calls) | Evaluator GPU s | "
                  "First-token advantage mean / SD / zero share | Later-token advantage mean / SD / zero share | "
                  "Wave-1 first-token advantage, supporting / other | Wave-1 NONE, supporting / other | "
                  "Rejected VALUE starts | Answerer kept / drawn | Answerer positive mass | Malformed answerer samples |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for step, row in updates.items():
            reader, answerer = (row["roles"][key] for key in ("reader", "answerer"))
            wave1 = reader["wave1"]
            first = " / ".join(f'{wave1[group]["mean_first_token_advantage"]:.3g}' for group in ("supporting", "other"))
            none = " / ".join(f'{wave1[group]["none_share"]:.1%}' for group in ("supporting", "other"))
            distribution = [
                f'{stats["mean"]:.3g} / {stats["sd"]:.3g} / {stats["zero_share"]:.1%}' if stats else "—"
                for stats in (reader["advantages"]["first_token"], reader["advantages"]["later_tokens"])]
            lines.append(f'| {step} | {reader["evaluator_boards"]} | {reader["evaluator_calls"]} '
                         f'({reader.get("evaluator_alias_calls", 0)}) | {fmt(reader["evaluator_gpu_seconds"])} | '
                         f'{distribution[0]} | {distribution[1]} | {first} | {none} | {reader["rejected_value_starts"]} | '
                         f'{answerer["kept"]}/{answerer["samples"]} | {fmt(answerer["positive_mass"])} | {answerer["malformed"]} |')
    if comparisons := result["u8_comparisons"]:
        lines += ["", "| E update-8 comparison | Paired EM difference [95% CI] | Paired task seconds [95% CI] |",
                  "| --- | ---: | ---: |"]
        for label, pair in comparisons.items():
            lines.append(f'| {label} | {interval(pair["em"])} | {interval(pair["task_seconds"])} |')
    status = {None: "pending" if gate["passed"] else "untested", True: "passed", False: "failed"}
    lines += ["", ", ".join(f"{key} {status[value]}" for key, value in result["predictions"].items()) + "."]
    if targets := result["targets"]:
        lines.append(f'At update 8, E {"met" if targets["accuracy"] else "missed"} the accuracy target '
                     f'and {"met" if targets["time"] else "missed"} the time target.')
    return lines


def render_a18(result):
    lines = ["", "## Amendment 18", "",
             f'Arm F used {result["used_seconds"]:,} of {result["cap_seconds"]:,} GPU-lock seconds.']
    repeat = result.get("repeatability")
    if repeat:
        lines += ["", f'F3 repeated {repeat["pair_count"]} factual wave boards from eight saved P update-8 '
                  f'development rollouts. Paired evaluator differences had SD {repeat["difference_sd"]:.5f} '
                  f'over {repeat["gpu_seconds"]:.2f} GPU seconds. Compare this with the raw advantage SDs below.']
    if diagnostic := result.get("final_boards"):
        lines += ["", f'F5 scored B update-8 final boards in {diagnostic["gpu_seconds"]:.2f} GPU seconds.', "",
                  "| Scoring model | Final card with last-hop text | Mean alias probability | Probability above 0.5 |",
                  "| --- | --- | ---: | ---: |"]
        for model, label in (("base", "Base"), ("adapter", "B update-8 adapter")):
            for key, board in (("with_last_hop", "Present"), ("without_last_hop", "Absent")):
                group = diagnostic["groups"][model][key]
                lines.append(f'| {label} | {board} | {fmt(group["mean_probability"])} | {count(group["above_half"])} |')
    if updates := result["updates"]:
        lines += ["", "Training time is the mean latency from a task's first request to the executed answer. "
                  "Amortized time divides collection wall time by the number of tasks. "
                  "F4 uses the ungated evaluation mean at updates 4 and 8 (A56).", "",
                  "| Update | Evaluator calls (alias calls) | Evaluator GPU s | Reader 1st token mean / SD / zero share | "
                  "Reader later tokens mean / SD / zero share | Answerer mean / SD / zero share | "
                  "Answerer kept / drawn | Malformed | Mean task s | Amortized s/task | λ |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for step, row in updates.items():
            reader, answerer = (row["roles"][key] for key in ("reader", "answerer"))
            distributions = [reader["advantages"]["first_token"], reader["advantages"]["later_tokens"],
                             answerer["advantages"]]
            formatted = [f'{d["mean"]:.3g} / {d["sd"]:.3g} / {d["zero_share"]:.1%}' if d else "—"
                         for d in distributions]
            timing = row["amendment_18"]
            lines.append(f'| {step} | {reader["evaluator_calls"]} ({reader.get("evaluator_alias_calls", 0)}) | '
                         f'{fmt(reader["evaluator_gpu_seconds"])} | ' + " | ".join(formatted)
                         + f' | {answerer["kept"]}/{answerer["samples"]} | {answerer["malformed"]} | '
                         f'{fmt(timing["mean_task_seconds"])} | {fmt(timing["amortized_task_seconds"])} | '
                         f'{timing["lambda"]:g} |')
        lines += ["", "Gradient terms are L2 norms per optimizer step, after division by the shared rollout count "
                  "and before summing and clipping.", "",
                  "| Update | Reader norms in step order | Answerer norms in step order |",
                  "| --- | --- | --- |"]
        for step, row in updates.items():
            norms = [", ".join(f'{s["role_grad_norms"][role]:.3g}' for s in row["optimizer_steps"])
                     for role in ("reader", "answerer")]
            lines.append(f"| {step} | " + " | ".join(norms) + " |")
    for step, timing in result["time_constraint"].items():
        if timing["time_limit_exceeded"]:
            lines += ["", f"F4 exceeded {TASK_SECONDS_LIMIT:.2f} s/task on the update-{step} ungated evaluation."]
            if step == "4":
                lines.append("Training stopped after the update-4 evaluation.")
    if result["cuda_failures"]:
        lines += ["", f'{result["cuda_failures"]} GPU hold(s) hit a CUDA illegal memory access.']
        if result["cuda_failures"] >= 2:
            lines.append("Arm F stopped after one retry in a fresh process.")
    if evaluations := result["evaluations"]:
        lines.extend(["", *D1_HEADER])
        lines.extend(d1_row(label, row["summary"]) for label, row in evaluations.items())
        lines += ["", "| Readout | First-hop holder NONE at wave 1 | First-hop fact after wave 1 | Last-hop holder woken | "
                  "Woken holder wrote the last-hop value | Relay fill (ρ) | EM with last-hop text |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            lines.append(f"| {label} | " + " | ".join(count(cell) for cell in
                         (*row["relay"].values(), row["last_hop_text_em"])) + " |")
        lines += ["", "| Readout | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                  "| --- | ---: | ---: | ---: |"]
        for label, row in evaluations.items():
            lines.append(f"| {label} | " + " | ".join(proportion(row["quality"][metric]) for metric in
                         ("reader_cuts", "answerer_cuts", "unparsable_answers")) + " |")
    if probes := result["probes"]:
        lines += ["", "| Injection probe | Unassisted last-hop posts | Injected last-hop posts | "
                  "Paired difference [95% CI] | Skipped |", "| --- | ---: | ---: | ---: | ---: |"]
        for label, probe in probes.items():
            lines.append(f'| {label} | {count(probe["unassisted"])} | {count(probe["injected"])} | '
                         f'{interval(probe["delta"])} | {probe["skipped"]} |')
    if comparisons := result["u8_comparisons"]:
        lines += ["", "| F update-8 comparison | Paired EM difference [95% CI] |", "| --- | ---: |"]
        for label, pair in comparisons.items():
            lines.append(f'| {label} | {interval(pair["em"])} |')
    status = {None: "unmeasured", True: "passed", False: "failed"}
    lines += ["", ", ".join(f"{key} {status[value]}" for key, value in result["predictions"].items()) + "."]
    if targets := result["targets"]:
        lines.append(f'At update 8, F {"met" if targets["accuracy"] else "missed"} the EM target '
                     f'and {"met" if targets["time"] else "missed"} the time target.')
    return lines


def render(data):
    common_timing = data.get("common_session_timing")
    lines = ["# Amendment 13 — Stage D", "",
             "Stage D uses I8‴ frontier readers. Amendment 14 arm OA shares its LoRA adapter with the answerer. "
             "The other arms use a frozen answerer. D0 (c) keeps I8″ prompts and "
             "readers and moves the answerer ahead of the later reader batches.", "",
             "Under A44, text reach and frontier matching include paragraph titles. Arm O's seeded training "
             "injections use the first posted predecessor directly linked to the title of an alias card. "
             "Injected cards start on the wave-1 board and cannot activate the wave-2 frontier on their own.", "",
             "Accuracy and paired differences include 95% bootstrap intervals over development tasks.", ""]
    if common_timing:
        lines += ["Cross-arm speed comparisons use the common-session timing table. The original task times "
                  "remain in the evaluation tables for the registered criteria and run history.", ""]
    for base, result in data["bases"].items():
        lines += [f"## {base}", "",
                  f'GPU lock time is {result["used_seconds"]:,} of {result["budget_seconds"]:,} seconds.', ""]
        evaluation_rows = [(f"D0 ({name})", row) for name, row in result["D0"].items()]
        for arm, arm_data in result["arms"].items():
            evaluation_rows.extend((f"{arm} u{step} {gate}", row)
                                   for step, gates in arm_data["evaluations"].items() for gate, row in gates.items())
        if base == GEMMA and (d0 := result["D0"].get("a")):
            d0_stack = d0["inference_stack"]
            for _, row in evaluation_rows:
                stack = row.get("inference_stack", {})
                if (context := stack.get("max_model_len")) and context != d0_stack["max_model_len"]:
                    lines += [f'Gemma D0 (a) served with a {d0_stack["max_model_len"]:,}-token context and '
                              f'a GPU memory fraction of {d0_stack["gpu_memory_utilization"]:.2f}. '
                              f'The D1 readouts use a {context:,}-token context and a fraction of '
                              f'{stack["gpu_memory_utilization"]:.2f} to leave room for eager replay. '
                              'The historical task times reflect these allocations.', ""]
                    break
        lines += D1_HEADER
        stage_d_rows = []
        for label, row in evaluation_rows:
            if metrics := row.get("stage_d_metrics"):
                stage_d_rows.append((label, row, metrics))
            lines.append(d1_row(label, row))
        if zero := result["D0"].get("a"):
            lines += ["", f'Shared update 0 is D0 (a) at {fmt(zero["accuracy"]["em"]["mean"])} EM.']
        if reference := result["one_agent_reference"]:
            lines += ["", f'The frozen one-agent default scored {fmt(reference["accuracy"]["em"]["mean"])} EM '
                      f'at {fmt(reference["mean_seconds"])} mean seconds over {reference["tasks"]} tasks. '
                      "The 1A updates are reused from Amendment 12 where available."]
        if base == GEMMA:
            lines += ["", "Gemma D0 (b) and (c) are unavailable because Amendment 12 did not train a Gemma O adapter (A44)."]
        if dispatch := result["dispatch"]:
            finished = ", ".join(dispatch["completed_arms"]) or "none"
            lines += ["", f"Arms with four completed updates and both evaluations are {finished}."]
        if stage_d_rows:
            lines += ["", "| Readout | Tasks | Hop facts among posted cards | Last hop after wave 1 | Mean reader waves | Median task s | Evaluation GPU s | Reader cap cuts | Answerer cap cuts | Unparsable answers |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for label, row, _ in stage_d_rows:
                timing = row["timing"]
                quality = result["response_quality"][label]
                vals = [str(row["tasks"]), proportion(row["hop_fact_share"]), proportion(row["audit"]["last_in_wave1"]),
                        fmt(timing["reader_waves"]["mean"]), fmt(timing["task"]["median"]), fmt(row["gpu_seconds"]),
                        *(proportion(quality[key]) for key in ("reader_cuts", "answerer_cuts", "unparsable_answers"))]
                lines.append(f"| {label} | " + " | ".join(vals) + " |")
        comparisons = [(f"{arm} u{step} {gate}", pairs)
                       for arm, record in result["arms"].items() for step, gates in record["paired"].items()
                       for gate, pairs in gates.items()]
        if comparisons:
            lines += ["", "| Readout | ΔEM vs D0 (a) | ΔEM vs one-agent default | ΔF1 vs one-agent default | ΔEM vs I7 | ΔF1 vs I7 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for label, pairs in comparisons:
                vals = [interval((pairs.get(reference) or {}).get(metric)) for reference, metric in
                        (("vs_D0_a", "em"), ("vs_one_agent", "em"), ("vs_one_agent", "f1"),
                         ("vs_I7", "em"), ("vs_I7", "f1"))]
                lines.append(f"| {label} | " + " | ".join(vals) + " |")
        lines += ["", "| Readout | Wave 1 readers | Wave 2 readers | Wave 3 readers | Wave 4 readers | Credited chain first/middle/last | None precision | None precision first/middle/last | Supporting readers in none first/middle/last |",
                  "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |"]
        for label, _, metrics in stage_d_rows:
            frontier = [fmt(w["mean_all_tasks"]) for w in metrics["frontier_per_wave"].values()]
            positions = ("first", "middle", "last")
            chain = " · ".join(count(metrics["credited_chain_precision"][p]) for p in positions)
            none_precision = " · ".join(count(metrics["none_role_precision_by_position"][p]) for p in positions)
            none = " · ".join(count(metrics["none_role_supporting_readers"][p]) for p in positions)
            lines.append(f'| {label} | ' + " | ".join(frontier) +
                         f' | {chain} | {count(metrics["none_role_precision"])} | {none_precision} | {none} |')
        if adapter := result["adapter"]:
            if adapter["synthetic_adapter"]:
                lines += ["", "The A42 check uses a synthetic nonzero adapter because Gemma has no Amendment 12 O checkpoint."]
            lines += ["", "| A42 comparison | Reader requests | Tokens | Mean absolute difference | P99 | Maximum |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for key, label in (("a_vs_b", "Base vs serving adapter"), ("b_vs_c", "Serving adapter vs replay"),
                               ("a_vs_c", "Base vs replay"), ("a_vs_fixed_b", "Base vs corrected serving adapter"),
                               ("fixed_b_vs_c", "Corrected serving adapter vs replay")):
                if delta := adapter.get(key):
                    lines.append(f'| {label} | {adapter["reader_requests"]} | {delta["tokens"]} | '
                                 + " | ".join(f"{delta[field]:.6f}" for field in ("mean", "p99", "max")) + " |")
            slots = adapter["as_passed_slots"]["nonzero_modules"]
            lines += ["", f"The original serving adapter populated {slots} modules with nonzero weights."]
            if adapter.get("fixed_slots"):
                slots = adapter["fixed_slots"]["nonzero_modules"]
                lines.append(f"The corrected export populated {slots} modules with nonzero weights.")
        if padding := result["padding"]:
            observed = padding[padding["selected"]]
            lines += ["", f'Padding uses {padding["selected"]} replay. The mean, p99 and maximum absolute '
                      f'differences are {observed["mean"]:.6f}, {observed["p99"]:.6f} and {observed["max"]:.6f} nats/token.']
        elif result["D0"]:
            lines += ["", "The Stage D padding check is pending."]
        if result["critics"] or result["oa_critics"]:
            lines += ["", "The critic uses all fixed labels. The previous filter is evaluated on the same outputs. "
                      "Brier scores come from held-out tasks.", "",
                      "| Arm | Update | Tasks | Fixed labels | Excluded under the previous filter | Held-out Brier |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for arm, critics in (("O", result["critics"]), ("OA", result["oa_critics"])):
                for step, critic in critics.items():
                    brier = (critic["calibration"] or {}).get("brier")
                    lines.append(f'| {arm} | {step} | {critic["tasks"]} | {critic["samples"]} | '
                                 f'{critic["excluded_by_legacy_filter"]} | {fmt(brier)} |')
        lines += ["", "The step counts show how many scheduled optimizer steps received training actions. "
                  "AdamW still advances with a zero gradient on an empty step.", "",
                  "| Arm | Update | Steps with actions / total | Sampling s | Old replay s | Steps s | Eval s | vLLM/replay mean | P99 | Maximum | Policy change |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        probes = []
        for arm, arm_data in result["arms"].items():
            for step, row in arm_data["updates"].items():
                delta = row["sample_replay"]
                vals = [row["sampling_seconds"], row["old_logprob_seconds"], row["steps_seconds"],
                        arm_data["timing"].get(step, {}).get("gpu_seconds"),
                        delta["mean"], delta["p99"], delta["max"], arm_data["policy_change"].get(step, {}).get("mean")]
                lines.append(f'| {arm} | {step} | {count(arm_data["steps_with_training_actions"][step])} | ' +
                             " | ".join(map(fmt, vals)) + " |")
            probes.extend((arm, step, probe) for step, probe in arm_data["injection"].items())
        if probes:
            lines += ["", "| A3″ probe | Update | Last hop unassisted | Last hop injected | Paired change | Skipped | GPU s |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for arm, step, probe in probes:
                lines.append(f'| {arm} | {step} | {count(probe["unassisted"])} | {count(probe["injected"])} | '
                             f'{interval(probe["delta"])} | {probe["skipped"]} | {fmt(probe.get("gpu_seconds"))} |')
        oa_updates = result["arms"].get("OA", {}).get("updates", {})
        if oa_updates:
            lines += ["", "A47 keeps malformed samples at zero reward. `MORE` is valid only before the final call. "
                      "Answerer advantages use the kept group mean and the role's positive reward mass across the update.",
                      "", "| OA update | Training answerer calls/task | Samples kept | Positive reward mass | Malformed samples | Mean absolute advantage | Answerer replay mean | P99 | Maximum |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for step, update in oa_updates.items():
                group = update["roles"]["answerer"]
                delta = update["sample_replay"].get("answerer", {})
                lines.append(f'| {step} | {fmt(group["calls_per_task"])} | {group["kept"]}/{group["samples"]} | '
                             f'{fmt(group["positive_mass"])} | {group["malformed"]} | '
                             f'{fmt(group["mean_abs_advantage"])} | '
                             + " | ".join(fmt(delta.get(key)) for key in ("mean", "p99", "max")) + " |")
        if result["oa_misses"]:
            lines += ["", "| OA readout | Misses naming an earlier hop | Misses naming no board value | Misses naming another board value |",
                      "| --- | ---: | ---: | ---: |"]
            for label, misses in result["oa_misses"].items():
                lines.append(f'| {label} | ' + " | ".join(count(row) for row in misses.values()) + " |")
        for name, result_row in result["predictions"].items():
            if name in ("targets", "OA targets"):
                arm = "OA" if name == "OA targets" else "O"
                lines += ["", f"{arm} project targets " + ", ".join(f"{key} {'met' if value else 'not met'}"
                                                            for key, value in result_row.items()) + "."]
                continue
            outcome = result_row["pass"]
            decision = "undetermined" if outcome is None else "passed" if outcome else "failed"
            lines += ["", f"**{name} {decision}.**"]
            for label in ("difference", "vs_D0_a", "vs_A12_O4"):
                if pair := result_row.get(label):
                    em = pair["em"]
                    lines.append(f'Paired EM difference {em["mean"]:+.3f} '
                                 f'(95% CI {em["ci95"][0]:+.3f} to {em["ci95"][1]:+.3f}).')
        lines.append("")
    if result := data.get("amendment_15"):
        lines.extend(render_a15(result))
    if result := data.get("amendment_16"):
        lines.extend(render_a16(result, historical_timing=not common_timing))
    if result := data.get("amendment_17"):
        lines.extend(render_a17(result))
    if result := data.get("amendment_18"):
        lines.extend(render_a18(result))
    if result := data.get("amendment_20"):
        lines.extend(a20_report.render(result, D1_HEADER, d1_row, count))
    if result := data.get("amendment_21"):
        lines.extend(a21_report.render(result))
    if result := data.get("amendment_22"):
        lines.extend(a22_report.render(result, D1_HEADER, d1_row, count, interval))
    if result := data.get("amendment_23"):
        lines.extend(a23_report.render(result))
    if result := data.get("amendment_24"):
        lines.extend(a24_report.render(result, D1_HEADER, d1_row, count))
    if common_timing:
        lines.extend(a68_report.render(common_timing))
    if result := data.get("amendment_25"):
        lines.extend(["", a25_report.render(result).rstrip()])
    return "\n".join(lines) + "\n"


def main():
    data = gather()
    report = render(data)
    path = ROOT / "results/report_data.json"
    previous = read(path)
    write_json(OUT / "summary.json", data)
    write_json(path, {**previous, "train_a13": data})
    (ROOT / "TRAIN_A13_REPORT.md").write_text(report)
    latent = data.get("amendment_20")
    if latent:
        baseline = previous.get("train_a19", {}).get("arms", {}).get("L (MaxRL variant)", {})
        if (baseline.get("last_update", 0) != max(latent["updates"], default=0)
                or len(baseline.get("evaluations", {})) != len(latent["evaluations"])
                or baseline.get("gpu_lock_seconds", 0) != latent["used_seconds"]):
            from .ours_a19_report import main as baseline_report

            baseline_report()


if __name__ == "__main__":
    guarded(main)
