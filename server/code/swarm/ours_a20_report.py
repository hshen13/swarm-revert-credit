"""Amendment 20 report cells computed from saved training and evaluation rows."""

from collections import Counter
from math import log
from statistics import mean, median, pstdev

from .ours_a13 import QWEN, row_file
from .ours_a15 import OUT as A15, relay_breakdown
from .ours_a16 import OUT as A16
from .ours_a18 import OUT as A18, TASK_SECONDS_LIMIT
from .ours_a20 import CAP, OUT
from .ours_v4_report import fmt, fraction, interval, scores
from .ours_v4_stage_a import annotations, hop_fact
from .runtime import ROOT
from .smoke_budget import gpu_holds


TRAIN_ANNOTATION = ROOT / "data/raw/musique_train.jsonl"


def summary(values):
    if not values:
        return None
    return {"n": len(values), "mean": mean(values), "sd": pstdev(values), "min": min(values),
            "median": median(values), "max": max(values)}


def gather(load, record, items, bootstrap):
    holds = list(gpu_holds(ROOT / "logs", "train_a20_qwen35_9b_L_link*.log"))
    for path, _, _ in holds:
        record(path)
    held = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in holds)
    result = {"cap_seconds": CAP, "used_seconds": held, "updates": {}, "evaluations": {}, "probes": {},
              "predictions": {"M-1": {}, "M-2": None, "M-3": None}, "comparisons": {}, "targets": {},
              "scoring_checks": {}}
    root = OUT / "L"
    for step in range(1, 9):
        folder = root / f"update_{step}"
        for name in ("alias_crosscheck", "alias_scoring_failure"):
            if (path := folder / f"{name}.json").is_file():
                result["scoring_checks"][step] = load(path)
    updates = {step: load(root / f"update_{step}/summary.json") for step in range(1, 9)
               if (root / f"update_{step}/summary.json").is_file()}
    if updates:
        record(TRAIN_ANNOTATION)
        train_gold = dict(annotations({board["problem"] for update in updates.values() for board in update["boards"]},
                                      path=TRAIN_ANNOTATION))
        for step, update in updates.items():
            record(ROOT / update["alias_scores"]["path"])
            rollout = load(ROOT / update["rollout"]["path"])
            boards = {(row["problem"], row["replicate"]): row["waves"][-1]["board"] for row in rollout["rows"]}
            strata = {"wrong": {depth: [] for depth in ("none", "some", "all")},
                      "correct": {depth: [] for depth in ("none", "some", "all")}}
            for row in update["boards"]:
                board = boards[row["problem"], row["replicate"]]
                hops = train_gold[row["problem"]]
                depth = sum(any(hop_fact(card, hop) for card in board) for hop in hops)
                category = "all" if depth == len(hops) else "some" if depth else "none"
                strata["correct" if row["em"] else "wrong"][category].append(row["log_likelihood"] / log(10))
            all_wrong = [group["ess"] for group in update["groups"] if group["all_wrong"]]
            share = fraction(sum(ess < 3.5 for ess in all_wrong), len(all_wrong))
            result["predictions"]["M-1"][step] = None if share["share"] is None else share["share"] >= 0.80
            result["updates"][step] = {"likelihood": {em: {depth: summary(values) for depth, values in group.items()}
                                                      for em, group in strata.items()},
                                       "ess": summary([group["ess"] for group in update["groups"]]),
                                       "all_wrong_ess_below_3_5": share, "coefficients": update["coefficients"],
                                       "timing": update["timing"], "scoring": update["scoring"],
                                       "training_gpu_seconds": update["training_gpu_seconds"]}
    gold = dict(annotations({item.id for item in items})) if any(
        (root / f"evaluation_{step}/ungated/summary.json").is_file() for step in (4, 8)) else {}
    for step in (4, 8):
        parent = root / f"evaluation_{step}"
        folder = parent / "ungated"
        label = f"L u{step} ungated"
        if saved := load(folder / "summary.json"):
            rows = [load(row_file(folder, item)) for item in items]
            relay = relay_breakdown(rows, items, gold)
            result["evaluations"][label] = {"summary": saved, "relay": relay}
            if step == 8:
                seconds = saved["timing"]["task"]["mean"]
                accuracy = saved["accuracy"]["em"]["mean"]
                fill = relay["relay_fill"]["share"]
                result["predictions"].update({"M-2": fill is not None and fill >= 0.30,
                                              "M-3": accuracy > 25 / 50 and seconds <= TASK_SECONDS_LIMIT})
                result["targets"] = {"accuracy": accuracy >= 0.69, "time": seconds <= TASK_SECONDS_LIMIT}
                for reference, path in (("D0′ (a′)", A15 / QWEN / "D0/a"), ("D0′ (b′)", A15 / QWEN / "D0/b"),
                                        ("P u8", A15 / QWEN / "P/evaluation_8/ungated"),
                                        ("B u8", A16 / QWEN / "B/evaluation_8/ungated"),
                                        ("F u8", A18 / QWEN / "F/evaluation_8/ungated")):
                    peers = {item.id: load(row_file(path, item)) for item in items}
                    result["comparisons"][reference] = scores(rows, bootstrap, peers) if all(peers.values()) else None
        if injected := load(parent / "injection_probe/summary.json"):
            result["probes"][label] = injected
    return result


def render(result, d1_header, d1_row, count):
    text = ["", "## Amendment 20", "",
            f'Arm L used {result["used_seconds"]:,} of {result["cap_seconds"]:,} GPU-lock seconds.', "",
            "The exact answer sequences end with the model’s EOS token. Alias scores use the rollout adapter in a fresh "
            "eager vLLM process with prefix caching disabled. Training uses detached board and alias weights and one "
            "synchronized gradient step per update."]
    for step, check in result["scoring_checks"].items():
        if "passed" in check:
            status = "passed" if check["passed"] else "failed"
            text.append(f'\nUpdate {step} fallback check {status} on {check["boards"]} boards. Maximum absolute '
                        f'board log-probability difference was {check["max_abs_board_logp"]:.6g} nats '
                        f'against a {check["limit"]:g}-nat limit.')
        else:
            text.append(f'\nUpdate {step} alias scoring stopped after {check["reason"]}. '
                        f'The fallback had {check["paired_boards"]} validated boards.')
    if evaluations := result["evaluations"]:
        text.extend(["", *d1_header])
        text.extend(d1_row(label, row["summary"]) for label, row in evaluations.items())
        text.extend(["", "| Readout | First-hop holder NONE | First hop after wave 1 | Last-hop holder woken | "
                     "Woken holder wrote last-hop value | Relay fill (ρ) |",
                     "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for label, row in evaluations.items():
            text.append(f"| {label} | " + " | ".join(count(value) for value in row["relay"].values()) + " |")
            if row["summary"]["timing"]["task"]["mean"] > TASK_SECONDS_LIMIT:
                text.append(f"\n{label} exceeded the {TASK_SECONDS_LIMIT:.2f} s/task limit.")
    if probes := result["probes"]:
        text.extend(["", "| Injection probe | Unassisted | Injected | Paired difference [95% CI] | Skipped |",
                     "| --- | ---: | ---: | ---: | ---: |"])
        for label, row in probes.items():
            text.append(f'| {label} | {count(row["unassisted"])} | {count(row["injected"])} | '
                        f'{interval(row["delta"])} | {row["skipped"]} |')
    if updates := result["updates"]:
        text.extend(["", "| Update | ESS mean / SD / range | All-wrong groups ESS < 3.5 | Scoring GPU s | Scoring path (boards) | "
                     "Mean rollout s/task | Amortized s/task | λ |",
                     "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"])
        for step, row in updates.items():
            ess, timing = row["ess"], row["timing"]
            paths = ", ".join(f"{path} ({n})" for path, n in Counter(row["scoring"].get("score_paths", [])).items())
            text.append(f'| {step} | {fmt(ess["mean"])} / {fmt(ess["sd"])} / {fmt(ess["min"])}–{fmt(ess["max"])} | '
                        f'{count(row["all_wrong_ess_below_3_5"])} | {fmt(row["scoring"]["gpu_seconds"])} | {paths or "—"} | '
                        f'{fmt(timing["mean_task_seconds"])} | {fmt(timing["amortized_task_seconds"])} | {timing["lambda"]} |')
        text.extend(["", "| Update | EM | Mean log10 likelihood, none / some / all hops (n) |",
                     "| --- | --- | --- |"])
        for step, row in updates.items():
            for em, strata in row["likelihood"].items():
                cells = [f'{fmt(group["mean"])} ({group["n"]})' if group else "— (0)" for group in strata.values()]
                text.append(f"| {step} | {em} | " + " / ".join(cells) + " |")
        text.extend(["", "| Update | Reader mean / SD / range | Answerer decision mean / SD / range | "
                     "Answer likelihood mean / SD / range |", "| --- | ---: | ---: | ---: |"])
        for step, row in updates.items():
            cells = [f'{fmt(value["mean"])} / {fmt(value["sd"])} / {fmt(value["min"])}–{fmt(value["max"])}'
                     if value else "—" for value in row["coefficients"].values()]
            text.append(f"| {step} | " + " | ".join(cells) + " |")
    if comparisons := result["comparisons"]:
        text.extend(["", "| L update-8 comparison | Paired EM difference [95% CI] | Paired F1 difference [95% CI] |",
                     "| --- | ---: | ---: |"])
        for label, pair in comparisons.items():
            estimates = f'{interval(pair["em"])} | {interval(pair["f1"])}' if pair else "Unavailable | Unavailable"
            text.append(f"| {label} | {estimates} |")
    statuses = {True: "passed", False: "failed", None: "unmeasured"}
    m1 = result["predictions"]["M-1"]
    text.extend(["", "M-1 " + (", ".join(f"update {step} {statuses[passed]}" for step, passed in m1.items())
                              if m1 else "unmeasured") + "."])
    text.append(", ".join(f"{label} {statuses[result['predictions'][label]]}" for label in ("M-2", "M-3")) + ".")
    if targets := result["targets"]:
        text.append(f'At update 8, L {"met" if targets["accuracy"] else "missed"} the EM target and '
                    f'{"met" if targets["time"] else "missed"} the time target.')
    return text
