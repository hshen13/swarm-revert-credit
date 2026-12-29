"""Amendment 28 S-TW and BL-1TW training on their registered schedules."""

import argparse
from collections import defaultdict
from functools import partial
from math import fsum
from statistics import mean

from . import ours_a19_train as a19, ours_a22 as a22, ours_a24 as a24, ours_a25_train as a25
from .ours_a13 import row_file
from .ours_a21 import aliases_on_board
from .ours_a25_cpu import h300
from .ours_a28_teacher import OUT, kept_notes, score_pairs, token_log_ratios
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json

SWARM = "S-TW"
SINGLE = "BL-1TW"
ARMS = (SWARM, SINGLE)
ADAPTERS = ROOT / "adapters/train_a28" / a25.QWEN
CAPS = {SWARM: 6 * 3600, SINGLE: 3 * 3600}
BETA = 1.


def teacher_calls(row, item, *, solo):
    if solo:
        yield row["call"]
        return
    for wave in row["waves"]:
        yield from (write["call"] for write in wave["readers"])
        if wave["answerer_samples"] and aliases_on_board(item.answers, wave["board_before"]):
            yield from wave["answerer_samples"]


def token_weights(advantage, rho, beta):
    if not beta or rho is None:
        return advantage
    return tuple(advantage + beta * value for value in rho)


def apply_teacher(weights, ratios, *, beta=BETA):
    return {task: [(call, token_weights(advantage, ratios.get(a24.call_key(call)), beta))
                   for call, advantage in actions] for task, actions in weights.items()}


def make_teacher_pairs(rows, items, notes, *, solo):
    keys, pairs = [], []
    for row in rows:
        problem = row["problem"]
        if problem not in notes:
            continue
        for call in teacher_calls(row, items[problem], solo=solo):
            if call["completion_ids"]:
                keys.append(a24.call_key(call))
                pairs.append({"note": notes[problem], "prompt_ids": call["prompt_ids"],
                              "completion_ids": call["completion_ids"]})
    return keys, pairs


def prepare_credit(arm, tokenizer, trainer, rows, items, export, folder):
    assert arm in ARMS
    credit = {}
    if arm == SWARM:
        scored = a25.score_boards(tokenizer, trainer, rows, items, export, folder, include_edits=True)
        weights = a25.advantages("S-s2", rows, items, scored)
        credit["scores"] = source(folder / "scores.json")
        board_seconds = scored["scoring"]["gpu_seconds"]
    else:
        groups = defaultdict(list)
        for row in rows:
            groups[row["problem"]].append(row)
        weights = {task: [(row["call"], value) for row, value in zip(
            group, a19.grpo_advantages([row["em"] for row in group]), strict=True)]
                   for task, group in groups.items()}
        board_seconds = 0.
    path = folder / "teacher_scores.json"
    keys, pairs = make_teacher_pairs(rows, items, kept_notes(), solo=arm == SINGLE)
    if path.is_file():
        scored = read(path)
        assert scored["keys"] == [list(key) for key in keys]
    else:
        scored = {"keys": keys, **score_pairs(pairs, export, folder)}
        write_json(path, scored)
    ratios = {key: token_log_ratios(pair) for key, pair in zip(keys, scored["scores"], strict=True)}
    log, _ = a24.partition(rows, [output for outputs in weights.values() for output in outputs])
    for output in log:
        rho = ratios.get(a24.call_key(output))
        output.update(teacher_applied=rho is not None, rho_sum=fsum(rho or ()))
    logged = folder / "advantages.json"
    write_json(logged, {"outputs": log, "beta": BETA,
                        "mean_rho_applied_tokens": mean(value for rho in ratios.values() for value in rho)
                        if ratios else None,
                        "mean_rho_per_call": mean(output["rho_sum"] for output in log),
                        "teacher_call_share": mean(output["teacher_applied"] for output in log)})
    return apply_teacher(weights, ratios), {**credit, "gpu_seconds": board_seconds + scored["gpu_seconds"],
                                            "teacher_scores": source(path), "advantages": source(logged)}


def collect_single(engine, arm, step, **options):
    return a19.collect(engine, "BL-1GRPO", step, run_name=arm, **options)


def learn_single(trainer, rows, weights):
    batch, _ = a19.prepare_policy_batch(None, "BL-1GRPO", None, None, {"rows": rows})
    by_task = {task: [(call, value) for call, value in actions if call["completion_ids"]]
               for task, actions in weights.items()}
    shards = [(tasks, [entry for task in tasks for entry in by_task[task]])
              for tasks, _ in a22.minibatches(rows, by_task)]
    padding = read(ROOT / "results/train_a13" / a25.QWEN / "padding.json")["selected"]
    result = a24.train_policy(trainer, padding, batch, shards)
    return result["optimizer_steps"], result["old_policy_scoring"]


def evaluate_single(engine, arm, step):
    from .information import Bootstrap
    from .ours_v4_report import scores

    for split, items in (("dev50", a25.stage_d.problems()), ("H300", h300())):
        dest = OUT / arm / f"evaluation_{step}" / split / "full"
        if (dest / "summary.json").is_file():
            continue
        assert engine.reset_cache()
        rows = []
        for item in items:
            path = row_file(dest, item)
            if not path.is_file():
                row, = a19.one_agent_batch(engine, [(item, 0, {"replay": False})], 1)
                write_json(path, row)
            rows.append(read(path))
        write_json(dest / "summary.json", {"tasks": len(rows),
                   "accuracy": scores(rows, Bootstrap.create(item.id for item in items)),
                   "timing": {"task": {"mean": mean(row["seconds"] for row in rows)}},
                   "inference_stack": engine.stack, "reference_settings": source(a19.REFERENCE_PLAN),
                   **{field: sum(row["call"][field] for row in rows) for field in a19.TOKEN_FIELDS}})


def completed(arm):
    if arm == SWARM:
        return a25.completed(arm, out=OUT)
    return ((OUT / arm / "update_8/summary.json").is_file()
            and all((OUT / arm / f"evaluation_8/{split}/full/summary.json").is_file() for split in a25.SPLITS))


def remaining(arm):
    return max(0, CAPS[arm] - a25.hold_seconds(f"a28_{arm}_link*.log") - 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    arm = args.arm
    if args.action == "completed":
        raise SystemExit(0 if completed(arm) else 1)
    if args.action == "remaining":
        print(remaining(arm))
        return
    if not read(OUT / "T0/summary.json")["gate_passed"]:
        raise ValueError("Amendment 28 T0 did not pass its registered teacher gate")
    options = {"evaluate_checkpoint": partial(a25.evaluate_checkpoint, out=OUT)} if arm == SWARM else {
        "collect_rollout": collect_single, "evaluate_checkpoint": evaluate_single,
        "evaluation_steps": (8,), "learn_policy": learn_single}
    a22.cell(arm, out=OUT, adapters=ADAPTERS, is_complete=completed, prepare_credit=prepare_credit,
             amendment=28, **options)


if __name__ == "__main__":
    guarded(main)
