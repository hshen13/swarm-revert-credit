"""Amendment 20 latent-board likelihood training and development evaluations."""

import argparse
from collections import defaultdict
from functools import partial
from math import exp
from os import environ
from shutil import rmtree
from statistics import mean, pstdev
from time import monotonic

from . import ours_v4_train as stage_d
from .alias_scoring import logsumexp, score
from .ours_a12 import load_trainer, replay, resident_engine, select_adapter, training_replay_batches
from .ours_a13 import QWEN, evaluate_rows
from .ours_a13_train import probe
from .ours_a16 import PROCESSOR
from .ours_a18 import TASK_SECONDS_LIMIT, TIME_STOP, rollout_timing
from .ours_a19_train import collect
from .ours_a42 import qwen_serving_adapter
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds


OUT = ROOT / "results/train_a20" / QWEN
ADAPTERS = ROOT / "adapters/train_a20" / QWEN / "L"
CAP = 4 * 3600
UPDATES = 8


def posterior(log_scores):
    total = logsumexp(log_scores)
    if total == float("-inf"):
        return [1 / len(log_scores)] * len(log_scores)
    return [exp(score - total) for score in log_scores]


def alias_actions(tokenizer, row, aliases):
    final = row["waves"][-1]["answerer_samples"][0]
    # End the exact response so a shorter alias and a longer alias sharing
    # its prefix represent disjoint outcomes in the summed likelihood.
    choices = dict.fromkeys((*tokenizer.encode(f"ANSWER: {name}", add_special_tokens=False), tokenizer.eos_token_id)
                            for name in aliases)
    assert choices and all(choices)
    return [{"prompt_ids": final["prompt_ids"], "completion_ids": list(alias),
             "sample_logprobs": [0.0] * len(alias), "temperature": 1.0}
            for alias in choices]


def message_calls(row):
    for wave in row["waves"]:
        yield from (write["call"] for write in wave["readers"] if write["call"]["completion_ids"])
        if wave is not row["waves"][-1] and wave["answerer"] is not None:
            call = wave["answerer_samples"][0]
            if call["completion_ids"]:
                yield call


def score_aliases(policy, pad, padding, boards, *, base=QWEN):
    import torch

    calls = [(alias, None) for group in boards for alias in group]
    scores = {}
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            for batch in training_replay_batches(base, calls):
                logp, mask = replay(policy, batch, pad, padding)
                for (call, _), value in zip(batch, (logp * mask).sum(dim=-1).tolist(), strict=True):
                    scores[id(call)] = value
    finally:
        policy.train(was_training)
    return [[scores[id(alias)] for alias in group] for group in boards]


def weights_and_actions(rows, boards, scores):
    by_task = defaultdict(list)
    for index, row in enumerate(rows):
        by_task[row["problem"]].append(index)
    board_rows, groups, actions = [], [], []
    coefficients = {key: [] for key in ("reader", "answerer_decision", "answerer_likelihood")}
    for task, indices in by_task.items():
        assert len(indices) == 4
        logs = [logsumexp(scores[index]) for index in indices]
        weights = posterior(logs)
        groups.append({"problem": task, "ess": 1 / sum(weight * weight for weight in weights),
                       "all_wrong": not any(rows[index]["em"] for index in indices)})
        for index, likelihood, weight in zip(indices, logs, weights, strict=True):
            row = rows[index]
            coefficient = weight - 1 / len(indices)
            messages = list(message_calls(row))
            actions.extend((call, coefficient) for call in messages)
            for call in messages:
                role = "answerer_decision" if ":answerer" in call["action"] else "reader"
                coefficients[role].append(coefficient)
            coefficients["answerer_likelihood"].append(weight)
            # The posterior derivative of logsumexp is the softmax over aliases.
            actions.extend((call, weight * mass) for call, mass in
                           zip(boards[index], posterior(scores[index]), strict=True))
            board_rows.append({"problem": task, "replicate": row["replicate"], "em": row["em"],
                               "log_likelihood": likelihood, "weight": weight, "message_coefficient": coefficient,
                               "alias_log_probabilities": scores[index]})
    return actions, {"boards": board_rows, "groups": groups, "coefficients": {
        role: {"count": len(vals), "mean": mean(vals), "sd": pstdev(vals), "min": min(vals), "max": max(vals)}
        if vals else None for role, vals in coefficients.items()}}


def collect_update(engine, step):
    rollout = collect(engine, "L", step, out=OUT, answerer_samples=4)
    items = {item.id: item for item in stage_d.train_items(list(dict.fromkeys(row["problem"] for row in rollout["rows"])))}
    boards = [alias_actions(engine.tokenizer, row, items[row["problem"]].answers) for row in rollout["rows"]]
    return rollout, boards


def train_update(trainer, padding, step, rollout, boards, adapter):
    from .ours_a19_train import policy_step

    policy, _, _, pad = trainer
    folder = OUT / "L" / f"update_{step}"
    rows = rollout["rows"]
    tasks = {row["problem"] for row in rows}
    path = folder / "alias_scores.json"
    if path.is_file():
        scored = read(path)
        if not scored.get("score_paths"):
            raise RuntimeError("Cached Arm L alias scores predate A60 scorer provenance")
    else:
        scored = score(QWEN, adapter, boards, folder, partial(score_aliases, policy, pad, padding))
        write_json(path, scored)
    actions, diagnostics = weights_and_actions(rows, boards, scored["log_scores"])
    update = policy_step(*trainer, padding, actions, len(tasks))
    return {"update": step, "task_normalizer": len(tasks), "alias_scores": source(path),
            "rollout": source(folder / "rollout.json"), "optimizer_step": update,
            "scoring": {key: value for key, value in scored.items() if key not in ("log_scores", "eager_vllm_calls")},
            "timing": rollout_timing(rollout), **diagnostics,
            "training_gpu_seconds": rollout["gpu_seconds"] + scored["gpu_seconds"] + update["gpu_seconds"]}


def evaluate(engine, step):
    items = stage_d.problems()
    dest = OUT / "L" / f"evaluation_{step}"
    summary = evaluate_rows(engine, dest / "ungated", items, train_answerer=True, triggered_relay=True)
    probe(engine, QWEN, items, dest / "injection_probe", dest / "ungated", train_answerer=True, triggered_relay=True)
    seconds = summary["timing"]["task"]["mean"]
    print(f"Arm L update {step} ungated evaluation mean {seconds:.3f} s/task.", flush=True)
    if seconds > TASK_SECONDS_LIMIT:
        raise SystemExit(TIME_STOP)


def completed():
    return all((OUT / "L" / f"evaluation_8/{name}/summary.json").is_file()
               for name in ("ungated", "injection_probe"))


def remaining():
    held = gpu_holds(ROOT / "logs", "train_a20_qwen35_9b_L_link*.log")
    return max(0, CAP - sum(int((stop - start).total_seconds()) + 1 for _, start, stop in held) - 16)


def cell():
    import torch

    from .ours_a42 import OUT as ADAPTER_CHECK

    assert read(ADAPTER_CHECK / QWEN / "summary.json")["passed"]
    qualified = read(ROOT / "results/train_a13" / QWEN / "padding.json")
    assert qualified["passed"]
    root = OUT / "L"
    done = max((step for step in range(1, UPDATES + 1) if (root / f"update_{step}/summary.json").is_file()), default=0)
    prior = ADAPTERS / f"update_{done}" if done else None
    started = monotonic()
    trainer = load_trainer(QWEN, prior, resume_optimizer=done < UPDATES)
    limit = int(environ["SWARM_A20_LINK_SECONDS"])
    export = qwen_serving_adapter(prior) if prior else None
    engine = None

    def rollout_engine(step):
        result = resident_engine(QWEN, training=True, async_scheduling=False, logits_processors=[PROCESSOR])
        try:
            if export:
                select_adapter(result, export, step)
        except BaseException:
            result.close()
            raise
        return result

    try:
        if done in (4, 8):
            engine = rollout_engine(done)
            evaluate(engine, done)
        for step in range(done + 1, UPDATES + 1):
            if step > 1:
                last = read(root / f"update_{step - 1}/summary.json")["training_gpu_seconds"]
                if monotonic() - started + last + 120 > limit:
                    return
            if engine is None:
                engine = rollout_engine(step - 1)
            rollout, boards = collect_update(engine, step)
            engine.close()
            engine = None
            torch.cuda.empty_cache()
            result = train_update(trainer, qualified["selected"], step, rollout, boards, export)
            target = ADAPTERS / f"update_{step}"
            target.mkdir(parents=True, exist_ok=True)
            trainer[0].save_pretrained(target, safe_serialization=True)
            if step < UPDATES:
                torch.save(trainer[1].state_dict(), target / "optimizer.pt")
            write_json(root / f"update_{step}/summary.json", result)
            print(f'Arm L update {step}: {result["training_gpu_seconds"]:.1f} training GPU s.', flush=True)
            old_export, export = export, qwen_serving_adapter(target)
            if old_export:
                rmtree(old_export, ignore_errors=True)
            if step > 1:
                (ADAPTERS / f"update_{step - 1}/optimizer.pt").unlink(missing_ok=True)
            if step in (4, 8):
                engine = rollout_engine(step)
                evaluate(engine, step)
    finally:
        if engine is not None:
            engine.close()
        if export:
            rmtree(export, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    action = parser.parse_args().action
    if action == "completed":
        raise SystemExit(0 if completed() else 1)
    if action == "remaining":
        print(remaining())
    else:
        cell()


if __name__ == "__main__":
    guarded(main)
