"""Amendment 24 task-split PPO wrapper for the published baselines."""

import argparse
from collections import Counter, defaultdict
from time import monotonic

from . import ours_a19_train as a19
from .ours_a12 import minibatches, replay, training_replay_batches
from .ours_a22 import STEPS
from .ours_v3 import source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

QWEN = a19.QWEN
AMENDMENT = ROOT / "amend/AMENDMENT_24_equal_step_baselines.md"
OUT = ROOT / "results/train_a24" / QWEN
ADAPTERS = ROOT / "adapters/train_a24" / QWEN
ARMS = {"BL-CCPO": "BL-CCPO", "BL-SHARP": "BL-SHARP", "BL-MaxRL": "BL-MaxRL",
        "BL-DrMAS-r2": "BL-DrMAS-r2", "BL-MAPPO": "BL-MAPPO", "BL-COSAC": "BL-COSAC",
        "BL-C3-8": "BL-C3", "BL-ATGRPO-8": "BL-ATGRPO", "BL-LEAD-8": "BL-LEAD",
        "BL-1GRPO": "BL-1GRPO"}


def call_key(call):
    return call["action"], call["seed"]


def rollout_context(rows):
    tasks, factual, readers = {}, set(), {}
    for row in rows:
        problem = row["problem"]
        episode = row.get("episode", f"{problem}/{row.get('replicate', 0)}")
        for call in a19.stage_d.all_calls(row):
            key = call_key(call)
            tasks[key] = problem, episode
            factual.add(key)
        for wave in row.get("waves", ()):
            for write in wave["readers"]:
                readers[episode, write["call"]["action"]] = (wave["wave"], write["reader"], write["share"])
        for group in row.get("atgrpo_groups", ()):
            for call in group["alternatives"]:
                tasks[call_key(call)] = problem, episode
    return tasks, factual, readers


def partition(rows, actions):
    tasks, factual, readers = rollout_context(rows)
    outputs = []
    by_task = defaultdict(list)
    for call, advantage in actions:
        action, seed = key = call_key(call)
        if key in tasks:
            problem, episode = tasks[key]
        else:
            # C3 samples extra actions directly from the engine with the factual episode ID.
            problem, episode = call["problem"], call["episode"]
        record = {"problem": problem, "episode": episode, "action": action, "seed": seed,
                  "text": call["text"], "advantage": advantage, "factual": key in factual}
        if reader := readers.get((episode, action)):
            record.update(zip(("wave", "reader", "share"), reader, strict=True))
        else:
            record["reader"] = None
        outputs.append(record)
        by_task[problem].append((call, advantage))

    # A12 omits zero terms. Retain zero-advantage calls when a KL term uses them.
    batches = minibatches(rows, by_task)
    return outputs, [(tasks, [entry for task in tasks for entry in by_task[task]]) for tasks, _ in batches]


def train_policy(trainer, padding, batch, shards, *, base=QWEN):
    import torch

    policy, _, _, pad = trainer
    started = monotonic()
    old = {}
    prompt_tokens = completion_tokens = 0
    with torch.no_grad():
        for _, shard in shards:
            for group in training_replay_batches(base, shard):
                logp, mask = replay(policy, group, pad, padding)
                for (call, _), values, valid in zip(group, logp, mask, strict=True):
                    old[id(call)] = values[valid].cpu()
                    prompt_tokens += len(call["prompt_ids"])
                    completion_tokens += len(call["completion_ids"])
    old_seconds = monotonic() - started
    steps = []
    for epoch in range(2):
        for tasks, shard in shards:
            result = batch.step(trainer, padding, shard, base=base, old_logp=old,
                                kl_divisor=len(batch.actions) if batch.sampled_trajectory_gradient else None)
            steps.append({**result, "epoch": epoch + 1, "tasks": tasks})
    assert len(steps) == STEPS
    return {"optimizer_steps": steps, "gpu_seconds": monotonic() - started,
            "old_policy_scoring": {"gpu_seconds": old_seconds, "wall_seconds": old_seconds,
                                   "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                   "cached_prompt_tokens": 0}}


def optimize(engine, trainer, padding, arm, step, folder, rollout, critic, *, benchmark=a19.stage_d.MUSIQUE):
    rows = rollout["rows"]
    assert len(rows) == 64
    path = folder / f"update_{step}/advantages.json"

    def save(actions):
        outputs, shards = partition(rows, actions)
        write_json(path, {"outputs": outputs})
        return shards

    if arm == "BL-MAPPO":
        items = {item.id: item for item in a19.stage_d.train_items([row["problem"] for row in rows], benchmark)}
        update = a19.mappo.train(engine, trainer, padding, critic, items, rows, save_actions=save)
        credit = {}
    else:
        batch, credit = a19.prepare_policy_batch(engine, arm, step, folder, rollout, benchmark=benchmark)
        update = train_policy(trainer, padding, batch, save(batch.actions))
        if arm == "BL-C3":
            mean_kl = sum(result["mean_kl"] for result in update["optimizer_steps"]) / 2
            update["next_kl_coefficient"] = a19.next_c3_kl(batch.kl_coefficient, mean_kl, len(batch.actions))
    update["advantages"] = source(path)
    return update, credit


def completed(arm):
    dest = OUT / arm
    return ((dest / f"update_{a19.UPDATES}/summary.json").is_file()
            and all((dest / f"evaluation_{step}/ungated/summary.json").is_file() for step in a19.EVALUATIONS))


def holds(arm):
    return list(gpu_holds(ROOT / "logs", f"train_a24_{QWEN}_{arm}_link*.log"))


def charged_seconds(arm):
    return sum(int((end - start).total_seconds()) + 1 for _, start, end in holds(arm))


def remaining(arm):
    return max(0, a19.CAP - charged_seconds(arm) - 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "completed", "remaining"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    if args.action == "completed":
        raise SystemExit(0 if completed(args.arm) else 1)
    if args.action == "remaining":
        print(remaining(args.arm))
    else:
        queue = ROOT / "queue"
        if (args.arm == "BL-LEAD-8" and (queue / "train_a24_BL-ATGRPO-8.link1-shell-error").is_file()
                and not (queue / "train_a24_BL-ATGRPO-8.done").is_file()):
            print("Deferring BL-LEAD-8 before model load so BL-ATGRPO-8 can resume first.", flush=True)
            raise SystemExit(75)
        a19.cell(ARMS[args.arm], run_name=args.arm, out=OUT, adapters=ADAPTERS, complete=completed,
                 link_env="SWARM_A24_LINK_SECONDS", optimize=optimize)


if __name__ == "__main__":
    guarded(main)
