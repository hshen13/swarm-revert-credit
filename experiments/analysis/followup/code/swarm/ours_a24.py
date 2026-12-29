from collections import defaultdict
from time import monotonic
from . import ours_a19_train as a19
from .ours_a12 import minibatches, replay, training_replay_batches
from .ours_a22 import STEPS

QWEN = a19.QWEN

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
