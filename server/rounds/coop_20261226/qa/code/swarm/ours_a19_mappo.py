"""Centralized MAPPO value estimation on question and pre-wave board state."""

from statistics import mean
from time import monotonic

from .ours_a12 import replay, training_replay_batches
from .ours_a13 import QWEN
from .ours_a19_credit import gae, grpo_advantages
from .ours_v4 import VALUE_PROMPTS, board_text
from .runtime import prompt_ids
from .training import ppo_loss


def attach(trainer, prior, resume):
    import torch

    policy, optimizer, parameters, _ = trainer
    width = policy.config.get_text_config().hidden_size
    head = torch.nn.Linear(width, 1, device=policy.device, dtype=torch.float32)
    torch.nn.init.orthogonal_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer.add_param_group({"params": list(head.parameters())})
    parameters.extend(head.parameters())
    history = {"mean_ema": 0.0, "square_ema": 0.0, "mass": 0.0}
    if prior is not None:
        checkpoint = torch.load(prior / "value.pt", map_location=policy.device, weights_only=True)
        head.load_state_dict(checkpoint["head"])
        history.update(checkpoint["history"])
        if resume:
            optimizer.load_state_dict(torch.load(prior / "optimizer.pt", weights_only=True))
    return head, history


def state_ids(tokenizer, item, wave):
    text = item.question + "\n\nBoard:" + board_text(wave["board_before"], prime=True)
    return prompt_ids(tokenizer, text, system=VALUE_PROMPTS["system"])


def values(policy, head, batch, pad):
    import torch

    longest = max(len(state["ids"]) for state in batch)
    ids, attention, ends = [], [], []
    for state in batch:
        prompt = state["ids"]
        missing = longest - len(prompt)
        ids.append(prompt + [pad] * missing)
        attention.append([1] * len(prompt) + [0] * missing)
        ends.append(len(prompt) - 1)
    ids = torch.tensor(ids, device=policy.device)
    attention = torch.tensor(attention, device=policy.device)
    hidden = policy.get_base_model().model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
    last = hidden[torch.arange(len(batch), device=policy.device), ends]
    return head(last.float()).squeeze(-1)


def moments(history):
    mass = history["mass"]
    if mass == 0:
        return 0.0, 1.0
    center = history["mean_ema"] / mass
    variance = history["square_ema"] / mass - center ** 2
    return center, max(1e-2, variance) ** 0.5


def observe(history, targets):
    beta = 0.99999
    history["mean_ema"] = beta * history["mean_ema"] + (1 - beta) * mean(targets)
    history["square_ema"] = beta * history["square_ema"] + (1 - beta) * mean(value ** 2 for value in targets)
    history["mass"] = beta * history["mass"] + (1 - beta)


def wave_calls(wave):
    calls = [write["call"] for write in wave["readers"]]
    if wave["answerer"] is not None:
        calls.append(wave["answerer_samples"][0])
    return [call for call in calls if call["completion_ids"]]


def prepare(rows, states, history):
    center, scale = moments(history)
    targets, active = [], []
    for row, sequence in zip(rows, states, strict=True):
        rewards = [0.0] * (len(sequence) - 1) + [row["em"]]
        advantages, returns = gae(rewards, [s["old_value"] * scale + center for s in sequence])
        for wave, state, advantage, target in zip(row["waves"], sequence, advantages, returns, strict=True):
            state["calls"] = wave_calls(wave)
            state["target"] = target
            targets.append(target)
            active.extend([advantage] * len(state["calls"]))
    observe(history, targets)
    normalized = iter(grpo_advantages(active))
    for sequence in states:
        for state in sequence:
            state["actions"] = [(call, next(normalized)) for call in state["calls"]]


def train(engine, trainer, padding, critic, items, rows, *, save_actions=None):
    import torch
    from torch.nn.functional import huber_loss

    start = monotonic()
    policy, optimizer, parameters, pad = trainer
    head, history = critic
    states = [[{"ids": state_ids(engine.tokenizer, items[row["problem"]], wave)} for wave in row["waves"]]
              for row in rows]
    flat = [state for sequence in states for state in sequence]
    value_batches = [flat[start:start + 8] for start in range(0, len(flat), 8)]
    with torch.no_grad():
        for batch in value_batches:
            for state, value in zip(batch, values(policy, head, batch, pad).tolist(), strict=True):
                state["old_value"] = value
    prepare(rows, states, history)
    if save_actions is not None:
        save_actions([(call, advantage) for state in flat for call, advantage in state["actions"]])
    value_mean, value_scale = moments(history)
    per_shard = len(rows) // 4
    shards = [[state for sequence in states[start:start + per_shard] for state in sequence]
              for start in range(0, len(rows), per_shard)]
    actor_batches = [list(training_replay_batches(QWEN, [action for state in shard for action in state["actions"]]))
                     for shard in shards]
    old_logp = {}
    replay_prompt = replay_completion = 0
    with torch.no_grad():
        for shard in actor_batches:
            for batch in shard:
                current, mask = replay(policy, batch, pad, padding)
                for (call, _), logp, valid in zip(batch, current, mask, strict=True):
                    old_logp[id(call)] = logp[valid].cpu()
                    replay_prompt += len(call["prompt_ids"])
                    replay_completion += len(call["completion_ids"])
    steps = []
    for _ in range(2):
        for shard, batches in zip(shards, actor_batches, strict=True):
            step_start = monotonic()
            optimizer.zero_grad(set_to_none=True)
            actor_count = sum(map(len, batches))
            actor_losses, value_losses = [], []
            for batch in batches:
                logp, mask, entropy = replay(policy, batch, pad, padding, entropy=True)
                old = torch.cat([old_logp[id(call)] for call, _ in batch]).to(policy.device)
                advantage = logp.new_tensor([adv for _, adv in batch]).unsqueeze(-1).expand_as(logp)
                loss_tokens = ppo_loss(logp[mask], old, advantage[mask]) - 0.01 * entropy[mask]
                loss = (loss_tokens / mask.sum(dim=-1).repeat_interleave(mask.sum(dim=-1))).sum() / actor_count
                loss.backward()
                actor_losses.append(float(loss.detach()))
            for offset in range(0, len(shard), 8):
                batch = shard[offset:offset + 8]
                estimated = values(policy, head, batch, pad)
                old = estimated.new_tensor([s["old_value"] for s in batch])
                target = estimated.new_tensor([(s["target"] - value_mean) / value_scale for s in batch])
                clipped = old + (estimated - old).clamp(-0.2, 0.2)
                loss = torch.maximum(huber_loss(estimated, target, delta=10, reduction="none"),
                                     huber_loss(clipped, target, delta=10, reduction="none")).sum() / len(shard)
                loss.backward()
                value_losses.append(float(loss.detach()))
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            seconds = monotonic() - step_start
            steps.append({"actor_loss": sum(actor_losses), "value_loss": sum(value_losses),
                          "gradient_norm": float(norm), "actions": actor_count, "states": len(shard),
                          "wall_seconds": seconds, "gpu_seconds": seconds,
                          "prompt_tokens": sum(len(c["prompt_ids"]) for b in batches for c, _ in b)
                          + sum(len(state["ids"]) for state in shard),
                          "completion_tokens": sum(len(c["completion_ids"]) for b in batches for c, _ in b),
                          "cached_prompt_tokens": 0})
    elapsed = monotonic() - start
    return {"optimizer_steps": steps, "value_mean": value_mean, "value_scale": value_scale,
            "gpu_seconds": elapsed, "wall_seconds": elapsed,
            "prompt_tokens": sum(step["prompt_tokens"] for step in steps) + replay_prompt
            + sum(len(state["ids"]) for state in flat),
            "completion_tokens": sum(step["completion_tokens"] for step in steps) + replay_completion,
            "cached_prompt_tokens": 0}
