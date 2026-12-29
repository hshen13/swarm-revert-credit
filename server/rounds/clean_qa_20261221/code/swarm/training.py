"""Per-action advantages and clipped PPO over the actual completion tokens."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import mean, pstdev
from time import monotonic

from .policy import completion_logprobs


@dataclass(frozen=True)
class Action:
    call: dict
    reward: float
    group: tuple
    fallback: tuple[int, int] | None = None
    direct_advantage: bool = False
    outcome_offset: float = 0.0


def advantages(actions, running_stats=None):
    groups = defaultdict(list)
    result = [0.0] * len(actions)
    for i, action in enumerate(actions):
        if not isfinite(action.reward) or not isfinite(action.outcome_offset):
            raise ValueError("All action rewards and outcome offsets must be finite")
        if action.direct_advantage:
            result[i] = action.reward
        else:
            groups[action.group].append(i)
    for indices in groups.values():
        first = actions[indices[0]]
        if len(indices) == 1 and first.fallback is not None and running_stats is not None:
            n, center, m2 = running_stats.get(first.fallback, (0, 0.0, 0.0))
            if n > 1 and m2 > 0.0:
                result[indices[0]] = (first.reward - center) / (sqrt(m2 / n) + 1e-6)
            continue
        rewards = [actions[i].reward for i in indices]
        center, scale = mean(rewards), pstdev(rewards)
        if scale:
            for i in indices:
                result[i] = (actions[i].reward - center) / (scale + 1e-6)
    return [value + action.outcome_offset for value, action in zip(result, actions, strict=True)]


def update_running_stats(actions, stats):
    for action in actions:
        if action.fallback is not None:
            n, center, m2 = stats.get(action.fallback, (0, 0.0, 0.0))
            delta = action.reward - center
            center += delta / (n + 1)
            stats[action.fallback] = (n + 1, center, m2 + delta * (action.reward - center))


def ppo_loss(new_logp, old_logp, advantage, clip=0.2, *, dual_clip=None):
    import torch

    ratio = (new_logp - old_logp).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    if dual_clip is not None:
        objective = torch.where(advantage < 0, torch.maximum(objective, dual_clip * advantage), objective)
    return -objective


def token_advantages(values, mask, actions):
    if all(not isinstance(weight, tuple) for _, weight in actions):
        return values.new_tensor([weight for _, weight in actions])[:, None].expand_as(values)[mask]
    flattened = []
    for call, weight in actions:
        length = len(call["completion_ids"])
        per_token = weight if isinstance(weight, tuple) else (weight,) * length
        if len(per_token) != length:
            raise ValueError("Each completion token requires exactly one advantage")
        flattened.extend(per_token)
    return values.new_tensor(flattened)


def update(policy, optimizer, actions, epochs=1, judge_targets=(), running_stats=None):
    """Compute old log probabilities before the single optimizer pass."""
    import torch

    started = monotonic()
    device = policy.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if not actions:
        raise ValueError("A PPO update requires policy actions")
    stats = {} if running_stats is None else running_stats
    adv = advantages(actions, stats)
    update_running_stats(actions, stats)
    sampled = [(a.call, value) for a, value in zip(actions, adv, strict=True) if a.call["completion_ids"]]
    token_count = sum(len(c["completion_ids"]) for c, _ in sampled)
    if not token_count:
        raise ValueError("A PPO update has zero completion tokens")
    supervised = [call for call in judge_targets if call["completion_ids"]]
    supervised_tokens = sum(len(call["completion_ids"]) for call in supervised)
    old = []
    policy.eval()
    with torch.no_grad():
        for call, _ in sampled:
            old.append(completion_logprobs(policy, call["prompt_ids"], call["completion_ids"],
                                           call["temperature"]).cpu())
    policy.train()
    groups = Counter(action.group for action in actions if not action.direct_advantage)
    mean_losses = []
    judge_losses = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for (call, value), before in zip(sampled, old, strict=True):
            if value == 0.0:
                continue
            new = completion_logprobs(policy, call["prompt_ids"], call["completion_ids"], call["temperature"])
            loss = ppo_loss(new, before.to(device), value).mean() / len(sampled)
            if not torch.isfinite(loss).item():
                raise RuntimeError("PPO loss is non-finite")
            loss.backward()
            total_loss += loss.detach().item()
        judge_loss = 0.0
        for call in supervised:
            logp = completion_logprobs(policy, call["prompt_ids"], call["completion_ids"])
            loss = -logp.sum() / supervised_tokens
            if not torch.isfinite(loss).item():
                raise RuntimeError("Supervised judge loss is non-finite")
            (0.1 * loss).backward()
            judge_loss += loss.detach().item()
        if any(adv) or supervised:
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            if not torch.isfinite(norm).item():
                raise RuntimeError("PPO gradient is non-finite")
            optimizer.step()
        mean_losses.append(total_loss)
        judge_losses.append(judge_loss)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = monotonic() - started
    return {
        "loss": mean_losses, "judge_loss": judge_losses, "judge_targets": len(supervised),
        "clip_range": 0.2, "judge_loss_weight": 0.1, "optimizer_passes": epochs,
        "judge_target_prompt_tokens": sum(call["prompt_tokens"] for call in supervised),
        "judge_target_completion_tokens": supervised_tokens,
        "nonzero_advantages": sum(value != 0 for value in adv),
        "nonzero_trained_actions": sum(value != 0 for _, value in sampled),
        "actions": len(actions), "groups": len(groups), "group_size_counts": dict(Counter(groups.values())),
        "direct_advantage_actions": sum(action.direct_advantage for action in actions),
        "running_advantage_stats": [[*key, *values] for key, values in sorted(stats.items())],
        "prompt_tokens": sum(c["prompt_tokens"] for c, _ in sampled),
        "cached_prompt_tokens": 0, "completion_tokens": token_count,
        "processed_prompt_tokens": sum(c["prompt_tokens"] * (1 + epochs * (value != 0))
                                       for c, value in sampled) + epochs * sum(c["prompt_tokens"] for c in supervised),
        "processed_completion_tokens": sum(c["completion_tokens"] * (1 + epochs * (value != 0))
                                           for c, value in sampled) + epochs * supervised_tokens,
        "forward_passes": len(sampled) + epochs * (sum(value != 0 for _, value in sampled) + len(supervised)),
        "wall_seconds": wall, "gpu_seconds": wall if device.type == "cuda" else 0,
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
    }
