"""Credit calculations for the published Stage D baselines."""

from collections import defaultdict
from math import exp, tanh
from statistics import mean, pstdev


def magrpo_advantages(returns):
    """One centered joint return broadcast to all actions in a trajectory."""
    baseline = mean(returns)
    return [value - baseline for value in returns]


def c3_advantages(continuation_returns):
    """Compare each alternative with the other alternatives' pooled returns."""
    sums = [sum(values) for values in continuation_returns]
    counts = [len(values) for values in continuation_returns]
    total, count = sum(sums), sum(counts)
    return [reward / draws - (total - reward) / (count - draws)
            for reward, draws in zip(sums, counts, strict=True)]


def drmas_advantages(active_steps, epsilon=1e-6):
    """Normalize independently per active agent within a task rollout group."""
    by_agent = defaultdict(list)
    for agent, reward in active_steps:
        by_agent[agent].append(reward)
    statistics = {agent: (mean(rewards), pstdev(rewards) + epsilon)
                  for agent, rewards in by_agent.items()}
    return [(reward - statistics[agent][0]) / statistics[agent][1] for agent, reward in active_steps]


def grpo_advantages(returns, epsilon=1e-6):
    baseline = mean(returns)
    scale = pstdev(returns) + epsilon
    return [(value - baseline) / scale for value in returns]


def atgrpo_rewards(team_results, local_checks, alpha=1.0):
    return [alpha * team + (0.2 * well_formed + 0.8 * correct) * has_target
            for team, (well_formed, correct, has_target) in zip(team_results, local_checks, strict=True)]


def lead_reader_advantages(team_advantage, labels, progress):
    weight = 0.4 - 0.2 * min(1.0, max(0.0, (progress - 0.1) / 0.6))
    gates = [team_advantage if label * team_advantage >= 0 else 0.0 for label in labels]
    scale = weight / max(1, sum(value != 0 for value in gates))
    return [value * scale for value in gates]


def sharp_rewards(outcome, removed_outcomes, reader_process, answerer_process, planner_scale=1.0):
    credit = [outcome - removed for removed in removed_outcomes]
    planner_credit = planner_scale * mean(max(value, 0) for value in credit) if credit else 0.0
    reader_rewards = [0.9 * outcome + 0.9 * value + 0.1 * process
                      for value, process in zip(credit, reader_process, strict=True)]
    return reader_rewards, 0.9 * outcome + 0.9 * planner_credit + 0.1 * answerer_process


def ccpo_reader_rewards(joint, ablated, history=None, epsilon=1e-6):
    differences = [value - removed for value, removed in zip(joint, ablated, strict=True)]
    if history is None:
        return differences
    center, scale = history
    return [tanh((difference - center) / (scale + epsilon)) for difference in differences]


def ccpo_answerer_rewards(joint, solo, gain_history=None, joint_history=None, solo_history=None, epsilon=1e-6):
    if gain_history is None:
        return list(joint)
    gain_center, gain_scale = gain_history
    logit = min(20, max(-20, gain_center / (gain_scale + epsilon)))
    trust = 1 / (1 + exp(-logit))
    joint_center, joint_scale = joint_history
    solo_center, solo_scale = solo_history
    return [trust * (value - joint_center) / (joint_scale + epsilon)
            + (1 - trust) * (independent - solo_center) / (solo_scale + epsilon)
            for value, independent in zip(joint, solo, strict=True)]


def cosac_coefficients(features, returns, ridge):
    import numpy as np

    design = np.asarray(features, dtype=float)
    return np.linalg.solve(design.T @ design + ridge * np.eye(design.shape[1]), design.T @ returns)


def cosac_advantage(coefficients, held_action, replaced_action):
    import numpy as np

    difference = np.mean(held_action, axis=0) - np.mean(replaced_action, axis=0)
    return float(difference @ coefficients)


def maxrl_advantages(returns, epsilon=1e-6):
    """Algorithm 1's centered estimator, expressed for a subsequent group mean."""
    pass_rate = mean(returns)
    return [(value - pass_rate) / (pass_rate + epsilon) for value in returns]


def gae(rewards, values, *, discount=0.99, trace_decay=0.95):
    """Compute raw GAE and value targets with zero bootstrap at termination."""
    advantages = []
    carry, next_value = 0.0, 0.0
    for reward, value in zip(reversed(rewards), reversed(values), strict=True):
        carry = reward + discount * next_value - value + discount * trace_decay * carry
        advantages.append(carry)
        next_value = value
    advantages.reverse()
    return advantages, [value + advantage for value, advantage in zip(values, advantages, strict=True)]
