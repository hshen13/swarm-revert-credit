from math import exp, tanh
from statistics import mean, pstdev

def grpo_advantages(returns, epsilon=1e-6):
    baseline = mean(returns)
    scale = pstdev(returns) + epsilon
    return [(value - baseline) / scale for value in returns]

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
