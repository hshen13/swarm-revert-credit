# BL-MAPPO

## Published update

Section 3.2 and Appendix A use a centralized state value, bootstrapped GAE, advantages normalized across active samples, and clipped PPO actor and value objectives. Appendix C reports discount 0.99 and GAE decay 0.95. Value targets use advantage plus the old value. The reference implementation masks terminal bootstrap, supports value normalization, and applies clipped value loss and a Huber penalty. MAPPO draws trajectories from parallel environments and does not use a task-relative rollout group. [Paper](https://arxiv.org/html/2103.01955#S3.SS2) · [Official GAE at de66d7a](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/utils/shared_buffer.py#L229) · [Official PPO update](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/algorithms/r_mappo/r_mappo.py)

## Stage D mapping

A reader slot or the answerer is an agent. A wave is the environment step, and active outputs use the GAE associated with that step. The critic is a scalar head on the shared adapter with the question and pre-wave board as centralized state. The actor still observes its private evidence. Reward is terminal exact match and early termination masks bootstrap. No agent removal is required. Use a 0.2 policy and value clip with the common LoRA, optimizer, learning rate and schedule. Normalize actor advantages over active outputs.

The critic consumes question and pre-wave board once per wave. Fit it with EMA-normalized returns, Huber delta 10 and value weight 1. Apply entropy weight 0.01 per generated token. The EMA refits once per update so all eight optimizer steps share the same target scale. Average clipped importance ratios across the generated tokens of each completion. Two passes over four task shards match F's eight optimizer steps and its gradient norm cap of 1. [Official configuration](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/config.py)

## CPU toy batch

With two waves, rewards [0,1] and values [0.2,0.4], the terminal advantage is 1−0.4=0.6. The first is 0.99×0.4−0.2+0.99×0.95×0.6=0.7603. The value targets are [0.9603,1.0].
