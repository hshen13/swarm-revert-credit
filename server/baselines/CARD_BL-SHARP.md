# BL-SHARP

## Published update

Sections 4.2–4.4, equations (6)–(16), use terminal accuracy, a marginal credit and a process reward, with weights 0.9, 0.9 and 0.1. The published Shapley approximation is the full-coalition marginal, R(trajectory)−R(trajectory with worker masked). The planner's marginal is a scaled mean of the positive worker marginals. The process term is the mean validity of tool calls, zero when there are no calls. Each agent's combined reward is normalized across that agent's trajectories. The clipped policy ratio uses the sum of the agent's action log-probabilities along its trajectory. Appendix C gives G=8, LR 1e-5 and batch size 256, with no numeric planner scale, KL or clip specified. [Paper](https://arxiv.org/html/2602.08335#S4.SS2)

The paper describes the optimization procedure and reports a data release. No public official training repository was located.

## Stage D mapping

The answerer is the planner, reader slots are workers and wave is turn. To mask one worker, continue from its first active wave with that reader suppressed throughout the suffix, including its cards. Use the card validator as the tool process check. Only VALUE attempts invoke this check. The process score is the fraction that pass. No tool calls implies zero under equation (9), including for the answerer. Use planner scale 1, clip 0.2 and normalization epsilon 1e-6. Shared adapter, group four, learning rate and optimizer come from the common protocol.

Keep factual seeds for unaffected requests in the paired removal. Use one optimizer step at the snapshot policy, where the gradient of the clipped agent-trajectory ratio is the sum of its completion-token log-probability gradients.

## CPU toy batch

For joint reward 1, two masked rewards [0,1], and worker process scores [1,0.5], the worker marginal credits are [1,0] and the planner marginal with scale 1 is 0.5. Worker combined scores are [1.9,0.95]. With a synthetic planner process score 1, its combined score is 1.45. A second trajectory with first-worker score 0.1 yields normalized advantages +1 and −1 for those two first-worker observations before epsilon.
