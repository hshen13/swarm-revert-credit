# BL-COSAC

## Published update

Sections 4.2–4.5, equations (4)–(5), and Algorithm 1 fit a one-hot additive action reward model by ridge regression on joint rollouts. For each action, take the fitted reward under continuations holding that action fixed minus the fitted reward under continuations resampling it. The original algorithm updates per-agent policies in natural execution order. Appendix M's QA implementation bins canonical answer choices, uses eight joint rollouts and four fictitious samples per side, clip 0.2 with dual clip 3, and KL 0.001. Appendix N uses text embedding bins for code. [Paper v3](https://arxiv.org/html/2604.17693v3#S4)

No public official training repository was located.

## Stage D mapping

A reader slot or the answerer is an agent and a wave is a turn. Use an additive indicator for each agent, wave and canonical action bin. Use normalized posted VALUE text, NONE, invalid output, MORE or normalized final answer as the applicable bin. Fit joint terminal exact match. As in the paper's QA example, use canonical discrete actions without a learned encoder. This replaces fixed multiple-choice bins with observed open-answer bins and limits generalization to actions in the fit. Inactive slots contribute no feature. Conditional continuations use the same pre-wave board for all same-wave readers, and later waves depend on the edited board. No agent removal is required. The shared adapter forces a joint update under the common protocol in place of independent sequential policy updates. Preserve the two conditional draws with four fictitious continuations each and use the common LoRA, optimizer and learning rate.

Use the QA appendix's ridge lambda of 1.0 and fit once per task from its four factual trajectories. Terminal EM is the only outcome reward because only the final answer has a defined task target. The fictitious continuations run the same board transitions and receive only ridge predictions, with zero contribution from bins absent in the fit. Reader peers in the edited wave keep their observed outputs because their prompts are fixed before the wave. Use independent held and replacement draws because the shared-policy simultaneous-reader wave has no single natural ordering for reusing the previous actor's Q-set. Use raw credit with the published KL coefficient. The single shared optimizer step uses a snapshot ratio of one, where both clipping rules are inactive.

## CPU toy batch

For two observations with feature vectors [1,0] and [0,1], rewards [1,0] and illustrative ridge penalty 1, the fitted weights are [0.5,0]. Two keep continuations both with features [1,0] give mean fitted reward 0.5. Replacement continuations [0,1] and [1,0] give mean 0.25. The advantage is +0.25.
