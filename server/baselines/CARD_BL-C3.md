# BL-C3

## Published update

Section 2.4, equations (3)–(4) and Algorithm 1, estimate each alternative's value as the mean terminal reward over independent continuations from the same recorded decision context. The advantage subtracts the mean terminal reward pooled over the continuations of the other alternatives. The training samples are the sampled alternatives and their own advantages. The clipped policy objective averages across completion tokens (Appendix B.2, equation (10), clip 0.2, one epoch). The main run starts adaptive k3 KL at 0.01 with target 0.1. Its two-agent tree uses two early alternatives, four continuations of each, and four final alternatives with one terminal reward each. [Paper v4](https://arxiv.org/html/2603.06859v4#S2.SS4)

The official reward-only credit provider computes the leave-one-out mean across siblings. Its published training recipe uses fan-out 2,4, the reward-only credit provider, and the adaptive k3 configuration. With equal continuation counts across siblings, the implementation equals equation (4). [Official credit provider at 6c6191a](https://github.com/EIT-EAST-Lab/C3/blob/6c6191ab892ca2b25180eb850454d9612ba3a5c2/c3/credit/provider.py) · [Official training contract at 6c6191a](https://github.com/EIT-EAST-Lab/C3/blob/6c6191ab892ca2b25180eb850454d9612ba3a5c2/c3/utils/paper_train_contract.py)

## Stage D mapping

A reader slot or the answerer is an agent, a wave is a turn, and each output supplies a decision context. Execute independent policy substitutions from the saved prefix and use terminal exact match. Reader alternatives go through I8⁗ card validation and the wave's other requests retain their pre-wave prompts. An answerer alternative ending the episode receives exact match immediately. An answerer alternative issuing MORE is followed by the normal relay. No agent removal is required.

Use two alternatives with four continuations for each reader or non-final decision, and four alternatives with one terminal score each at the final answerer. The executed sample is the first alternative. A non-final answerer alternative that terminates already has its return, so its four continuation values are identical and need no extra requests. The early continuations start from the recorded I8⁗ trajectory because the paper's fixed two-agent tree does not represent the stage-D frontier. Each uses separate seeds and counts against the GPU allowance. The factual budget is 64 trajectories per update, one for every F task. Use the common sampler, shared adapter, optimizer and learning rate. Use one accumulated clipped-policy step per update, with the current trainer as the snapshot policy and the frozen base as the k3 reference. The adaptive KL horizon is 10,000 sampled actions, following the OpenRLHF default. [OpenRLHF CLI](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/cli/train_ppo_ray.py)

## CPU toy batch

With continuation rewards [1,1], [0,1], [0,0], the three means are 1, 0.5 and 0. The leave-one-out baselines are 0.25, 0.5 and 0.75, so the advantages are +0.75, 0 and −0.75. For unequal continuation counts [1,1], [0], [1,0,0], the baselines are 1/4, 3/5 and 2/3, yielding +3/4, −3/5 and −1/3.
