# BL-MaxRL

## Published update

Section 4, equations (9)–(10) and Algorithm 1. The conditional estimator averages successful trajectory score gradients, then subtracts the unconditional mean score gradient on groups with a success. In an objective averaged over N trajectories, the coefficient is (r − p̂)/p̂, where p̂ is the group's pass fraction; a group without success has zero gradient. This makes the practical compute index T=N−1. Section 5 varies N and trains on-policy with no importance ratio, clipping, KL or entropy bonus. [Paper](https://arxiv.org/html/2602.02710#S4)

The official implementation computes the same centered coefficients using p̂+1e-6 in the denominator. [Official code at 7197bbb](https://github.com/tajwarfahim/maxrl/blob/7197bbb46a2ecd866da52f6b401ff20a34fe9390/verl/trainer/ppo/core_algos.py#L402)

## Stage D mapping

A reader slot or the answerer is an agent. A wave is a turn. Reader outputs and answerer calls compose the joint trajectory with the sum of their token log-probabilities. Broadcast the trajectory coefficient to each action. Return is terminal exact match, using four independent trajectories per question, so T=3. No agent removal is needed. Apply the common adapter, optimizer, learning rate and runtime.

Use the same four-update rotation of the F task block and per-update injection rule as [BL-MAGRPO](CARD_BL-MAGRPO.md). Take one on-policy step per batch. The loss averages complete trajectory score functions as in Algorithm 1.

## CPU toy batch

For returns [1,0,0,0], p̂=1/4 and the coefficients before the average across the four trajectories are [3,−1,−1,−1], to rounding from epsilon. All-zero or all-one groups yield zeros.
