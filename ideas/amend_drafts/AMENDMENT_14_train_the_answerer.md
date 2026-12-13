# Amendment 14 — the answerer learns too (arm OA, stage D)

Registered before any run under it. Adds one arm to stage D of amendment 13 and changes the stage-D order and cap. Everything else in amendment 13 (runtime I8‴, the credit of arm O, the comparison arms, D0, D1, the predictions D-1 to D-4) is unchanged.

## 1. Why (measured on the qwen35_9b D0 rollouts; gold hops are used only to measure)

EM = q_¬L + P(L)·(q_L − q_¬L), with L = the last hop on the final board. Because q_¬L < q_L, EM ≤ q_L whatever the readers do.

1. **The frozen answerer caps EM below the target.** With the last hop on the board, the frozen answerer was right in 7/10 (D0 a), 16/26 (D0 b) and 15/24 (D0 c) tasks, 38/60 = 0.63 pooled. The project target EM ≥ 0.69 needs q_L ≥ 0.77 even at the largest reachable P(L), 0.88 (derivation v14, corollary gap:after). Of the 10 misses in D0 (b), 4 answers name an earlier hop's answer, 1 names another card's value and 5 are not the value of any card on the board.
2. **The answerer's credit is exact.** Given the board, the episode's EM depends only on the answerer's output. Samples drawn on the same board form a group whose mean is the exact conditional baseline; no credit assignment across agents is needed.
3. **Speed already meets the target.** D0 (b) took 1.548 s per task (5.3 × faster than the one-agent default's 8.22 s), D0 (a) 1.002 s.

## 2. Arm OA

Arm O of amendment 13 (runtime I8‴, reader credit, critic, injections, seeds, training tasks, U = 4 updates of 8 optimizer steps), with one change: the answerer is served with the same LoRA adapter as the readers, in training and in evaluation, and its outputs enter the policy gradient.

**Answerer samples.** At every answerer call of a training rollout draw G = 4 samples with distinct seeds on the same prompt. Sample 0 is the one the episode executes; the runtime is otherwise unchanged. Evaluation draws one sample, as in D1.

**Answerer reward R** for each sample:
- `ANSWER: x` → R = EM(x) with the registered scorer.
- At the final call, any other output → R = 0.
- `MORE` at a non-final call → R = the episode's EM when sample 0 was `MORE` (the episode continued); otherwise the sample is left out of the group.

**Advantage.** R minus the mean R of the samples kept in the group. The answerer is a role with this group baseline and the registered role normalizer and gradient norms. Reader outputs keep their amendment-13 advantages.

Update 0 of OA is D0 (a). Evaluations at updates 2 and 4 on the 50 development items with the D1 readouts.

## 3. Order and cap

qwen35_9b stage D runs D1 arm O, then OA, then GT, MC, MX, SF. The qwen35_9b stage-D cap becomes 12 GPU-hours counted from D0; if it cannot fit every arm, the arms run in that order and the report says which finished. The rest of the GPU order of amendments 13 and A45 follows unchanged.

## 4. Predictions (at U = 4)

- **E-1.** OA's q_L at least 0.77.
- **E-2.** OA's EM above D1 arm O's EM (paired over the 50 items).
- **E-3.** OA's mean task seconds at most 1.64.
- Project targets, reported as met or not met: EM at least 0.69 and mean task seconds at most 1.64.

A failed prediction is reported as failed.

## 5. Report

Add OA to `TRAIN_A13_REPORT.md` with the D1 readouts, plus: answerer calls per task, the share of answerer samples kept in groups, the answerer's mean advantage magnitude, and, by gold measurement only, the misses with the last hop on the board split into "names an earlier hop's answer" and "not the value of any card".

## 6. Unchanged rules

All rules of amendment 13 section 7.
