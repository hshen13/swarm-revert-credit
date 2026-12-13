# Amendment 20 — the board as a latent variable: maximize the likelihood of the correct answer

Applies to qwen35_9b stage D. It adds arm L and changes no registered run.

## 1. Why

**The swarm is a latent-variable model.**
- Readers (and the answerer's ANSWER/MORE decisions) produce a board B with probability π_θ(B | x). Within a wave, this factorizes over agents.
- The answerer then gives P_θ(y | B).
- The probability of the correct answer is the marginal likelihood
  P_θ(y* | x) = Σ_B π_θ(B | x) · P_θ(y* | B).
- By Fisher's identity, its gradient is an expectation under the posterior over boards, q(B) ∝ π_θ(B | x) · P_θ(y* | B):

  ∇ log P_θ(y* | x) = E_q[ Σ_messages ∇ log π_θ(m | o) + ∇ log P_θ(y* | B) ].

Every message on a board shares that board's posterior weight. No roles, critics, labels or counterfactual branches are needed. Self-normalized importance sampling over G boards per task gives the reweighted wake-sleep estimator (1406.2751). With a binary likelihood (EM) in place of P_θ(y* | B), it reduces to the MaxRL coefficient Y_g / k (2602.02710).

**Measured: the likelihood grades partial progress that EM scores as zero.** On the 50 B update-8 final boards, the F5 base-model scores give the following mean log10 P(y* | B) on boards that are wrong under EM (gold hops for measurement only):

| Chain hops on the board | Mean log10 P(y* \| B) | n |
|---|---|---|
| none | −7.83 | 6 |
| some | −4.61 | 12 |
| all | −1.42 | 11 |

For comparison, the mean on boards right under EM is −0.09 (n = 17).

- Under GRPO or MaxRL, a group of G boards that are all wrong carries no signal. That was 19/32 groups at G = 4 in the earlier grouped run.
- Under the likelihood, such a group is ordered by how far its chains got.
- The weight of a group's best board does not shrink with the task's success rate. This is the 1/J weighting of log J, which the rare relay successes need.

**Cost.** One teacher-forced prefill per final board, sharing the task prefix. There is no continuation and no branch replay. Arm E's evaluator needed 2,649 calls per update.

## 2. Update rule (arm L)

**L1 (rollouts).**
- G = 4 boards per task, 16 tasks per update (the same 64 rollouts per update as the grouped baselines, on their task schedule).
- Runtime I8⁗, sampling as in arm F.

**L2 (score).** For each board, s_g = Σ over gold aliases of the teacher-forced probability of `ANSWER: <alias>` at the final answerer prompt of that rollout.
- Use the sum over aliases. Different alias strings are disjoint outcomes.
- Use the adapter that generated the rollouts, with no gradient.
- Compute in log space.

**L3 (weights).** w_g = s_g / Σ_g′ s_g′ within the task, computed by log-sum-exp.

**L4 (loss).**
- Every token of every message on board g gets coefficient (w_g − 1/G). Messages are all reader outputs, posted or not, and the answerer's ANSWER/MORE outputs before the final call.
- The answerer term w_g · log P_θ(y* | B_g) is taken at the final prompt, teacher-forced on the gold answer as written in the item, with the alias set by L2.
- Sum over tasks and divide by the number of tasks, one constant for all roles (A18 F2).
- No other rescaling, no positive-mass normalization, no forced samples, no role labels, no critic.

**L5 (time).** As in A18 F4 and A56: λ = 0 while the ungated evaluation mean task seconds stay at or below 1.64.

## 3. Run

1. **D6, arm L.**
   - From the base model (update 0), U = 8.
   - The LoRA configuration, optimizer and learning rate are those of arm F.
   - Evaluations at updates 4 and 8: ungated, plus the injection probe.
2. **Order.** After arm F finishes and before the Amendment 19 baseline arms. Do not stop a running job.
3. **Cap.** 4 GPU-hours.

**CPU tests.**
- Weights by log-sum-exp match a direct computation on a toy group with probabilities spanning 1e-12 to 1.
- With binary scores, the reader coefficients equal MaxRL's Y_g / k_x − 1/G.
- Every message token on a board receives that board's coefficient.
- The alias sum is used, not the maximum.

## 4. Predictions

Gold hops are used for measurement only.

- **M-1.** Per update, at least 80% of groups whose four boards are all wrong under EM have effective sample size 1/Σw² below 3.5. The likelihood separates them.
- **M-2.** ρ, as defined in A18 §4, is at least 0.30 at L update 8.
- **M-3.** EM at L update 8 is above 25/50 at no more than 1.64 s. Report paired 95% CIs against D0′ (a′), D0′ (b′), P u8, B u8 and F u8.
- **Project targets**, reported as met or not met: EM at least 0.69, and mean task seconds at most 1.64.

## 5. Report

Add a section "Amendment 20" to `TRAIN_A13_REPORT.md` with:

- L rows in the D1 table format, with the relay breakdown, ρ and the injection probe.
- Per update:
  - mean log10 s_g split by EM and by the chain depth on the board;
  - the ESS distribution, and the share of all-wrong groups with ESS below 3.5;
  - the coefficient distribution of each role;
  - the scoring GPU-seconds;
  - the mean training-rollout time.
- M-1 to M-3 as passed or failed.

Record "Amendment 20 qwen35_9b L update 8 recorded" in STATE.

## 6. Unchanged

- Arm F and amendments 18 and 19.
- The hard rules. The training signal is the task answer, through P_θ(y* | B). Gold hops never enter training.
- Gemma and all other bases. Stage 2B stays held under A49.
