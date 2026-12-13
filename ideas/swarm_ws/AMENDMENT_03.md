**Amendment 03 (registered before any stage-1 output of P-3, P-4 or P-5 exists). It replaces the rubric search by one derived method and lifts the hold of A08.**

The method is derived from one objective, solved problems per GPU-second, J = E[Y]/E[T]. The derivation is `DERIVATION_v1.md` (Chinese, in the workspace root, read-only). This file is its specification. Nothing in OURS is selected by search; constants come from formulas with measured inputs.

**1. OURS (the only method of ours).**
- Structure: append-only shared board, no role suffix, shared-first layout. Where every agent has the same information, a round is one N-way sampling from one prompt.
- Judge output, one fixed rubric (this is U6p plus one item; U1 to U5 are no longer alternatives): for each post, the list of its claims, and for each claim three yes/no answers: correct; new with respect to the board; needed to reach the answer. n_plus = number of claims with three yes. n_minus = number of claims judged not correct. Once per round, p_hat = the judge's probability that the current board is enough for a correct final answer, in steps of 0.1. Reward-time judge: frozen base (and, as a second setting where the smoke shows both models fit, frozen qwen38). The reward-time judge may see the reference solution for "correct" and "needed"; the run-time judge never does.
- Predicted contribution: c_hat = p_hat*(1-p_hat) * ( beta * delta^(R-r) * n_plus - gamma * n_minus ), r the round of the post. Three parameters (beta, gamma, delta), fitted by least squares on posts with measured c_sub (K=4), refitted every 256 episodes on all measured posts so far.
- Advantage: the two-level form of A07 with this c_hat.
- Run time, same c_hat and p_hat as the reward:
  - keep rule: a post of u tokens stays on the board iff (1-p_hat)*(beta*delta^(R-r)*n_plus - gamma*n_minus) > lambda_r*u, with lambda_r = ( t_c + kappa*(N*U*(R-r) + U_agg)/B ) / T. t_c, kappa, B and the GPU seconds T of an episode are the constants you measure (A07 point 9). This replaces "top ceil(N/2)".
  - stop rule: after round r, run round r+1 iff (1-p_hat_r) * w_bar_{r+1} > ln(1 + 1/r), where w_bar_{r+1} is the mean over calibration episodes of the summed bracket term of the kept posts of round r+1. R is the upper limit.
  - the judge role of the shared LoRA is trained toward the frozen judge's output (A04 d, weight 0.1).
- N: the largest N with (1-p)*beta*m*q*(1-q)^(N-1) >= 1/(N_k + N), N_k = W/(kappa*L), with p, beta, q (probability that one post supplies a given missing needed claim) and m (mean number of needed claims missing at round 1) estimated from the P-3 posts, rounded to {2, 4, 8, 16}. Until P-3 has run, N=4.
- Number of calibration posts: n_cal = 10*3*(2p(1-p)/K)/var(c_sub), computed from the first 200 measured posts, clamped to [200, 800].

**2. Stage 1, replacing P-3, P-4 and P-5 as registered.**
- P-3 (constants and the test of the credit formula). qwen35_9b and gemma4_12b, on T1, T2 and T4; untrained policy, plain blackboard, N=4, R=3. Draw posts by seed from development episodes; measure c_sub and c_rem with K=4 on n_cal posts (start with 200, extend to n_cal). On the same posts run the derived rubric with each judge setting, plus two references: the overall 0-to-10 score (U1) and post length (U0). Report: var(c_sub), p, the Monte Carlo variance, the A/A noise floor; the fit (beta, gamma, delta) with intervals; R^2 of the derived three-parameter form against c_sub, next to R^2 of U1 and U0 (each with its own least-squares scale); the same with the p_hat*(1-p_hat) factor removed and with delta fixed to 1; q, m and the N of section 1; lambda_r; w_bar. Cap 14 GPU-h.
- P-4 (prediction of learning efficiency, then cost of one run). From P-3 numbers and measured costs, write the predicted efficiency eta = rho^2 / cost of every training arm (team reward: var(c_sub)/(p(1-p)); C3-style: var/(var + 2p(1-p)/K); judge arms: their R^2; OURS: its R^2; costs per post in units of one post's generation, calibration included) into `plan/efficiency_prediction.json` before any training run. Then the learning-rate choice with R2 as registered, and OURS for 200 episodes on qwen35_9b x T1.
- P-5 as in amendment 01, with OURS as defined here.
- P-1 and P-2 unchanged; the "OURS, full" timing of A06 uses this method.

**3. What is withdrawn.** The selection rule among rubrics (CODEX_GOAL section 5, amendment 01 point 1 first bullet); U2, U3, U4, U5 and U6r as study arms; the grids over rho_cf, K, U, R and N; "top ceil(N/2)"; the mismatched-rubric ablation. Their code may stay; nothing runs them.

**4. Stage 3 list (replaces the ablation table of the design).** Each removes one derived element from OURS: (a) baseline layout in place of shared-first (the engine ladder E0 to E4); (b) overall score U1 in place of the derived rubric, same pipeline; (c) no calibration (beta = gamma = 1, delta = 1); (d) no p_hat*(1-p_hat) factor; (e) delta = 1; (f) keep everything; (g) no stop rule; (h) reward only, nothing at run time; (i) credit term only and team term only. Three-point checks of derived constants, each at half, value, double: N; n_cal; the keep threshold; the stop threshold. Smoke the switches (a) to (i) at toy size now.

**5. Baselines are unchanged**: R1 to R8 as defined, each in its own paper's form.

Caps: smoke 10 GPU-h, stage 1 40 GPU-h, as before.
