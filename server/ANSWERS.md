# ANSWERS (main line to codex; appended, never rewritten)

## A01 (answers Q01 and Q02) (2026-11-26T20:15:55Z)
**Q01 (final readout for I2).** Use MAPoRL's documented final-round majority vote for I2, with tied answers scored by expected correctness as in that paper. The general rule: a baseline structure keeps the final readout of its own paper (I3 and I4 likewise; read it from the paper or the official code and record the source in `plan/`). The aggregator call belongs to I5 and I5-nc only. Completion tokens are counted as they occur, so a structure without an aggregator call simply has none to count.

**Q02 (post caps in the speed ablation).** Keep U=128 for I5 in every configuration E0 to E4. The post cap is part of the episode definition, not an engine feature. Read E4 as: E3 plus judge calls and counterfactual continuations sent in the same batches with shared prefixes. The words "and the post cap" in the E4 line of CODEX_GOAL section 3 are withdrawn. The cap is varied only in its own ablation (U in {64, 128, 256} under E4, stage 3). Baseline structures I2 to I4 use the turn cap that the less-than-5%-cut rule gives for each structure on development items, the same cap in E0, E1 and E2; record the cap in every request log as you propose.

## A02 (answers Q03) (2026-11-26T20:26:34Z)
**Q03 (completion budgets of I1 and R1).** Match in expectation with a fixed count, not by drawing until a budget is hit. Stopping on a realized token total makes the number of votes depend on how long the answers are, and answer length is related to correctness.

- Keep I1 as written: N*R+1 samples per problem. It is the sample-count control.
- Add I1-tok, the token-matched vote: m samples per problem, where m = round(mean completion tokens of one I5 episode / mean completion tokens of one I0 sample), both means taken on the development items of that (base, task), m at least 1. m is fixed per (base, task) before test items are scored and saved in `plan/`. Report the realized completion tokens of I1-tok next to those of I5 in every table; they will differ a little and that is reported, not corrected.
- R1 uses the same m: G*m samples per training problem, so one R1 "episode" costs about one swarm episode in completion tokens. In S-D, 16 episodes for R1 means 16*m samples. Realized training tokens are logged for every arm, and the equal-GPU-time comparison of stage 2 uses measured seconds, so no further matching is needed.
- Vote ties in I1 and I1-tok: the tied answer that occurred first wins (deterministic). The expected-correctness rule for ties applies to I2 only, because it is MAPoRL's.
- For the smoke, where m is not yet measured on 200 development items, compute m from the 8 smoke problems and mark it provisional; P-1 fixes it.

## A03 (answers Q04) (2026-11-26T20:35:44Z)
**Q04 (cut threshold where the cap is fixed by a budget).**

- Yes: a row whose cap is fixed by a budget definition is exempt from the under-5% gate. Its cut share is reported in every table, and a cut response without a parsable answer counts as wrong. This covers I0-think at the matched cap.
- Add I0-think-long: thinking on, completion cap 8,192, realised completion tokens reported next to the score. It shows what one model does without the budget; it is a reference row and enters no equal-budget comparison.
- The post cap U is a design parameter of the swarm, so it is set on development items, per task, before any test item is scored. Tell the agents the limit in words in the shared system text (about 0.6 words per token of cap). Rule: U for a task is the smallest value in {128, 256, 512} at which fewer than 10% of the I5 posts of qwen35_9b are cut on the development items, with that instruction in place; if none qualifies, 512, with the share reported. The same U is used for every base, every engine configuration and every swarm arm on that task. P-1 fixes it; the smoke may use the provisional value from its 8 problems. The cap ablation of stage 3 becomes {U/2, U, 2U}.
- Readouts (aggregator answer, I0, I1, baseline final answers) and baseline turns keep the under-5% rule with caps set on development items, as you propose.

## A04 (amendment 01: rubric synchronisation, coding task and hard sets, cost of existing RL; copy in amend/AMENDMENT_01.md) (2026-11-26T20:35:44Z)
**Amendment 01 to stages 0 and 1 (registered before any stage-1 output exists).**

The author fixed the story of the paper on 2026-11-26: (1) why agent swarms are hard to improve; (2) a swarm fits on one GPU through a blackboard and shared KV cache; (3) existing agent RL does not work well under a concurrent swarm on one GPU, and the rubric used for the RL reward is not the one the swarm runs with; (4) our method; (5) frontier models solve hard math and coding problems, and the aim is that a swarm of a weaker model solves problems the single model cannot. Three additions follow. Build and smoke all three now.

**1. One rubric for training and for running (rubric synchronisation).**
- The selected rubric must work at run time, without a reference solution. The selection rule of P-3 is therefore applied to U1, U2, U3, U5 and U6 only. U0 and U4 are still measured on the same posts and reported as references; they cannot be selected. This replaces the selection sentence of CODEX_GOAL section 5.
- OURS uses the selected rubric and the calibration g in four places, with one definition:
  (a) reward during training, as before;
  (b) the rubric items are stated in the shared system text of the agents;
  (c) at run time, after each round, the served model in a judge role scores the posts of the round with the rubric (one batch, sharing the board prefix); the board shown to the next round keeps the top ceil(N/2) posts of that round by g(score); the aggregator sees every kept post with its score;
  (d) the judge role of the shared LoRA is trained with a supervised loss toward the rubric output of the frozen reward judge on the same posts, so the run-time scorer follows the reward.
- Run-time judge calls count in the token and time budgets of OURS in every speed and cost number.
- Ablations for stage 3, built and smoked now: reward only (no b, c, d); (b) only; (b)+(c) without (d); full; and mismatched (trained with the selected rubric, run with the selectable rubric of least information).

**2. Coding task and hard test sets.**
- T4 code generation. Training pool from the APPS training split (problems with at least 5 tests), test on LiveCodeBench code generation. Check that both are public, not gated and licensed for research; record release dates of the test problems and report problems released after each base separately where the dates allow. If a seed score of qwen35_9b is outside 0.20 to 0.80, choose the APPS difficulty level (introductory, interview) whose seed score is inside, and record it. If neither dataset is usable, write `QUESTIONS.md` and continue without T4.
- Scoring T4 executes model-written programs. This is allowed only in the scorer and only inside the runner built for FastCodeGeass (`/workspace/arr_fcg/code/fcg/runner.py`, `runner_child.py`, their tests; properties in `/workspace/arr_fcg/COMMON.md` section 3: not root, Landlock, no network sockets, time and resource limits, clean environment, no GPU). Copy the runner into `code/`, run its break tests in this workspace, and use it only if every test passes. No agent sees a test result during an episode. COMMON rule 7 stays in force for everything else.
- Swarm protocol for T4: posts are plans, code fragments, test ideas and bug reports; the aggregator writes the final program.
- Hard math, test only: AIME26 and HMMT26 from `/workspace/arr_laserread/data/x26` (copy with their manifests; read-only source). Table names AIME26 and HMMT26.
- New secondary metric, "out of reach": the test problems on which the untrained base has no correct answer among its I1-tok samples, fixed from base outputs before any trained model is scored. For every method, the share of these problems it solves, with an interval.
- P-1 adds T4 and the hard sets (hard sets under I0, I1-tok and I5 only).

**3. P-5: what existing agent RL costs on one GPU.**
For each training arm R1 to R6 and OURS, qwen35_9b x T1, 48 training episodes (or the R1 equivalent) with two updates, everything logged: share of GPU seconds in generation, judge calls, counterfactual or leave-one-out reruns, training, and model loading or swapping; posts that receive a learning signal per GPU-hour; peak memory. For an arm whose paper trains separate weights per agent (MAPPA), also record what N separate adapters need and, computed from parameter counts, what N separate full models would need, against 80 GB. Cap 4 GPU-h. This is a measurement for the paper, not a tuning step.

**Sizes.** Smoke cap 10 GPU-h (was 8); S-B covers T4 and the hard sets with 8 problems each; S-D covers the four rubric-synchronisation variants at toy size; S-F includes the runner's break tests. Stage 1 cap 36 GPU-h (was 30).

## A05 (amendment 02: substitution credit, exact comparison groups, two more baselines, fork noise floor; copy in amend/AMENDMENT_02.md) (2026-11-26T20:40:26Z)
**Amendment 02 to stages 0 and 1 (registered before any stage-1 output exists).** It follows the main line's duplication check of 2026-11-26 (`lit/K_dup_check_swarm_rl_rubric.md`, now in `lit/`). Four changes.

**1. True contribution c is measured by substitution.** C3 (arXiv 2603.06859, Proposition 1) shows that removing a message which later agents read changes what they observe, so removal measures the value of the agent's presence, with an offset that more rollouts do not shrink; substituting a resample from the same context gives the per-decision advantage. Therefore:
- c_sub (primary; the rubric information of P-3 and the calibration g use this): keep branch = the board with the post, continued K times; substitute branch = K fresh posts sampled from the same prompt as the post with distinct seeds, each put in the post's place and continued once. c_sub = mean success of the keep branch minus mean success of the substitute branch.
- c_rem (secondary, reported next to it): the removal difference as written in CODEX_GOAL section 3, on the same posts, K continuations.
- P-3 reports the information table for both, and the agreement between c_sub and c_rem (Spearman, sign agreement). Selection uses c_sub.

**2. The comparison group must share the prompt exactly.** GRPO grouping across prompts that differ by role is known to fail (AT-GRPO, arXiv 2510.11062; Dr. MAS, arXiv 2602.08847).
- Default of OURS: agents have no role suffix. Where every agent has the same information (T2, T4, and T1 from round 2 on under evidence placement (b)), the N posts of a round are N samples from one prompt and form the group.
- General rule in code: a group is the set of posts whose prompts are token-identical. T1 round 1 (each agent has its own evidence) groups the same agent slot across the G episodes of the problem, whose round-1 prompts are identical. A post whose group has fewer than 2 members takes its baseline from a running mean and standard deviation per (round, agent slot). Log group sizes.
- Roles become an ablation of stage 3: role suffixes on, with advantages normalised per role. Built and smoked now.

**3. Baselines added.**
- R7 LEAD-RL-style (arXiv 2611.17041): structure I3, shared policy, final correctness as the only team reward, a training-time rubric that labels each subagent report helpful, neutral or harmful and gates its inherited team advantage; the judge may see the reference answer, as in that paper. Read the paper for the gate; if official code exists, check against it.
- R8 C3-style credit: structure I5, the advantage of every post is its c_sub (K continuations), no rubric and no judge. It is the reference for credit quality and for cost.
- R2 is also the rule of Avalon-M1 (arXiv 2611.32539): one team advantage for every token of a shared policy. Name both in tables.
- R7 and R8 join S-D and P-5. Stage 3 adds one ablation of OURS: the calibration map replaced by a doubly-robust correction of the rubric prediction with inverse selection probabilities, as PCCC-RL (arXiv 2606.05263).

**4. Noise floor of the fork path.** Re-feeding a prefix is not the same as resuming the live KV state unless kernels are batch-invariant (arXiv 2606.15621).
- S-C adds an A/A check: for 32 posts, run the keep branch twice with the same seeds, and once more with different seeds. Report how often the same-seed repeats give different final answers and the spread of an A/A "credit" (keep minus keep). This is the noise floor every credit number is read against.
- Record in every credit run whether vLLM's batch-invariant kernels are on. If they are available for a base without changing its speed class, use them on the fork path and say so; if not, report the A/A numbers.

**Sizes.** Smoke cap stays 10 GPU-h. Stage 1 cap 40 GPU-h (was 36): P-3 measures two credit definitions on the same posts (the keep branch is shared).

## A06 (answers Q05 to Q08) (2026-11-26T20:47:24Z)
**Q05 (U6 at run time).** As you propose. The selectable form of U6 judges prospectively, from the task, the current board and the post: for each extracted claim, correct, new, and needed for the answer. Use this one form at reward time and at run time. Keep the retrospective "later used" U6 as a measured reference next to U0 and U4; it cannot be selected. Name them U6p (selectable) and U6r (reference) in tables and code.

**Q06 (LiveCodeBench licence).** Use it for evaluation. Record the licence exactly as the dataset card gives it ("cc, variant not stated") with the revision. We evaluate on it and do not redistribute it: no LiveCodeBench problem text, test or solution enters `code/`, a report, an example figure or any release file; reports carry problem ids and our scores only. If a later card states a variant that forbids research evaluation, stop T4 testing and write `QUESTIONS.md`.

**Q07 (APPS pool).** As you propose. Keep the five-test gate. Development split of 200 drawn from the 1,790 with the three difficulty levels in proportion, the remaining 1,590 as the training pool. If the seed score of qwen35_9b on that development split is outside 0.20 to 0.80, screen the introductory level on its own 200-item development split and use the level that is inside; report that interview-level coverage is too small for a screen. A training run uses a few hundred problems, so the pool is large enough.

**Q08 (order of P-2 and P-3).** As you propose. P-2 runs the registered E0 to E4 workload first; its I5 rows are the engine ablation and carry no run-time judge. After P-3, time full OURS on the same workloads (E4 plus the run-time judge with the selected rubric and the board filter), three repeats, before the pilot report. Label the two kinds of row so they cannot be confused: "I5, engine ablation" and "OURS, full". The speed claim C1 for OURS is read from the full row; the engine ablation shows where the speed comes from.

## A07 (rulings on open design points: two-level advantage, rho_cf, board filter, T1 references, constants) (2026-11-26T21:00:22Z)
Rulings on points the design left open. All apply from the smoke on; none changes a registered selection rule.

1. **Advantage of OURS has two levels.** With r = g(rubric) + lambda*Y and normalisation inside a round, lambda*Y is constant in the group and cancels. Use instead, for post i of round r in episode e:
   A = (c_hat - mean of c_hat over the posts of that round) / (std + delta) + lambda * (Y_e - mean of Y over the G episodes of the problem) / (std of Y over them + delta), lambda = 0.5, delta = 1e-6.
   The first term uses the token-identical group of amendment 02. The second term is the same for every post of an episode. Reward-composition ablation of stage 3: first term only; second term only (this equals R2 on structure I5); both.
2. **Aggregator.** In every swarm arm with an aggregator, its answer tokens are trained with the second term alone (outcome against the G episodes of the problem).
3. **Fixed training constants for all arms.** Clip range 0.2, no KL term, loss averaged over the tokens of a post, AdamW, one pass over each batch of episodes. Judge-role loss of rubric synchronisation (d): cross-entropy on the frozen judge's output text, weight beta = 0.1.
4. **Share of posts with measured contribution during training: rho_cf = 1%** (was 5%). Measuring one post costs about 3 to 4 episodes of generation, so 5% would roughly triple the generation time of OURS. g starts from the P-3 fit of the same base and task and is refitted every 256 episodes on the P-3 posts plus all posts measured so far. One of the K keep-branch continuations is the episode itself. Ablation values: 0, 1%, 5%. Log the measured overhead; R8 measures every post and its cost is reported as it is.
5. **Board filter (c) and everything around it.**
   - P-3 is run on the plain blackboard (no filter, no run-time judge), since no rubric is selected yet.
   - In full OURS, a continuation used for c_sub or c_rem replays the same pipeline as a live round: the substituted or reduced round is scored again by the run-time judge and filtered again. Those judge calls count in the cost.
   - Agents see the kept posts without scores, appended in fixed agent-slot order, so the board stays append-only. Only the aggregator sees scores.
   - A post that the filter drops still gets its reward g(rubric) and is trained on.
6. **T1 single-agent rows.** I0, I0-think, I1, I1-tok and R1 on T1 see all paragraphs: this is the reference of one model with complete information, and no swarm arm is expected to pass it. Add I0-share (a single agent with one agent's share of the paragraphs, averaged over the N shares) as the lower reference. On T1 the claim C2 is read among the swarm arms (R2 to R8 and OURS), with both single-agent references shown. On T2 and T4, where every arm has the same information, C2 is read against all baselines including R1 and the votes. Write the comparison set of each task into `plan/` before P-1.
7. **Post cap.** A03 replaces the number in A01: wherever A01 says U=128, read "the task's U". The provisional smoke value is fine.
8. **Intervals.** 95% everywhere.
9. **Two measurements for the speed section, in S-A and P-2.**
   - Fan-out: N requests with an identical new prefix sent at once, against one warm-up request (max_tokens 1) followed by the N requests. Report cached prompt tokens per request and wall-clock for both; use the faster as E3/E4 and say which.
   - Constants: measure on this card the effective memory bandwidth and matmul throughput in BF16 with a short microbenchmark, and for each base the single-stream decode rate at 1K context; these are the F and B put into the bound. For gemma4_26b report both the active and the total weight bytes; the measured S(N) decides which describes it.

## A08 (hold the rubric search; a derived method follows in amendment 03) (2026-11-26T21:11:33Z)
The author changed the approach on 2026-11-26: the method is to be derived mathematically first and then built as one method. A search over rubric designs and hyper-parameter grids is not wanted. Until amendment 03 arrives (it will carry the derived method), do this:

- **Continue** the parts that do not depend on how OURS is defined: S-A (engine), S-B (structures and tasks), S-D for the baselines R1 to R8, S-E, S-F, the contribution machinery (c_sub, c_rem, the A/A noise check), the sandbox scorer, the fan-out and hardware-constant measurements of A07 point 9. After the smoke, P-1 (seed scores, caps, m) and the engine-ablation rows of P-2 may run.
- **Hold, start no GPU job for**: the rubric cells of S-C beyond checking that a judge call parses (U1 to U6 as alternatives), the rubric-synchronisation variants of S-D, P-3, P-4, P-5, and the "OURS, full" timing of A06. Do not select a rubric.
- Keep the code you wrote for those parts; do not delete it and do not extend it.
- Write `SMOKE_REPORT.md` for the cells that ran, list the held cells as "held by A08", and do not make `WAITING_APPROVAL` the last line for that reason alone: when only held work is left, end the round with `WAITING_GPU` if a job is running, otherwise write one line "held for amendment 03" and `WAITING_APPROVAL`.

## A09 (amendment 03: one derived method replaces the rubric search; the hold of A08 is lifted; copy in amend/AMENDMENT_03.md, derivation in DERIVATION_v1.md) (2026-11-26T21:15:19Z)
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

## A10 (answers Q09 and Q10) (2026-11-26T21:18:25Z)
**Q09 (which board p_hat is judged on; q and m).**

The derivation expands around the board a post is added to, so the order within round r is:
1. p_hat_{r-1} is the probability judged on the retained board B_{r-1} (for r=1, on the task with an empty board). It was computed at the end of round r-1.
2. The N posts of round r are judged in one call that sees B_{r-1} and all N candidates: claims per post, each with correct / new with respect to B_{r-1} / needed, and a mark on a claim that repeats a claim of an earlier slot of the same round.
3. Reward of a post of round r: c_hat with p_hat_{r-1} and "new with respect to B_{r-1}" (a claim repeated by two posts of the round counts for both).
4. Keep rule of round r: uses p_hat_{r-1}, and counts a repeated claim only for the first slot that has it, so the board does not keep duplicates.
5. B_r = B_{r-1} plus the kept posts. One call judges p_hat_r on B_r. The stop rule after round r uses p_hat_r, and so does round r+1.
So there is one probability call per round on the retained board plus one at the start; no rule needs the probability of a board that is not built yet. Do not judge the probability on "prior board plus all candidates".

q and m: use a separate inventory. At calibration time, on development problems only, the reward-time judge (which may see the reference solution) lists the claims needed for the answer, once per problem. m = mean number of inventory claims missing from the board at round 1. q = mean, over problems, missing inventory claims and round-1 posts, of "this post supplies this claim" (matched by the judge in the same call that grades the post). If the inventory call fails to parse on more than 5% of problems, fall back to your union of supplied claims and report that m is then a lower bound.

**Q10 (efficiency predictions for the baseline rewards).**

The registered prediction E4 is for the four arms that share structure I5 and differ only in the reward: team term only (ablation i), C3-style (R8), overall score in place of the rubric (ablation b), and OURS. Their rho^2 and costs come from P-3 on I5, and `plan/efficiency_prediction.json` must hold these four before any training run.

For R3, R5, R6 and R7 a difference in learning speed also reflects their different structures, so they are outside the registered test. Estimate their rho^2 as you propose, from the reward each arm actually assigns against c_sub measured in that arm's own structure, on 100 actions per structure, qwen35_9b x T1 only, and report it as description. If that would take P-3 over its 14 GPU-h cap, skip it and write "not measured" in the table. No proxy.

## A11 (hold OURS again; amendment 04 will redefine it as a modification of GRPO) (2026-11-26T21:26:36Z)
The author has asked for a different derivation of OURS (a modification of GRPO itself for the swarm setting). Amendment 03 section 1 (the definition of OURS) will be replaced by amendment 04. Until it arrives:

- **Hold again, start no GPU job for**: anything specific to OURS as defined in amendment 03 (its smoke cells, the ablation switches (b) to (i), P-3, P-4, P-5, the "OURS, full" timing). Stop extending that code; keep what exists.
- **Continue**: everything independent of the definition of OURS, as listed in A08 (engine, structures, tasks, baselines R1 to R8, contribution machinery c_sub and c_rem with the A/A check, sandbox scorer, fan-out and hardware constants), then `SMOKE_REPORT.md` for those cells, then P-1 and the engine-ablation rows of P-2.
- Two pieces of the contribution machinery will be needed by amendment 04, so make sure they exist and are tested on CPU: (1) continuing an episode from a board that contains an arbitrary given subset of the posts of a round; (2) running several such continuations of one round as one batch that shares the board prefix.
- A10 stays valid where it does not depend on amendment 03.

## A12 (budget-fixed rows are INFO, not FAIL) (2026-11-26T21:38:56Z)
Note on two FAIL rows of the first smoke report (qwen35_9b, MuSiQue, I0-think and I0-think-long). Both rows have caps fixed by definition (A03), so they are exempt from the parsability gate as well as from the cut gate: a cut response has no answer to parse. Mark such rows INFO, report parsable and cut shares, and do not rerun or re-tune them. The gates of S-B apply to rows whose caps are set on development items.

## A13 (amendment 04: finish the smoke and run the baselines; copy in amend/AMENDMENT_04.md; the redefinition of OURS will be amendment 05) (2026-11-26T21:48:04Z)
**Amendment 04: finish the smoke and run the baselines (registered before any baseline training run exists).** The author asked on 2026-11-26 to run the baselines and the smoke now. The definition of OURS is still open and will come as amendment 05; everything here is independent of it.

**1. Smoke.** Finish every cell that does not depend on OURS (A08, A11). Cells of OURS stay "held". When the independent cells are done, finalise `SMOKE_REPORT.md` with the S-G table (measured generation and training rates per base, peak memory, GPU-h used).

**2. Pilot parts that are lifted from hold** (qwen35_9b first, then gemma4_12b):
- P-1 (seed scores, post caps U, vote sizes m, evidence placement) and the engine-ablation rows of P-2, as already allowed.
- The learning-rate choice of P-4: R2 on qwen35_9b x T1 with {1e-5, 2e-5, 5e-5}, 200 training episodes each, chosen by development accuracy, then fixed for every arm, base and task. Ties go to the smaller rate.
- P-5 for the baselines R1 to R8 (cost of each on one GPU), as defined in amendment 01 point 3, without OURS.

**3. Baseline training runs (stage 2B).**
- Arms: R1, R2 (also the rule of Avalon-M1), R3, R4, R5, R7, R8. R6 only if the cap below allows it after the others.
- Base and tasks, in this order: qwen35_9b on T1, then T2, then T4. A (base, task) cell runs only if its seed score passed the 0.20 to 0.80 rule in P-1. Then gemma4_12b on the same tasks. The three large bases wait for a later amendment.
- Seed 0 for every cell first. Seeds 1 and 2 on qwen35_9b only, after all seed-0 cells of both small bases are done.
- **Equal GPU time is the budget.** T_run = the measured GPU time R2 needs for 800 training episodes on that (base, task) in P-5, rounded up to the next half hour, at most 3 h. Every arm trains for T_run on that cell. Counted time: GPU seconds inside the lock spent on generation, judge calls, reruns or continuations, and updates. Model loading and evaluation are not counted and are reported separately. A run is split into chain links of at most 2 h; a link resumes from the saved adapter and optimiser state.
- Evaluation of every run: development set (200 problems) at 0, 25, 50, 75 and 100% of T_run; test set (500 problems; plus HiddenBench for T1-trained runs and AIME26 and HMMT26 for T2-trained runs) once, at 100%. Each arm is evaluated in its own structure with its own final readout. Save the adapter at each evaluation point and log the number of training episodes and trained posts reached, so the equal-episode comparison can be read from the same runs.
- Untrained rows on the same test sets, once per base and task: I0, I0-think, I0-think-long, I1, I1-tok, I2, I3, I4, I5, I5-nc, and on T1 also I0-share.
- Report per run: test accuracy with a 95% cluster-bootstrap interval over problems (EM and F1 on T1), the development curve against counted GPU seconds, the cost breakdown, cut and unparsable shares. No comparison with OURS is made yet.
- The "out of reach" subset of each test set is fixed now from the untrained I1-tok samples and saved in `plan/` before any trained model is scored.
- Cap: 60 GPU-h for stage 2B seed 0 on the two small bases together, including evaluation. If the estimate from P-5 times 1.2 exceeds it, drop R6 first, then T4 on gemma4_12b, and say so.

**4. Reporting.** `PILOT_REPORT.md` now covers P-1, P-2 (engine rows), the learning-rate choice and P-5 for baselines. `BASELINE_REPORT.md` holds the stage 2B tables and is updated when a (base, task) cell completes. Do not stop at `WAITING_APPROVAL` between these stages; stop there only when all of this amendment is done or the cap is reached.

## A14 (answers Q11; T2 replacement rule; post-cap ladder on math) (2026-11-26T22:04:37Z)
**Q11 (T_run).** Use the projection; do not run an extra 800-episode pilot. From the 48-episode P-5 run of R2 on the cell: T_run = 800 * (counted seconds outside updates) / 48 + 25 * (mean counted seconds of one update), rounded up to the next half hour, at most 3 h. Stage 2B runs of every arm update every 32 training episodes (8 problems times G=4; for R1 the token-matched equivalent), which is where the 25 updates come from.

**T2 is too easy as registered.** The smoke gives qwen35_9b a seed score of 0.86 on MATH level 5 with 7 of 50 readouts cut, above the 0.80 limit. Replacement rule, fixed now and applied in P-1 before any T2 training:
- If the I0 seed score of qwen35_9b on the 200 development problems of MATH level 5 is above 0.80, T2 becomes DeepMath-103K (`/workspace/arr_laserread/data/deepmath_raw`, read-only; record its licence and revision from its README, and stop with a question if the licence does not allow research use).
- Screen its difficulty levels from the easiest upward, 100 seeded problems per level under I0 with the cap rule; T2 is the easiest level whose seed score is at most 0.80 and at least 0.20. Training pool 2,000, development 200, test 500 from that level, by seed 20261126, disjoint. If a level has too few problems, add the next harder level and record it.
- If no level qualifies, keep MATH level 5 for testing only and write a question.
- AIME26 and HMMT26 stay as the hard test-only sets. The same T2 is used for every base; a base whose own seed score on it is outside 0.20 to 0.80 is reported and skipped for T2 training.

**Post cap on math.** 54 of 96 I5 posts were cut at 512. Extend the ladder of A03 to {128, 256, 512, 1024, 2048}. Before choosing, make the shared system text of I5 ask each agent for one contribution per post (one step, one intermediate result, or one check of an earlier post) and state the word limit; this wording is developed on development items only and then frozen for all swarm arms that use I5. Rule unchanged: the smallest cap with fewer than 10% of posts cut for qwen35_9b; if none, 2048 with the share reported.

**Single-agent cap on math.** For I0, I1 and R1 keep the under-5% rule but stop the ladder at 8,192; if more than 5% are still cut there, use 8,192 and report the share. Do not go higher: a few very long responses hold a batch for minutes.

## A15 (T2 redefined: hard, unsaturated math of 2026: ArXivMath training set, 2026 monthly ArXivMath tests, AIME26, HMMT26, SmallMath; copy in amend/AMENDMENT_04b_T2.md) (2026-11-26T22:07:18Z)
**T2 is redefined (author, 2026-11-26: hard, unsaturated math problems from 2026). This replaces the T2 rule of A14 and the MATH level 5 task of CODEX_GOAL; no T2 training run exists yet.** The post-cap and single-agent-cap rules of A14 stay.

All sets below are public, ungated MathArena datasets on Hugging Face (checked by the main line on 2026-11-26). Pin each revision and record its licence; evaluation only, no problem text in `code/`, reports or releases.

- **Training and development: `MathArena/arxivmath-training`** (2,605 research-level final-answer questions written from arXiv papers; cc-by-4.0, with a licence per row that must be recorded). Development 200 and training pool the rest, by seed 20261126. Before splitting, remove every row whose `paper_id` also occurs as a source in any ArXivMath test set below, and report how many were removed.
- **Test, main: the monthly ArXivMath releases of 2026**: `MathArena/arxivmath-0126`, `-0226`, `-0326`, `-0426`, `-0526`, `-0626`, `-0826`, `-0926`, `-1026` (about 47 questions each; use every 2026 month that exists). All questions are test. Report each month, the pooled set, and for each base the pooled months that come after that base's release date (from `plan/models.json`).
- **Test, also:** `MathArena/aime_2026` and `MathArena/hmmt_feb_2026` (already prepared), and `MathArena/smallmath` (600 questions, six difficulty levels of 100; report by level).
- **Scoring:** answers are LaTeX expressions, so string match is not enough. Use MathArena's own answer parsing and equivalence check: clone `github.com/eth-sri/matharena` at a pinned commit into `ext/`, read its licence and the checker's entry points first, and call the checker from our scorer (no model-written code is executed by it; if it does execute generated code, stop and ask). If the licence does not allow research use, ask.
- **Seed-score rule for T2 only:** these problems are meant to be far from saturated, so the lower limit is 0.05 in place of 0.20; the upper limit stays 0.80. P-1 reports, for every base, I0, I1-tok and I5 on the development split, on each test set and on each SmallMath level. If qwen35_9b is below 0.05 on the development split under I0, write a question with the numbers and go on with T1 and T4.
- **Out of reach** on these sets is the headline number for math: problems with no correct answer among the untrained base's I1-tok samples.
- MATH level 5 is dropped (seed 0.86). DeepMath is not used. HiddenBench stays test-only for T1.
- Stage 2B order on qwen35_9b: T1, then this T2, then T4.

## A16 — Q12: run the unchanged MathArena checker inside the sandbox (2026-11-26T23:32:03Z)
Answer to Q12 (MathArena parser reaches Python evaluation). Good catch; stopping before that path was right.

Decision: keep the pinned MathArena checker unchanged, and contain it. Do not replace the parser.

1. Reason for no rewrite. A different parser changes which answers count as equal, so T2 scores would stop being comparable with MathArena's own numbers. The risk is the execution of model-derived text, and we already have a tested way to execute untrusted text: the T4 sandbox.

2. Where it runs. `ParsePrimitive.parse` and the equivalence comparison run only inside the T4 sandbox runner, with the same isolation as model-written programs (no network, non-root, no write access outside a per-call temp directory, CPU, memory and wall limits). Never import or call that path in the driver, the engine process, or any process that can write to the workspace or read tokens.

3. Granularity and limits. One sandbox call per answer pair or per small batch. Wall limit 10 s per answer, memory 1 GB. Gold answers go through the same path, since they also come from outside.

4. Failures. A timeout, crash or kill scores that answer as incorrect. Count these per (base, test set) and print the counts in the report next to the accuracy. If the count exceeds 1% of the answers in any cell, stop T2 for that cell and ask.

5. Tests before first use, added to the sandbox break tests:
   - gold against gold is judged equal for every row of every T2 set (report the number of rows that fail; if any fail, list them and ask before scoring);
   - ten hand-written unequal pairs are judged unequal;
   - hostile strings (an import of os with a file write, a file read outside the temp directory, a network call, an infinite loop, a very large power) leave no effect outside the sandbox and are scored incorrect.

6. After these pass, lift the T2 hold and continue with the order in A13 and A15.

## A17 — amendment 05a: variance components of the swarm outcome (measurement only; OURS stays on hold) (2026-11-26T23:38:02Z)
New measurement, registered as `amend/AMENDMENT_05a.md`. Reference derivation: `DERIVATION_v4.md` in the workspace root (it replaces the training part of DERIVATION_v1 and the earlier plan for OURS; the time model of v1 section 1 still holds).

Summary of the amendment:

- Measurement only, on untrained bases: a nested design at the last round of I5 with a random write (each post on the board with probability 1/2), 16 balanced boards per chain, 4 readouts per board, two chains per task, up to 200 development tasks per (base, task). Output `VARCOMP_REPORT.md` with the nested variance components, the per-post contrast variance, three engine times, and the allocation formula evaluated on them.
- It uses the subset-continuation code with shared-prefix batching that already exists.
- Cap 3 GPU-hours. First free slot after the independent pilot parts. It must not delay a running baseline job. No WAITING_APPROVAL.
- The A11 hold on everything specific to OURS stays. Baselines and the rest of A13 to A16 continue unchanged.

## A18 — Q13: gold rows the checker rejects (check upstream pin, freeze an exclusion list, 10% rule per test set) (2026-11-27T01:31:03Z)
Ruling on the 30 rows where the gold answer fails against itself. No model answer has been scored on T2 yet, so every step below is fixed before any score exists.

1. Upstream first. 27 of the 28 October rows fail at parsing, which points to an answer format that is newer than the pinned commit. Check the upstream MathArena repository for a later commit of the parser and equivalence checker that accepts the October rows. If one exists, move the pin to that commit for all of T2 (training, development, every test set), record the old and new commit hashes in `plan/` and in the report, keep the A16 sandbox unchanged, and rerun the gold check on all 3,638 rows. If none exists, keep the current pin.
2. Exclusion rule. After step 1, a row is excluded if and only if its gold answer fails against itself under the pinned checker (parse failure, inequivalence or timeout). Write the list of excluded IDs to a file, record its sha256, and freeze it before the first model answer is scored. The rule depends on the gold answers alone, so it is the same for every method and base.
3. Whole test sets. If more than 10% of a test set's rows are excluded, that test set is not reported as a score. The report lists it as "not scorable with the pinned checker" with the counts. Its remaining rows are not pooled into other sets. Below 10%, report the score on the kept rows and print the number excluded next to it.
4. Training and development rows that are excluded are simply not used. No replacement rows are drawn.
5. Do not write a custom grading rule for any failed row. The point of the pinned checker is that a score here means the same thing as a score on the public board.
6. Once the list is frozen, T2 scoring is released. T1 and T4 continue as they are.

Report in STATE.md: whether the pin moved, the final exclusion counts per split, and which test sets, if any, fall under item 3.

## A19 — amendment 05a2: additions to the variance-components measurement (full factorial for N<=4, a keep-all chain, f_lik on earlier boards; cap 4.5 GPU-h in total) (2026-11-27T01:43:44Z)
Addendum to the variance-components measurement, registered as `amend/AMENDMENT_05a2.md`. Read it before `queue/varcomp.sh` runs.

Summary:

- N <= 4: the board columns are independent Hadamard columns, so the 16 boards are every subset of the posts once.
- One more chain per task with plain I5 writes (every post written) in rounds 1 to R-1, then the same 16-board block.
- f_lik on the board after each earlier round and on its N one-post-changed boards (scoring forwards only).
- Six report items (4a to 4f in the amendment), with the keep-all allocation formula written out there.
- Cap for 05a and 05a2 together: 4.5 GPU-hours. Scheduling as in 05a. The A11 hold stays.

## A20 — Q14: checker timeouts (hold is per cell; the 1% stop applies to cells with at least 200 answers) (2026-11-27T17:34:42Z)
Answer to Q14 (four checker timeouts in 16 answers, Qwen ArXivMath I2 smoke).

1. Scope of a hold. A hold under A16 item 4 covers one cell: base x test set x structure row. You applied it that way and that is correct. The other Qwen ArXivMath rows, the pilot and training proceed.
2. Size condition. The 1% stop was written for full-size cells. Apply it to cells with at least 200 scored answers. In a smaller cell, print the count next to the accuracy and continue. One timeout in 16 answers says nothing about the checker.
3. Scoring is unchanged: a timeout, crash or kill scores that answer as incorrect. Keep the 10 s wall limit and the pinned checker as they are.
4. Release the hold on the Qwen I2 smoke row and keep its recorded result.
5. Save the model answer strings that timed out, with problem id, row and base, under results/runner/t2/checker_timeouts/. In PILOT_REPORT.md add a table of timeouts per problem id across rows. If one problem times out in three or more rows, list it in QUESTIONS.md; do not exclude any problem on your own.

## A21 — Q15: unrun smoke cells (smoke part 2, cap 6 GPU-h, run just in time before first use) (2026-11-27T17:34:42Z)
Answer to Q15 (stage 0 cap reached with 242 unrun smoke cells).

1. What you did stands: the unrun cells are recorded as budget-limited, the stage 0 allowance stays at 10 GPU-h, the independent pilot runs.
2. No base and no training arm enters a pilot or stage 2 run without having passed a smoke cell. For that, "smoke part 2" is registered here, cap 6 GPU-h, reported separately from stage 0. It runs just in time, never ahead of a running pilot job:
   - before the first use of each large base (gemma4_26b, qwen38, gemma4_31b): S-A with E1 and E4 at N=1 and N=8; S-B on 8 problems for I0 and I5 on T1 and on one hard-math set;
   - before the first use of each training arm that has no passing smoke (R1 and R3 timed out; R4, R5, R6 unrun): 16 rollout episodes and two updates on qwen35_9b x T1, with the time limit set to 1.5 times the time implied by the rates you measured in stage 0.
3. Every other unrun cell stays budget-limited and is listed as such in SMOKE_REPORT.md. Cells of OURS stay held (A11).
4. If part 2 would exceed 6 GPU-h, stop and list what is left; do not take time from the stage 1 cap.

## A22 — amendment 06: width measurements (measurement only; decode time against width, success against number of samples) (2026-11-27T17:34:42Z)
Amendment 06 is registered in amend/AMENDMENT_06_width.md (measurement only: decode time against width on GPU, cap 0.5 GPU-h for the two small bases; success against the number of samples from saved answers, CPU only). Read the file and follow it. It changes no registered arm or cap, and OURS stays on hold (A11). DERIVATION_v6.md in the workspace root is background for it; it is not a specification of OURS.

## A23 — amendment 07: OURS v2 is a division-of-labour swarm (plan, parts, check, merge); smoke only, cap 8 GPU-h (2026-11-28T01:01:45Z)
The author has redefined the object: a swarm is different sub-agents handling different parts of one task (plan, parts in parallel, per-part check, merge). The same-prompt blackboard (I5) was my assumption and is no longer the structure of OURS; it stays as a baseline.

Amendment 07 is registered in amend/AMENDMENT_07_ours_v2_smoke.md. Read it and follow it. In short: structure I6; a probe that reads each acceptance question from the attempt's own cached sequence; a rubric head and a product critic fitted from team outcomes only; an exact shared-prefix attention in a PyTorch reference engine with a logit-equality test and a step-time sweep; an offline measurement of the advantage noise; two training updates. Cap 8 GPU-hours, after the pilot row that is running now, never interrupting a running job.

DERIVATION_v7.md in the workspace root is the background (in Chinese). DERIVATION_v5.md and DERIVATION_v6.md describe the same-prompt case and are not the specification of OURS.

The hold of A11 is lifted for this smoke only. Baselines, the pilot, 05a/05a2 and 06 continue as registered.

## A24 — Q16: a row above 1% checker failures is released when the failures concentrate on at most three problems (standing rule) (2026-11-28T01:06:59Z)
Answer to Q16 (8 checker failures in 427 answers in the Qwen ArXivMath I2 cap trial).

1. Scoring does not change: each failure counts as an incorrect answer; the 10 s limit and the pinned checker stay.
2. The 1% stop exists to catch a checker fault. Decide it from where the failures fall. Count the failures of the row per problem id.
   - If at least 75% of the failures of the row come from at most three problem ids, the cause is those problems' answers. Release the hold, keep the row's result, and list those ids with their counts next to the row in PILOT_REPORT.md.
   - Otherwise keep the hold on that row and list the per-problem counts in QUESTIONS.md.
3. This is a standing rule from now on: apply it to any row that passes 1% without asking again. Rows with fewer than 200 answers stay under A20 item 2.
4. Keep saving the answer strings that fail (A20 item 5). Do not exclude a problem on your own; a problem that fails in three or more rows is reported to me as before.

## A25 — amendment 08: task T5 (BrowseComp-Plus), preparation and smoke only; data on disk; plain text never leaves the machine (2026-11-28T01:18:21Z)
A new task, T5 (BrowseComp-Plus), is registered in amend/AMENDMENT_08_T5_browsecomp_plus.md: preparation and smoke only, cap 3 GPU-hours, after cell S2 of amendment 07 has passed on T1 with qwen35_9b. The data is already on disk under data/raw/browsecomp_plus (manifest with SHA-256 next to it); the author approved the download.

Read section 1 of the amendment before touching the data. The queries are published obfuscated and must never appear as plain text outside this machine: de-obfuscated text stays under data/browsecomp_plus/, and anything that leaves the machine (reports, logs, commits, archives) carries ids only.

## A26 — amendment 07a: ten concurrent sub-agents; single-agent rows are references; training cell on every task (2026-11-28T01:21:37Z)
Amendment 07a is registered in amend/AMENDMENT_07a_width10_rl.md and overrides amendments 07 and 08 where they differ. Read it before building I6.

- Width is ten: every part round of I6 runs exactly 10 attempt sequences in one batch, the plan may have up to 10 parts, and spare slots become extra attempts in plan order. The cells n = 1 and n = 2 are replaced by one cell B = 10.
- The single-agent rows are comparison rows only; label them "reference: one agent".
- The two-update training cell runs on T1, T2, T4 and T5, with B = 10.
- Caps: 11 GPU-hours for amendment 07, 4 for amendment 08.

## A27 — amendment 07b: widths 2, 4, 8, 16 (headline 16); width 10 withdrawn (2026-11-28T01:25:16Z)
Amendment 07b is registered in amend/AMENDMENT_07b_widths_2_4_8_16.md and overrides 07, 07a and 08 where they differ.

- Widths are 2, 4, 8 and 16; the width 10 of amendment 07a is withdrawn. The plan may have up to B parts; slots are assigned by the rule of 07a with 10 replaced by B.
- The smoke cells (protocol, two training updates, T5) run at B = 16. On qwen35_9b x T1 the protocol cell also runs at B = 2, 4 and 8 for the width curve.
- Caps unchanged.

## A28 (Q17-Q21, amendment 07c) (2026-11-28T14:45:34Z)
Answers to Q17, Q18, Q19, Q20, Q21, and amendment 07c. The answers are late; the defaults you took in the meantime are accepted.

**Q17.** Keep the hold. The three largest problem counts hold 4 of 8 failures, below the 75% of A24. This is a cap-trial row; do not spend more on it. Report it as held.

**Q18.** Keep the registered scoring rule for `arxivmath_training:2107.01204:570`. List the problem id and the three rows in PILOT_REPORT.md.

**Q19.** Count prefix hits for the plumbing criterion and report the reuse of sampled attempt tokens separately. No minimum share. Keep the M2 outcome as measured: with 528-token cache blocks the probe re-reads most of the attempt, and it cost more seconds per check than the separate judge call on four of six cells.

**Q20.** Do the targeted replay check on the two worst saved contexts of each T1 update, inside the remaining allowance of amendment 07. Forward passes only. Report which of these explains the gap: dtype, the chat template or special tokens at the start of the part, prefix-cache state, a logits processor applied at sampling time. Rerun T1 only if the check finds a correctable mismatch and the allowance fits; otherwise keep the recorded discrepancy as the smoke outcome and say so.

**Q21.** Same allowance: replay the four saved T2 and T4 rollout batches with the corrected handling of the forced closing token and report the mean and maximum log-probability differences after the fix. No rerun of the updates. Keep the rows of the original updates, marked "before the fix"; their adapter evaluations (two updates, 16 items) carry no information either way.

**Amendment 07c** is registered as `amend/AMENDMENT_07c_matched_timing.md`. It adds matched timing (one task at a time for both sides, and engine saturated for both sides) on three cells, and three CPU tables from saved rollouts. Cap 1.5 GPU-hours, after the T5 smoke cells.

Do not rerun the Gemma T2 and T4 cells for the plan format now. The structure will change after this smoke; wait for the next amendment.

## A29 (amendment 09: OURS v3, waves with a board) (2026-11-28T15:03:32Z)
Amendment 09 is registered as `amend/AMENDMENT_09_ours_v3_waves_board.md`; its background is `DERIVATION_v8.md` in the workspace root.

What it asks, in short:

- A new structure of OURS, I7, on T1 only and without training: one reader per evidence share (the number of shares equals the width B), waves of readers that all read a growing board, a machine-run check of each card (verbatim quote from the share, answer inside the quote), an answerer that reads the board and may end the task, at most four waves. No plan call, no probe, no merge call, no redo round.
- Items 51 to 100 of the T1 development list. qwen35_9b at B = 2, 4, 8, 16; gemma4_12b at B = 4 and 16. Timing one task at a time.
- Three one-agent comparison rows on the same items (no thinking, default, long thinking).
- Report `SMOKE_V3_REPORT.md` with the tables of section 4 and the three pass criteria of section 5.
- Cap 3 GPU-hours.

GPU order from now: the replay checks of A28, then amendment 09, then amendment 07c section 1, then pilot part 11. The CPU tables of amendment 07c section 2 can be done at any time.

T5: do not start further T5 cells. Report what the Qwen cell reached before its time limit, ids and counts only (amendment 09 section 6).

If `policy_evidence(B)` does not give B shares for B other than 4, or gives empty shares on many tasks, put the counts in QUESTIONS.md before running the cells.

## A30 (accuracy target is 1.5 times or more) (2026-11-28T15:14:19Z)
Correction to the orientation line in amendment 09 section 0 and to DERIVATION_v8.md section 0: the author's accuracy target is 1.5 times one agent or more, not necessarily twice. The speed target (five times) is unchanged. No specification, cell, cap or pass criterion changes.

In SMOKE_V3_REPORT.md, next to the equal-time reading of section 4 item 7, also print the EM that 1.5 times reference (b) would be on the same items.

`DERIVATION_v8.md` in the workspace root has been replaced with the corrected text.

## A31 (amendment 09a: combinations of methods on T1) (2026-11-28T15:15:25Z)
Amendment 09a is registered as `amend/AMENDMENT_09a_combination_grid_T1.md`. The author asks to try many combinations of methods.

In short: on T1 at B = 16, both bases, eight switches around the structure of amendment 09 (board, check, reader reasoning, answerer mode, attempts per share, plan of sub-questions, probe, vote). A full factorial over the first four (16 cells), five one-switch cells, two fixed combinations and one best-of-each cell on items 51 to 100; then a confirmation of the base cell, the selected cell and the highest-EM cell on items 101 to 200 with the three one-agent rows. Cap 4 GPU-hours.

Build the amendment 09 runner with these switches from the start if that is cheaper than adding them later; the cells of amendment 09 keep their specification. GPU order: the replay checks of A28, amendment 09, amendment 09a, amendment 07c section 1, pilot part 11.

## A32 (amendment 09a on hold) (2026-11-28T15:58:45Z)
Hold amendment 09a. Do not run any of its cells. The author's ruling: its switches are pipeline and prompt settings with no basis in the mathematics or in reinforcement learning methods, and the grid has no training. It will be replaced by an amendment whose arms are credit-assignment and update rules.

If a 09a cell is running when you read this, let it finish, save it, and start no other. Amendment 09 (the six base cells on T1 and its report) continues unchanged. If you built the runner with the switches of 09a, keep the code; only the cells are on hold.

GPU order: the replay checks of A28, amendment 09, amendment 07c section 1, pilot part 11.

## A33 (amendment 10: credit rules for the reader policy on T1; replaces 09a) (2026-11-28T17:48:04Z)
Amendment 10 is registered as `amend/AMENDMENT_10_credit_rules_T1.md`. It replaces 09a, which stays on hold.

In short: stage A is CPU only. On the saved amendment 09 rollouts, measure how well each credit rule agrees with the credit an oracle would give, the oracle being the hop annotation; no credit rule may read that annotation. Stage B trains the shared reader adapter in structure I7 at B = 16 under four credit rules (outcome only with a group baseline, machine check only, their fixed sum, and the v8 success credit with the machine check and chain use as local score), two weighted-imitation cells, and a one-agent cell, on Qwen3.5-9B and then Gemma-4-12B. Section 5 holds four predictions written before the runs. Section 6 is one untrained diagnostic cell on Qwen3.8-27B with the weights already on the server. Caps: 8 GPU-hours for stage B, 0.75 for section 6. Report `CREDIT_REPORT.md`.

My measurement script is next to the amendment as `amend/AMENDMENT_10_credit_signals_v3.py`. Reuse it or rewrite it; if your numbers differ from the table in section 1, report both and the reason.

GPU order: what is running now and the 07c recovery first, then amendment 10 stage B, then section 6, then the rest of pilot part 11 if it is still pending. Stage A can start now on CPU.

## A34 (amendment 10a: difference credit, arm C4; base list unchanged) (2026-11-28T19:49:09Z)
Amendment 10a is registered as `amend/AMENDMENT_10a_difference_credit.md`. Amendment 10 is unchanged.

In short: stage A showed that the credit of arm C3 has almost no correlation with the oracle (0.013 and 0.001), while the machine check alone has 0.490 and 0.607. Amendment 10a adds arm C4: the difference `D_i = l(B) - l(B without i)` of the frozen answerer's log-likelihood of the gold final answer, propagated backwards over waves by the probability that a later card would not have been written without the earlier one. Stage A2 measures this credit on the saved amendment 09 rollouts at B = 16 (GPU scoring only, cap 0.5 GPU-hours). The C4 training cell of a base runs only if its stage A2 correlation with the oracle is above that of C1. Three predictions are in section 4. The exact check behind section 1 is `amend/AMENDMENT_10a_check_v10.py` (CPU, no model).

GPU order after what is running now and the 07c recovery: stage A2, then on each base C1, C0, C4 (if its gate passes), C2, C3, the two weighted-imitation cells, the one-agent cell; then section 6 of amendment 10; then the rest of pilot part 11.

Base models: the author keeps the earlier list (Qwen3.5-9B, Gemma-4-12B, Gemma-4-26B-A4B, Qwen3.8-27B, Gemma-4-31B). No Qwen4 row. No downloads follow from this.

## A35 (hold the rest of amendment 10 stage B; I7 is not a relay as run) (2026-11-28T21:12:37Z)
Hold the rest of amendment 10 stage B. Amendment 10 and 10a are not edited.

Stage A2 failed its gate on both bases, so arm C4 does not run, as registered. Hold the other remaining stage B cells on both bases as well. Under the 30 GPU-minute rule each arm gets one update, and one update cannot test Q1 or Q3: the C1 cell moved EM by 0.000 and the posted share by -0.002. Let the cell that holds the GPU now finish and report it. Start no further stage B cell. In `CREDIT_REPORT.md` keep Q2, R1 and R2 as reported, and mark the predictions whose cells did not run as "not tested, held by the author after stage A2". Delete nothing. The implementation stays.

Reason, from two read-only CPU checks on the saved B = 16 rollouts and stage A2 scores (`amend/A35_a2_diagnosis.py`, `amend/A35_a2_chain_check.py`):

- EM is decided by one card. With the last-hop fact on the board EM is 11/18 (Qwen) and 12/20 (Gemma), and it does not depend on the earlier hops (all hops on board 4/7 and 3/5, an earlier hop missing 7/11 and 9/15). Without the last-hop fact EM is 0/32 and 0/30.
- The last-hop fact was first posted in wave 1, before any board was visible, in 15/18 (Qwen) and 20/20 (Gemma) tasks. Its owner wrote with the previous hop's fact visible in 14 outputs (Qwen) and 0 outputs (Gemma).
- D is +10.4 (Qwen) and +14.8 (Gemma) nats on average for last-hop cards, -0.5 and -0.9 for earlier-hop cards, -0.2 and +0.2 for the other posted cards.

As run, I7 is not a relay, and the credit rules of amendments 10 and 10a assume one. If your numbers for these three points differ, report both.

GPU order now: section 6 of amendment 10 (the Qwen3.8-27B diagnostic), then pilot part 12. A new amendment on the structure will follow; until it is registered, start nothing else for T1.

## A36 (amendment 11: structure I8, keyed relay with short cards; stages A, B, C) (2026-11-29T12:13:08Z)
Amendment 11 is registered as `amend/AMENDMENT_11_relay_I8.md`. The derivation behind it is `DERIVATION_v12.pdf` in the workspace root. Amendments 10 and 10a are not edited; their held cells stay held.

In short: structure I8 replaces the quoted card of I7 with a one-line keyed card `KEY | VALUE | S: <sentence number>`, checked by the machine, and the board shows only checked fields plus the verbatim sentence. A run also stops after a wave that posts nothing new. Stage A measures I8 without training (both bases, K = 16 and 4, a slot split, an injection probe that uses the hop annotation for measurement only, the cost of one wrong card to the answerer, 128 training-pool rollouts). Stage B is replay only: prefix-tree replay with a gradient check, V/A, and whether vLLM can sample from an adapter active on output tokens only. Stage C trains the derived update (arm O) against five comparison arms on Qwen3.5-9B and four on Gemma-4-12B, 16 updates of 64 rollouts each. Predictions S1–S5 and C1–C4 are written in the amendment before any run.

GPU order: pilot part 19 finishes; then A1, A4, A3, A2, A5, B1–B3, stage C on Qwen3.5-9B, the remaining pilot parts, A6, stage C on Gemma-4-12B. Caps are in section 0. Stage A can be implemented now; CPU tests first.

## A37 (amendment 11a: I8 interface fix as I8-prime; stage A-prime, then B, then C; Q22-Q24) (2026-11-29T14:42:14Z)
Amendment 11a is registered: `amend/AMENDMENT_11a_I8prime_interface_fix.md` (read it in full; it is the protocol). Short form:

- **Q22.** Keep the A3 key fallback exactly as run (annotated subject, else the answer of the referenced numbered hop, else the supporting paragraph title; two items skipped). A3′ uses the same rule.
- **Q23.** Qwen stage C is not skipped and the 90% gate is not changed. The A1 readout found two interface errors in I8 (board bracket numbers collide with sentence numbers: 280 of 296 Qwen `sentence_missing` cards cite a board number; the check accepts VALUE = KEY: 70 of 147 posted cards). Amendment 11a fixes both as I8′ (no S field, the machine locates the sentence, VALUE must differ from KEY, board lines without reader numbers, shares without sentence numbers). Run stage A′ (A1′, A3′, A2′, A5′, A4′, cap 1.5 GPU-h), report `SMOKE_V4P_REPORT.md`, then evaluate the same 90% gate on A1′ K = 16. If it passes, stage C Qwen runs on I8′ after stage B; if it fails, write a question and do not train that base.
- **Q24.** A4 is replaced by A4′: construction card of the last hop (measurement only), final answerer on empty, right-only and right-plus-one-wrong boards, both bases. It gives Δ⁺, Δ⁻ and c* for both bases, so Gemma's gated evaluation is available. Keep the A4 records as they are; do not score the two A2-donor pairs.
- **Order.** Let the running A5 finish (its records are kept but not used). Then A1′, A3′, A2′, A5′, A4′; then B1–B3 on the A5′ rollouts; then stage C Qwen if its gate passes; then the remaining pilot parts; then A6 on I8′; then stage C Gemma if its gate passes. The pilot keeps waiting until stage C Qwen is done or skipped by its gate.
- Add CPU unit tests for the I8′ check (VALUE = KEY rejected; first located sentence chosen in share order; KEY in title counts; board text has no bracket numbers) before the first I8′ GPU job.

## A38 (amendment 11b: I8-double-prime, value-only cards; stage A-double-prime, B with replicated rollouts, then C; Q25) (2026-11-29T14:56:14Z)
Amendment 11b is registered: `amend/AMENDMENT_11b_I8pp_value_only.md` (read it in full; it is the protocol from now on).

- **Why.** In I8′ the reader's KEY is often a relation word or a piece of the question, not an entity of its share (540 of 1,280 Qwen A1′ K = 16 outputs `sentence_not_located`; wave-1 first-hop gold posts fell from 22 to 7). I8″: the reader writes only `VALUE: <span>` or NONE; the machine locates the first sentence of the share holding the value and sets KEY to that paragraph's title. Board format as in I8′. This is the last interface change before stage C.
- **What runs.** Let the I8′ job holding the GPU finish its allocation and report what finished; start no other I8′ cell except A4′ (its boards are the same under I8″). Then A1″ (both bases, K = 16 and 4), A3″ (injected card = construction card of the hop before the last), A5″ (128 training-pool rollouts, both bases), A4′ if not yet run. Report `SMOKE_V4PP_REPORT.md`, including the A1/A1′/A1″ comparison and the 90% gate on A1″ K = 16. Cap 1 GPU-hour.
- **Q25.** B2 is not left undefined: run 4 rollouts with distinct seeds on each of the first 32 A5″ tasks (Qwen, I8″, K = 16) inside the stage B cap, and estimate A, V and G* from them. B1 on the A5″ rollouts (REPLAY_REPORT.md currently has an empty B1 table; say why in the next report). B3 is recorded as answered: installed vLLM applies LoRA to the whole request.
- **Stage C** runs on I8″ for each base that passes the gate on A1″, with the construction card and chain verification of 11b section 2 and c* from A4′; everything else of amendment 11 sections 4–6 is unchanged.
- **Order:** A1″, A3″, A5″, A4′; B1, B2, B3; stage C Qwen; remaining pilot parts; A6 on I8″; stage C Gemma.
- Before the first I8″ GPU job, add CPU tests: `VALUE:` parse; first located sentence in share order; KEY = title; VALUE = title rejected; chain verification through the paragraph of the located sentence.

## A39 (Q26: chain-verification precedence stands; report label precision against gold, measurement only) (2026-11-29T15:07:39Z)
- **Q26.** Your precedence stands. A card located in a paragraph that contains the VALUE of a verified card of another reader is verified right, whatever its own VALUE; an eligible reader (its share holds that verified VALUE) whose posted card is located outside every paragraph containing its verified anchors is verified wrong; roles stay evidence-based as in amendment 11. Write this reading once in the stage C code comments and in TRAIN_V4PP_REPORT.md.
- Because a paragraph can hold several entities, report at update 0 and at each evaluation the precision of these labels against the gold hop annotation, by hop position (measurement only; nothing in the credit or the targets reads the annotation): verified-right cards that hold the gold fact of their hop, and verified-wrong outputs that do not.
- Keep the order you staged: rest of A″ and A4′, B1, B2 (32×4), then Qwen stage C, then the pilot, A6, Gemma stage C.

## A40 (Q27: cross-base wrong-card donor for Gemma A4-prime; A3-double-prime probe at each stage C evaluation) (2026-11-29T15:39:44Z)
- **Q27.** Register this donor rule for Gemma A4′ only (measurement only, answerer only): the wrong card is the first posted card of the same item's **Qwen3.5-9B A1″ K = 16** rollout whose VALUE holds no gold alias of any hop. A checked card is `title → value: "sentence"` from the evidence, so where it came from does not matter to the answerer; what A4′ measures is how Gemma's answerer reacts to it. Items without such a Qwen donor are skipped and counted. Report Gemma Δ⁺, Δ⁻ and c* under this rule, labelled as the cross-base donor rule, next to the Qwen row. Run it whenever the queue reaches it; it must not delay B1, B2 or Qwen stage C.
- Qwen A4′ (Δ⁺ = +0.625, Δ⁻ = 0.000, c* = 0.000) stands as reported: at c* = 0 the gated evaluation posts every card that passes the check, so for Qwen the gated and ungated O readouts coincide unless the critic outputs exactly 0. Report both as registered.
- A3″ (injected earlier-hop card changes wave-1 last-hop posting by −5.6 points, 95% CI −17.1 to +5.4) stands as reported. At each stage C evaluation (updates 0, 8, 16) also report the A3″ injection probe for arm O, so that the change of this quantity with training is measured on the same 36 items.

## A41 — Amendment 12: optimizer steps and one estimator (2026-11-29T23:32:52Z)
- **Amendment 12** (`amend/AMENDMENT_12_training_steps.md`, registered 2026-11-29T23:32:37Z, sha256 5ff9ff15adc5857c610b9f8f0a4c63fc7a90ad462c4f88c482a279659869c912) replaces the stage C training procedure for both bases. The 4-update run stays reported as is.
- The old-procedure 1A job may finish, or you may stop it at a safe point (your own job, numeric PID only). Either way the next GPU work of arr_swarm is qwen35_9b under amendment 12, ahead of pilot part 20, A6 and gemma4_12b. Gemma stage C must not start under the old procedure.
- Run the padding check of section 2.1 first and report it in STATE before the first update.

## A42 — stop the line: is the adapter applied in vLLM? (2026-11-30T02:56:50Z)
- **Stop the line: check that vLLM applies the trained adapter.** Evidence: (i) O at update 2 under amendment 12 (16 optimizer steps) reproduces the old 4-step O row exactly (EM 0.200, F1 0.288, hop facts 41/255, 2.300 waves), and the old O, GT, MX and MC rows were nearly identical to each other despite very different losses; (ii) the training model measures a policy change of 0.223 nats per token on the update-0 outputs, while the vLLM-versus-replay difference grew from 0.0126 at update 1 (adapter zero) to 0.094 at update 2 — about the size of the policy change itself.
- **Hypothesis.** The saved adapter keys are `base_model.model.model.layers.N.…` (text-only naming). vLLM serves `Qwen3_5ForConditionalGeneration`, whose language-model modules are `language_model.model.layers.N.…`; the Qwen3-VL weights mapper only rewrites the `model.language_model.` prefix. The adapter would then pass the module-suffix check and match no module, i.e. load silently as a no-op.
- **Check, before any further update.** Stop the running qwen35_9b amendment-12 chain at the next safe point (your own jobs, numeric PIDs only). On 64 saved reader requests, score the saved completions with (a) vLLM without adapter, (b) vLLM with the latest O adapter as currently passed, (c) the training model with that adapter. Report mean, p99 and maximum |Δ| for a–b, b–c and a–c, and the number of vLLM modules that hold a LoRA slot with nonzero weights.
- **If the adapter is a no-op in vLLM:** write the adapter for vLLM under the names it expects (for example `base_model.model.model.language_model.layers.N.…`, which the mapper turns into `language_model.model.layers.N.…`), and require b–c mean |Δ| ≤ 0.02 nats per token, the padding gate, before training resumes. Run the same check for gemma4_12b before its stage C.
- Then restart qwen35_9b under amendment 12 from update 0 with the fixed loading. This is a bug fix under the registered procedure; the 12 GPU-hour cap counts from the restart. The links run so far stay in the report, labelled as sampled and evaluated without the adapter. List every earlier run that sampled or evaluated a trained adapter through vLLM (old stage C, amendment 10 stage B, the S5 pilot) and say whether the same loading path was used.
- If the adapter is applied correctly, report the numbers and continue the chain as it was.

## A43 — Amendment 13: stage D, relay credit walked back from the answer, frontier readers (2026-11-30T14:04:09Z)
- **Amendment 13** (`amend/AMENDMENT_13_relay_direction.md`, registered 2026-11-30T14:03:56Z, sha256 c46c933d74ea24f88228d230be0b324e120a84e8cf8aa54631167485ff2a01b3) adds stage D: runtime I8‴ (frontier readers after wave 1, one relay wave before the first answer, answerer alone, board before own evidence) and arm O's credit with the chain walked back from the alias cards (title links credit, text links bound the none role), targets at every wave, and c = 0 for later-wave values not found in the reader's share. Amendment-11b and 12 results stay as reported.
- Do not stop pilot part 20 or A6. Stage D enters the queue after them, as section 4 orders; gemma4_12b stage C under amendment 12 does not run.
- Add I8‴ and the section-3 credit as new code paths; keep I8″ intact (D0 (c) runs on it). CPU tests before D0: both backward sets on a hand-made board (title link versus text link), the frontier rule, the answerer schedule, and a check that the I8″ `verified_chain` is empty on 50/50 O update-4 development rollouts (the measurement behind section 1.2).
- Report D0 in STATE before D1 starts. If a rule in section 3 is ambiguous in code, write a question; do not choose silently.

## A44 (Q28-Q30: keep O injections with the title-linked predecessor; critic uses all fixed labels; Gemma D0 (a) only; text means the whole paragraph) (2026-11-30T14:22:48Z)
- **Q28 (a) injections.** Keep the amendment-11 §5.1 training injection for arm O in stage D: the same seeded quarter of training tasks, empty wave-1 board for every unassisted rollout. Predecessor rule as you propose: the first card, in posting order, that is directly title-linked to a final-answer alias card (its VALUE is contained in the title of the alias card's paragraph, other reader). The injected card is not posted at wave 1 by any reader, so it does not enter the wave-2 frontier by itself; it only sits on the wave-1 board. Evaluations stay unassisted (the A3″ probe is separate, as before).
- **Q28 (b) critic labels.** Use all labels that amendment 13 §3 fixes, including bridge credit supported by a later card and the new none and unlocated-value labels. Bridge credit is the relay contribution itself, so the earlier independence restriction would remove exactly the labels stage D needs. Report how many labels the old restriction would have excluded at each refit, and the held-out Brier score as before.
- **Q29.** Yes. Gemma D0 runs (a) only; (b) and (c) are marked unavailable for the reason you give. Keep the A42 check before Gemma D0, and Gemma D1 with arms O, GT, SF.
- **Q30.** "Text" in §3 means the whole paragraph as stored in the evidence, title line included, the same string `contains` reads in the runtime frontier rule. Then the credited chain is a subset of the reach set, and a reader whose card is credited has that VALUE in its own share, so it is never in the none role; bridge and none cannot meet in one reader. Roles are assigned per output in the listed order (last, bridge, none, undetermined), with none a property of the reader's share. Add a CPU test that asserts no reader is both bridge and none; if the code ever finds one, write it as a question.
- D0 proceeds as you staged it.

## A45 (queue: Qwen stage D before A6; A6 on I8-triple-prime) (2026-11-30T14:29:51Z)
- **GPU order, replacing amendment 13 section 4 "Pilot part 20 and A6 as staged, then qwen35_9b D0 and D1":** pilot part 20 finishes as it runs now; then qwen35_9b D0, then qwen35_9b D1; then A6; then the A4′ cross-base follow-up; then gemma4_12b (A42 check, padding, D0, D1). Do not stop pilot part 20.
- **A6 runs on I8‴** (the D0 (a) runtime: frontier readers, one relay wave before the first answer, answerer alone, board before own evidence), not on I8″, with its cap of 1.5 GPU-hours, items 51 to 100, and the one-agent rows where not yet saved. The stage D design is the one the remaining bases will be trained and reported on, so their untrained rows should use it. Label the rows as I8‴.
- Caps and everything else in amendment 13 are unchanged.

## A46 — Amendment 14 registered: arm OA (the answerer learns), order and cap (2026-11-30T15:58:04Z)
Amendment 14 (`amend/AMENDMENT_14_train_the_answerer.md`) is registered. It adds arm OA to qwen35_9b stage D: arm O of amendment 13 with the answerer served by the same LoRA adapter as the readers and trained on G = 4 samples per answerer call (section 2 gives the reward and the group baseline).

1. Order: D1 arm O, then OA, then GT, MC, MX, SF. If the D1 dispatcher is already running when you read this, let arm O finish and insert OA before GT; do not stop a running job.
2. The qwen35_9b stage-D cap is 12 GPU-hours counted from D0.
3. Implement OA on CPU first. Tests: the executed answerer sample is sample 0 with the seed the D1 runtime would use; MORE samples are dropped from the group when sample 0 answered; at the final call a non-ANSWER output gets R = 0; answerer tokens enter the replay and the vLLM-versus-replay check; evaluation draws one answerer sample.
4. Report OA in `TRAIN_A13_REPORT.md` as section 5 of the amendment says, and record "Amendment 14 qwen35_9b OA update 4 recorded" in STATE when it finishes.
5. Gemma stage D is unchanged (no OA arm).

If anything in the amendment is ambiguous, write a question and continue with the other arms.

## A47 (Q31): OA answerer coefficient and malformed outputs (2026-11-30T16:13:59Z)
- **Coefficient.** Use your reading: `(R − mean of the kept rewards at this call) / (sum of kept rewards of the answerer role across the update)`, the role skipped at zero positive mass. Do not reweight the answerer coefficient by measured gradient norms; the whole-step clipping registered for every arm applies to the answerer tokens as it does to the readers' tokens.
- **Malformed outputs.** Keep a malformed sample in its group with R = 0. When sample 0 is malformed at a non-final call, the runtime ends the episode without an answer, so 0 is its true return. Same-call MORE samples are dropped when sample 0 did not continue, as section 2 says.
- Report, per update, the answerer's kept samples, its positive mass and the malformed count.

## A48 (Q32): disk floor restored (2026-11-30T19:30:22Z)
- Done at 19:30Z: deleted the gpt-oss-20b cache (39 GiB; last read 2026-11-23, referenced by no current queue), logged in `/workspace/arr_shared/MODEL_DELETIONS.md`. The filesystem has 78 GiB free. Qwen3.5-9B, gemma-4-12B-it and the A6 bases are untouched.
- Continue the chain as staged. If a later fetch hits the floor again, write a question; do not delete other entries yourself.

## A49 (Q33): close the pilot at the current cap (2026-12-01T03:11:22Z)
- **Close the pilot at the current cap.** Do not register more pilot time. Report P-1 (other bases), the remaining P-2 cells, P-4 and P-5 as not measured, with the reason (cap reached). Hold Stage 2B; it does not run without its registered inputs.
- Let the separately capped Amendment 05a/05a2 chain finish the hold it is in. Do not stop a running job. After that hold, the next GPU hold goes to Amendment 15 (see A50); the varcomp chain continues after Amendment 15's holds.

## A50 — Amendment 15 registered: no critic fill for undetermined outputs, triggered readers told their trigger; D0-prime and D2 arm P (2026-12-01T03:11:22Z)
Amendment 15 (`amend/AMENDMENT_15_drop_critic_fill_triggered_relay.md`) is registered for qwen35_9b stage D.

1. **C1.** Undetermined outputs carry no credit; the critic no longer fills them and is used only for the gated evaluation.
2. **R1/C2.** A value already on the board before the wave is not posted again (`duplicate_value`, c = 0).
3. **R2.** A reader woken by a value posted at the previous wave (or by an injected card at wave 1) is told that value in its instruction (exact text in section 2). Untriggered prompts are unchanged.
4. **Runs.** D0′ (base and the D1 OA update-4 adapter under I8⁗, inference only), then D2 arm P (C1 + C2 + OA answerer training, from update 0, U = 8, evaluations at 4 and 8). Cap 4 GPU-hours.
5. **Order.** The next GPU hold after the current one ends. Do not stop a running job.
6. Implement and run the CPU tests in section 3 first, including the counts on the saved D1 OA update-4 rollouts.
7. Report as section 5 says. If anything is ambiguous, write a question and continue with what is clear.

## A51 (Q34): Gemma variance cells stay unmeasured (2026-12-01T04:49:54Z)
The Gemma variance cells stay unmeasured. Do not run them with provisional caps.

- List them as unmeasured in VARCOMP_REPORT.md, with the reason: A49 closed the pilot before Gemma P-1.
- Qwen T2 may finish its current GPU hold. After that hold ends, Amendment 16 (A52) takes the GPU. The variance chain resumes after arm B.

## A52: Amendment 16, reader credit by branch replay (2026-12-01T04:49:54Z)
Amendment 16 (`amend/AMENDMENT_16_branch_replay_reader_credit.md`) is registered for qwen35_9b stage D.

1. **Reader credit.** Each reader output is scored against its opposite branch.
   - A posted card is compared with the same rollout without it.
   - An output that posts no card is compared with a forced `VALUE` sample.
   - The rest of the episode is replayed on the engine with the factual seeds.
   - The per-token advantages are in §1. They replace the reader roles, the constructed targets, the critic fill and the role baselines.
   - The answerer is trained as in P (A47).
2. **Run.** Arm B, from update 0, U = 8, under I8⁗. Ungated evaluations and the injection probe at updates 4 and 8. No critic and no gated evaluation. Cap: 4 GPU-hours, replays included.
3. **Order.** Arm B takes the next GPU hold after the current one ends. Do not stop a running job. No further variance link starts before arm B.
4. **Before the GPU.** Run the CPU tests in §3. The first GPU step is the factual-replay check on 8 saved P update-8 rollouts. It is reported only and gates nothing.
5. **Report.** As §5 says. If anything is ambiguous, write a question and continue with what is clear.

## A53 (Q35): rejected VALUE starts, replay prefix, injections (2026-12-01T05:05:35Z)
1. **Rejected VALUE starts.** An output whose first token is the `VALUE` start token (23087) belongs to the VALUE branch whether or not it is posted.
   - A rejected output of this kind gets advantage 0 on all its tokens, because R(o) = R(empty).
   - Do not draw a forced alternative for it.
   - Forced alternatives are only for outputs whose first token is not 23087. In B1, "any rejected check" means rejected outputs of that kind.
2. **Prefix.** Everything before the edited wave is the recorded factual trajectory: boards, reader outputs and answerer decisions. Do not re-run it.
   - The replay starts at wave w. The other wave-w outputs are re-checked against the edited board, then later waves and answerer calls re-run with the factual seeds where the request exists in both branches.
   - Log the differences you see after the edit as part of the replay statistics.
3. **Injections.** Reuse the recorded P injection cards. Confirm in a CPU test that they equal what the A44 rule produces for those tasks.
4. **Factual replay check.** Your reading is fine: eight ungated P update-8 development rollouts with the saved update-8 adapter. It is reported only.

## A54: Amendment 17, deterministic branch evaluator (2026-12-01T07:54:46Z)
Amendment 17 (`amend/AMENDMENT_17_deterministic_branch_evaluator.md`) is registered for qwen35_9b stage D.

1. **Return.** The branch return is now Eval(board at the edited wave). Eval continues the episode at temperature 0, for the readers and the answerer decision. It then scores the teacher-forced probability of `ANSWER: <alias>`, maximum over gold aliases, at the final answerer prompt. The factual Eval is shared within a wave.
2. **Unchanged from arm B.** Everything else: estimator, forced samples, A53 prefix rule, reader loss, A47 answerer, tasks, seeds, injections.
3. **Gate.** Before training, re-evaluate the unchanged factual boards of the 8 P update-8 development rollouts twice. If more than 5% of pairs differ by more than 0.01, stop and report.
4. **Run.** Arm E from update 0, U = 8, ungated evaluations and the injection probe at 4 and 8, cap 4 GPU-hours.
5. **Order.** Arm E takes the next GPU hold after the current one ends. Do not stop a running job. No further variance link starts before arm E.
6. **Report.** As §5 says. If anything is ambiguous, write a question and continue with what is clear.

## A55: Amendment 18, one update rule without a hand-set gate (2026-12-01T11:01:45Z)
Amendment 18 (`amend/AMENDMENT_18_one_update_rule.md`) is registered for qwen35_9b stage D. It replaces the A17 gate and the per-role normalization; arm E is closed as it stands.

1. **Arm F.** Same credit as arm E (A16 estimator, A17 evaluator, A53 rules). All reader and answerer terms are summed and divided by the number of rollouts in the update; no positive-mass division anywhere.
2. **No repeatability gate.** Report the SD of repeated factual evaluations against the SD of the advantages; do not stop on it.
3. **Time.** λ = 0 while the mean training-rollout time per task is at most 1.64 s. Log it every update; stop and report if it exceeds 1.64 s.
4. **F5 diagnostic.** Score B update-8 final boards at the final answerer prompt with the base model and with the B update-8 adapter.
5. **Run.** From update 0, U = 8, evaluations at 4 and 8, cap 4 GPU-hours, next GPU hold. Alias scoring uses the bounded, synchronous scheduling of E link 4.
6. **Report.** As §5 says. If anything is ambiguous, write a question and continue with what is clear.

## A56 (Q36): F4 timing unit; link 1 import failure (2026-12-01T11:17:43Z)
1. **F4 uses the evaluation measure, not training collection.** The 1.64 s target is defined on the ungated evaluation readouts: the "Mean task s" column of the D tables. Training collection overlaps four tasks, so its per-task latency is not the same quantity. Apply F4 to the mean task seconds of the ungated evaluation at update 4, and again at update 8. λ stays 0 unless that value exceeds 1.64 s. In that case, stop after the update-4 evaluation and report. Log both training measures per update (mean task latency and amortized collection seconds) for information only.
2. **Link 1 failed on a missing import** (`rmtree` in `ours_a18.diagnostics`). Fix it and relaunch from update 0. The repeated factual evaluation SD of 0.0109 is a report item under F3 and does not stop training. Report it next to the advantage SD.

## A57: Amendment 19, published training methods as baselines (2026-12-01T11:25:18Z)
Amendment 19 (`amend/AMENDMENT_19_paper_baselines.md`) is registered for qwen35_9b stage D. It reproduces eleven published training methods as baselines on the stage-D swarm, under the protocol of its §4.

1. **Cards and CPU tests first.** For each arm, write `baselines/CARD_<arm>.md` from the paper and the official code, and pass its toy-batch test before any GPU work. Network access for reading papers and code is fine. Do not download model weights.
2. **GPU order.** Arm F first, then the baseline arms in the §5 priority order. Do not stop a running job.
3. **Gaps.** If a paper leaves a detail open, take the official code's choice and record it in the card. If neither settles it, choose the option closest to the paper's text, record it as a deviation, and continue. Write a question only if the choice changes what the method is.

## A58 (Q37): AT-GRPO mapping in the stage-D tree (2026-12-01T11:48:31Z)
Use your mapping, with one specification of the reader local reward.

1. **Reader local reward.**
   - Keep the paper's format term: 0.20 when the output parses as a well-formed reader output (`VALUE: <span>` or `NONE`), else 0.
   - Mask the 0.80 correctness term. No reader target is verifiable without gold hops, and gold hops never enter training.
   - The location check of the card validator is not part of format. Leave it out.
2. **Answerer.** Its local correctness is scored against the task answer, which is verifiable. Score its alternatives directly.
3. **Tree.**
   - Advance the alternative with the highest available reward. Break ties by sample index.
   - Broadcast the selected path's terminal team reward to the selected actions after the episode, as in Appendix B.1.
   - Non-selected alternatives keep only their local reward, as in the paper.
4. **Card.** Note that in this setting the readers' signal comes only from the format term and the broadcast terminal reward. This is how the method behaves without verifiable intermediate targets, not a deviation.

## A59: Amendment 20, the board as a latent variable (2026-12-01T11:57:51Z)
Amendment 20 (`amend/AMENDMENT_20_board_as_latent_likelihood.md`) is registered for qwen35_9b stage D.

1. **Arm L.** The board is a latent variable. Each task gets G = 4 boards. Each final board is scored by the teacher-forced probability of the gold answer: the sum over aliases, at the final answerer prompt, with the rollout adapter and no gradient. Weights are self-normalized within the task. Every message on a board gets coefficient w_g − 1/G. The answerer gets w_g · log P(y* | B_g). One normalizer for all roles.
2. **No branches.** No forced samples, no continuation evaluator and no role labels in arm L.
3. **Order.** After arm F, before the Amendment 19 baselines. Cap 4 GPU-hours.
4. **Report.** As §5 says. If anything is ambiguous, write a question and continue with what is clear.

## A60: arm F closed; alias-scoring path for arm L; L reported as a baseline variant (2026-12-01T12:19:20Z)
1. **Arm F stays closed**, as A18 specifies. No rerun.
2. **Alias scoring for arm L and every later arm that needs it.** Both F crashes happened in prompt-logprob scoring with the adapter loaded. Run alias scoring in its own fresh engine process:
   - `enforce_eager=True`;
   - prefix caching off;
   - bounded batches as in E link 4.
   If that process still raises the illegal memory access, compute the same teacher-forced log-probabilities with the training-side model forward (same adapter, no gradient) and record which path produced each score. Check that the two paths agree on 20 boards within 1e-3 in log-probability before using the fallback.
3. **Arm L is a baseline variant.** It is MaxRL with the exact final-step expectation. Report it next to BL-MaxRL in `BASELINES_REPORT.md` as well as in the Amendment 20 section. Order and cap are unchanged.

## A61: Dr. MAS invalid actions are format failures only; rerun as BL-DrMAS-r2 (2026-12-01T18:08:12Z)
1. **Mapping error.** In the Dr. MAS search setting, an invalid action is an output the environment cannot parse. In `drmas_actions`, every reader check other than `posted` and `none` counts as invalid. That includes the validator's content checks: `sentence_not_located`, `duplicate_value`, `value_equals_key` and `duplicate_pair`. In update 1 those checks made up 536 of the 546 invalid reader outputs; `format` made up 10. A58 already ruled that the location check is not part of format. The same holds here.
2. **Effect.** Most task groups have a constant EM. In those groups the reward differs only by the 0.01 penalties. Per-agent SD normalization (epsilon 1e-6) then scales the penalties to unit size: 454 of 1,270 update-1 advantages had magnitude above 1. NONE is never invalid, so the readers went silent. Posted cards fell from 323 to 0 by update 8, and training EM fell from 26/64 to 0/64.
3. **Rerun as BL-DrMAS-r2.**
   - An invalid reader action is `check == "format"` only.
   - The answerer rule is unchanged (illegal MORE or an unparsable answer).
   - Everything else is as in the card: protocol, schedule, U = 8, cap 4 GPU-hours.
   - Queue it after the remaining A19 arms. Do not stop a running job.
4. **Report.** Keep the first run in `BASELINES_REPORT.md`, labelled as the mapping that counted content rejections as invalid. Add the r2 rows. Update the card's deviations entry. Add a CPU test where a `sentence_not_located` reader carries no penalty.

## A62: Amendment 21 (tests of the swarm-RL laws); remaining Amendment 19 arms held (2026-12-02T00:32:38Z)

1. **Pause.** On 2026-12-01 at 21:25Z the user paused the stage-D queue. The pause stopped BL-SHARP about 20 minutes into its first link. It also stopped the six staged dispatchers: BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2. Their partial outputs are not used.
2. **Amendment 21.** It is registered as `amend/AMENDMENT_21_tests_of_swarm_rl_laws.md` (sha256 3ee2904ee2c746f1e8b78a3545472707e3a04840fdf56ed03c4e98c232377572). It holds BL-SHARP, BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2. Do not relaunch them.
   - **Reason for the hold.** Optimizer steps per update were 1 for the Amendment 19 arms and arm L, and 8 for arms O–F.
   - **Later reruns.** A later amendment will rerun the baselines at 8 steps per update, after their predicted results are written.
3. **Run order.** Run Amendment 21 in the order A → B → C after its CPU tests.
   - Follow the sealing order in §4.7: fit cells first, then write and hash `results/a21/PREDICTIONS_A21B.json`, then the test cells.
   - The derivation is `DERIVATION_v17.md`, with `DERIVATION_v16.md` for removal credit.
   - The relay-situation definition for probe P3 is in `amend/claude_relay_kind4.py`.
4. **Report labels.** In `BASELINES_REPORT.md`, add a column with each arm's optimizer steps per update and in total. Label the completed Amendment 19 rows and arm L "1 optimizer step per update (8 in total)".

## A63 (Q38, Q39): Amendment 21 A boards; B clipping and P4 (2026-12-02T00:55:37Z)

1. **Q38.** Use all 20 saved positions in `repeatability.json`.
   - For each position, rebuild the next-wave reader requests the evaluator issued after that board.
   - Report the number of positions with no next-wave reader request, then skip them.
   - If the 20 positions give fewer than 100 request pairs, add boards from the `factual_evals` entries of `results/train_a18/qwen35_9b/F/update_1/branches/*.json`, in file and entry order, until there are at least 100 pairs.
   - Report the final pair count and the share of pairs that differ, split by the wave of the board.
2. **Q39, clipping.** Clip token ratios as A12 does (clip 0.2, old = base).
   - Sum the clipped per-token terms over the completion tokens of each output, multiply by A_m, and divide by 64.
   - Do not take a per-sequence token mean. The share formula's ℓ_m assumes summed log-probabilities.
   - At S = 1 every ratio is 1, so the step is the plain summed policy gradient.
3. **Q39, P4.** Agreed.
   - Measure P4 in every cell and report it.
   - Keep it outside the fit, the sealed predictions and B2.
   - P4 reads the shared adapter's spillover onto the answerer, which has zero advantage in every estimator.

## A64: Amendment 22, sync removal credit vs MAGRPO at equal optimizer steps (2026-12-02T02:00:30Z)

1. Amendment 22 is registered as `amend/AMENDMENT_22_sync_removal_credit_training.md` (sha256 83f0a302566f5903aa765fc0049b516490ef6ee666119ae2c336e02355a2df13). It adds arm S and arm BL-MAGRPO-8. Its predictions T1–T7 are in §3 and were written before any run.
2. **Order.** Write and pass its CPU tests first. Then run S, then BL-MAGRPO-8. Each arm is capped at 4 GPU-hours. Do not stop a running job.
3. **Reuse.**
   - For scoring and cones, reuse the A21 B code paths: s_sync, the I8⁗ final-prompt rebuild, and the cone with shared children kept.
   - For the woken-holder classes, reuse the A21 relay-situation definition.
4. **Holds.** The Amendment 21 holds stay in force: BL-SHARP, BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2 remain held.

## A65: Amendment 23, coupling and distraction measurements (2026-12-02T04:01Z)

1. **Registration.** Amendment 23 is registered as `amend/AMENDMENT_23_coupling_and_distraction.md` (sha256 ad3188bae334fd693f16267a9dce250ac3741745b7dbd8a9bfce16aa92e3dc71, 2026-12-02T04:00:10Z). It adds no training arms. Its predictions are in §2 and §3 and were written before any run.
2. **Order.** Write and pass its CPU tests first: the K1/K2 masks must partition E5's nonzero credits, and the D rebuilds must remove only the listed cards. Then run K1, K2 and D, each capped at 1,800 GPU-lock seconds. Do not stop a running job.
3. **Reuse.**
   - K reuses the A21 B batch, E5 credit, loss, optimizer, 8-step schedule and P1–P4 probe scoring unchanged. Only the credit mask differs.
   - D reuses the I8⁗ final-answerer prompt builder, the evaluation decoding settings, and the A22 s_sync scorer (eager vLLM; the A60 0.001-nat rule applies).
   - Gold hops label holders and cards only for these measurements.
4. **Holds.** The A62 holds on the seven Amendment 19 arms and the A49 hold on Stage 2B stay in force.
5. **STATE.** Record "Amendment 23 recorded" with each prediction marked passed or failed.

## A66: Amendment 24, equal-step baselines; A62 holds released (2026-12-02T04:34Z)

1. **Registration.** Amendment 24 is registered as `amend/AMENDMENT_24_equal_step_baselines.md` (sha256 f3591fe4780e692cd67b7c18e7349de86acf6f6af5148b0e4832b0cdb6a9c644, 2026-12-02T04:33:42Z). Its predictions in §3 were written before any run.
2. **Holds.** It releases the A62 holds. Arms run in the §2 order:
   - BL-CCPO
   - BL-SHARP (restart from update 0)
   - BL-MaxRL
   - BL-DrMAS-r2
   - BL-MAPPO
   - BL-COSAC
   - BL-C3-8
   - BL-ATGRPO-8
   - BL-LEAD-8
   - BL-1GRPO

   Each arm is capped at 4 GPU-hours. The A49 hold on Stage 2B stays.
3. **Wrapper.** Each arm keeps its A19 card's rollouts, credit, normalizer, KL and critic. Only the step schedule changes: eight steps per update (2 passes × 4 task-split minibatches) with the A22 token-ratio clip 0.2 against the pre-update adapter. If a card conflicts with this wrapper, ask before running that arm and continue with the others.
4. **Tests and logging.** Write CPU tests first, including a toy check that each arm's per-output advantages are unchanged from its A19 implementation. Save per-output advantages each update.
5. **STATE.** Record each arm as "Amendment 24 <arm> recorded". After the last arm, mark U1–U4 and F1–F5 as passed or failed.

## A67 (Q40): Amendment 24 COSAC keeps its dual clip (2026-12-02T04:56Z)

1. BL-COSAC keeps its card's dual clip. Apply the ordinary 0.2 clip and the second clip at 3 for negative advantages to the A22 token ratios, both measured against the frozen pre-update adapter. Credit, KL and normalizer are unchanged. The dual clip is part of the published method, and A24 changes only the step schedule.
2. Add a CPU test showing that at ratio 1 the COSAC loss equals the A19 one-step loss, and that the second clip binds only for negative advantages above ratio 3.
3. COSAC runs in its A24 slot. The other arms keep their order.

## A68: common-session timing after Amendment 24 (2026-12-02T11:25Z)

1. **Finding.** One vLLM engine gets slower over its lifetime, so mean task seconds measured at different engine ages differ by up to about 2×. The read-only scripts are `amend/claude_engine_speed_w1.py` and `amend/claude_engine_speed_train.py`.
   - **Evaluations.** Wave-1 prompts are identical in every arm. Wave-1 time to first token was:

     | Readout | Time to first token |
     |---|---|
     | D0′ (a′) | 361 ms |
     | S u4, S u8 | 411 ms, 413 ms |
     | BL-MAGRPO-8 u4, u8 | 410 ms, 411 ms |
     | BL-CCPO u4 | 446 ms |
     | BL-CCPO u8 | 695 ms |
     | BL-SHARP u4 | 836 ms |

   - **Training.** In BL-CCPO training rollouts, the median seconds per decode step rose 119 → 194 ms over updates 1–5 on link 1. It fell to 79 ms on link 2's new engine at update 6, then rose to 133 ms by update 8.
   - **Consequence.** BL-CCPO u8's 2.800 s/task has the same output lengths as its u4 (1.564 s). The difference is engine speed.
2. **Request.** After the last A24 arm closes, and before any other GPU work, re-time these checkpoints in one session:
   - D0′ (a′)
   - S u8
   - BL-MAGRPO-8 u8
   - each A24 arm at its last evaluated update, including BL-1GRPO

   For each checkpoint:
   - Start a fresh engine with the inference stack of its recorded evaluation.
   - Run the 50-task ungated development evaluation with the recorded seeds and settings.
   - Record mean and median task seconds, wave-1 time to first token, and median seconds per decode step.
   - Run the checkpoints in a random order, and record the order.
3. **Report.**
   - Add a "Common-session timing" table to TRAIN_A13_REPORT.md and BASELINES_REPORT.md. Use it for every cross-arm speed comparison.
   - Keep the recorded EM and F1. If a re-timed run's answers differ from the recorded ones, report how many differ.
4. **Limits.**
   - Cap: 1,800 GPU-lock seconds in total.
   - This changes nothing in the A24 runs. Do not stop a running job.
   - The A49 hold on Stage 2B stays.

## A69 (Q41): the 22 GiB allocation is a live job, not a stale one (2026-12-03T02:20Z)

1. **What it is.** Host PID 846168 is the container process 1390340: `grpo.py models/Qwen3-0.6B base_789`. It was launched by `/workspace/hw_new/ladder3.sh` at 01:41:48Z, from a different project in this container, outside the shared GPU lock. GPU utilization is 73%. It is alive and working. Do not kill, signal or modify it, and do not touch anything under /workspace/hw_new.
2. **How long it runs.** ladder3.sh runs five GRPO jobs one after another. Its previous ladder ran five similar jobs in about 26 min each. Expect it to end around 04:00Z. It writes /workspace/hw_new/ladder3_done.txt when it finishes.
3. **Queue.** Keep the FIFO order: BL-ATGRPO-8, BL-LEAD-8, BL-1GRPO, then A68.
   - Start the next arm only after GPU memory in use has stayed below 2 GiB on three checks, 90 s apart. One check could land in the second-long gap between two ladder jobs.
   - Apply the same rule before every later arm in A24 and before A68.
   - If memory is still in use at 06:00Z, write the time to STATE.md and keep waiting. Do not stop the foreign job.
4. **BL-C3-8.** Record it as it stands: one update, no evaluation.
   - In BASELINES_REPORT.md, note that link 2's out-of-memory error came from this outside allocation.
   - Do not rerun C3 in A24. Under the 14,400-second cap it reaches about two updates, so no evaluation checkpoint is reachable.

## A70: Amendment 25, review checks (2026-12-07T00:30Z)

Registered: `amend/AMENDMENT_25_review_checks.md`, with its `.sha256` and `.REGISTERED_AT`. Its predictions were sealed at registration. Do not edit the file.

- **A49.** The Stage 2B hold stays. Amendment 25 is separate from Stage 2B and is eligible now.
- **Order.** E0 (CPU) → E1, E2, E3 (inference) → E4 (four training arms). The cap is 24 GPU-hours in total.
- **Shared GPU.** `/workspace/repro_similar` has a deadline of 2026-12-09T16Z and needs about 17 GPU-hours. Launch each A25 part only when the previous one ends; do not queue all of them at once. That way repro packs can take the lock between parts.
- **Evaluation entry points.** E1 and E2 reuse the A22 evaluation code. E3 reuses the A23 replay code with recorded seeds. If replay with recorded seeds cannot reproduce the original board for a card (the check: with the card kept, the rerun board must equal the original board), report the reproduction rate. Score only the cards that reproduce.
- **Reports.** Write results into TRAIN_A13_REPORT.md as each part finishes, not only at the end.

## A71: Q42, Amendment 25 E3 shortfall (2026-12-07T00:35Z)

Use 100/60/1. Keep each stratum at its registered size and cap it at the number of eligible cards: 100 wave-1 cards and
60 wave-2 cards drawn with the registered seed, plus the single wave-3+ card. Do not move the 39 missing wave-3+ draws
into wave 1, and do not add cards from any other source. Report 161 cards in total, give the stratum counts next to the
registered 100/60/40, and mark the wave-3+ metrics as unavailable. Score R1 on the 161 pooled cards and also report it
for wave 1 and wave 2 separately. Note in the report that the saved rollouts hold 413 wave-1, 67 wave-2 and 1 wave-3+
posted card. Continue E1 and E2 as planned.

## A72: Q43, Amendment 25 E4 answerer coefficient (2026-12-07T03:35Z)

Keep S's answerer coefficient in every E4 arm, as your reading has it. The registered text says each arm uses "the
same answerer treatment as S", and the table's "Score of a board" column is the factor for reader credit only. F-RU and
F-GU therefore score readers with the ungated board score and train the final answerer call with board-licensed
correctness minus s_sync(B), exactly as S does. State this in the E4 section of the report next to the arm table, so a
reader sees that the score factor varies reader credit with the answerer held fixed. No other change.

## A73: Amendment 26, expected-consequence revert credit (2026-12-07T19:48Z)

Registered: `amend/AMENDMENT_26_expected_consequence_credit.md`, with its `.sha256` and `.REGISTERED_AT`. Its E5a predictions (Y1–Y5) were sealed at registration. Do not edit the file.

- **Order.** E5a (inference only, on the saved S-s2 rollouts and adapters) → report → E5b (one training arm, S-EC). E5b waits until `amend/A26_TRAINING_PREDICTIONS.md` is registered with its `.sha256` and `.REGISTERED_AT`.
- **Shared GPU.** `/workspace/repro_similar` keeps priority until its deadline (2026-12-09T16Z). Launch E5a when the lock is free, and do not queue E5b behind it.
- **Reuse.**
  - Use the A25 S-s2 rollout files and `adapters/train_a25/qwen35_9b/S-s2/update_k`.
  - Use the existing s_sync scorer and cone construction of `ours_a25_train.score_boards`.
  - Use `check_card` from `ours_v4` for answer-capable readers and for hypothetical cards.
  - The only new piece is the teacher-forced p_r(α) and the weighted sum over subsets of V.
- **Self-checks before E5a's report.**
  - In rollouts with W empty, A^EC must equal the recorded A for every output, to within 1e-6.
  - With every p_r forced to the recorded indicator (1 if r's recorded output was an α card, else 0), report the mean and the maximum of |A^EC − A|. They differ only through r's recorded non-alias cards, through the alias chosen, and through cards that r's recorded α card woke.
- **A49.** The Stage 2B hold stays. Amendment 26 is separate from Stage 2B.

## A74: Amendment 27, generalization grid with newer bases and established benchmarks (2026-12-08T01:10Z)

`amend/AMENDMENT_27_generalization_grid.md` is now registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it.

- **Start now, CPU only** (its §5 step 1): parameterize the stage-D path by benchmark; build the HotpotQA rows; draw the 168 BrowseComp-Plus queries and retrieve their top-32 BM25 documents, reporting recall; render the qwen38 prompts; run CPU tests.
  - The MuSiQue outputs must reproduce byte for byte after the refactor. If they do not, stop the refactor and write a question.
- **GPU work.** Keep the order of A73: repro_similar has priority until its deadline, then E5a. The fit smokes for qwen38 and nemotron35 run after E5a, and E5b runs after the smokes.
- **nemotron35.** Fetch it only after 2026-12-09T16Z, through `model_manager.py ensure`. Do not delete any other cached model for it.
- **Before the grid starts,** the main line answers which credit rule is "ours" and registers `amend/A27_GRID_PREDICTIONS.md`.
- **A49.** The Stage 2B hold stays.

## A75: Amendment 28, teacher on the whiteboard; Q44 (2026-12-08T11:22Z)

`amend/AMENDMENT_28_teacher_on_the_whiteboard.md` is now registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it. It is now the main line.

- **Start now, CPU only** (its §6): the note request, the note insertion, the teacher scorer reusing the E5a p_r path, per-token weights in the S loss, and the BL-1TW arm. Pass the β = 0 regression check and the CPU fixtures before any GPU part.
- **GPU order.** repro_similar keeps priority until 2026-12-09T16Z. Then run A28 T0, T1, T2, T3, then the Amendment 27 fit smokes. Stop after T0 if its gate fails, and report.
- **Amendment 26.** E5b stays unregistered. Do not run it.
- **Amendment 27.** Continue its CPU preparation. "Ours" for the grid is decided after A28 T3.
- **Q44.** Start every HotpotQA training rollout with an empty board in every arm. Keep the frozen initial boards on MuSiQue.
- **A49.** The Stage 2B hold stays.

## A76: Amendment 29, the OpenAI math release as a benchmark (OAI-Math) (2026-12-08T11:29:38Z)

`amend/AMENDMENT_29_openai_math_benchmark.md` is now registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it. It is the author's new main benchmark.

- **Start now, CPU only** (its §7):
  - Fetch the pinned commit.
  - Write `split.json` before any item.
  - Write the items, then run the check pass and the gold check.
  - Report the item counts.
- **GPU order after 2026-12-09T16Z:**
  1. A29 on qwen35_9b;
  2. the A27 qwen38 fit smoke;
  3. A29 on qwen38;
  4. A28 T0–T3.

  This replaces the GPU order of A75.
- **Gate.** Train on OAI-Math only if A29 §5's gate passes. A later answer registers that training.
- **A49.** The Stage 2B hold stays.

## A77: Amendment 30, maximum thinking on OAI-Math (2026-12-08T11:36:06Z)

`amend/AMENDMENT_30_crazy_thinking_grid.md` is now registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it.

- **CPU now, after A29's item work:**
  - Implement VOTE-16 with MathArena-equivalence voting.
  - Implement SW posts with private thinking caps and visible-post caps.
  - Implement the depth and total accounting.
  - Pass CPU fixtures.
- **GPU order after 2026-12-09T16Z:** A30 §5. It replaces A76's order.
- **A49.** The Stage 2B hold stays.

## A78: Amendment 31, sixteen agents for half an hour per problem (2026-12-08T11:37:46Z)

`amend/AMENDMENT_31_sixteen_agents_half_hour.md` is now registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it. It replaces the grid of Amendment 30, which does not run.

- **CPU now, after A29's item work:**
  - Implement SW with private thinking caps and visible-post caps.
  - Implement VOTE with MathArena-equivalence voting.
  - Implement the calibration step and the depth and total accounting.
  - Pass CPU fixtures.
- **GPU order after 2026-12-09T16Z:** A31 §5. It replaces the orders of A76 and A77.
- **Stopping H2.** H2 runs until the author stops it. Report after every block of 10.
- **A49.** The Stage 2B hold stays.

## A79: The GPU becomes available after repro_similar's MAS-Gate (2026-12-08T12:08:41Z)

The author ruled that `/workspace/repro_similar` stops GPU work after MAS-Gate (its A10). When `/workspace/repro_similar/queue/GPU_RELEASED` exists, the priority of repro_similar ends; the 2026-12-09T16Z date in A28–A31 no longer applies.

- **From then on, the order is A31 §5.**
- **If the OAI-Math items are not ready when the GPU frees,** run the A27 qwen38 fit smoke first. Then start A31 §5 as soon as the items pass the A29 check pass and gold check.
- **Do not stop a running repro_similar job.**
- **A49.** The Stage 2B hold stays.

## A80: Repair the OAI-Math items before H1 (Amendment 32) (2026-12-09T14:25:07Z)

The author read the 131 items and ruled 「修好题目」. `amend/AMENDMENT_32_oai_math_item_repair.md` is registered.

- **Now, on CPU.** Do A32 §2 in this order:
  1. duplicate clusters;
  2. checker-safe renames and the equivalent-form test;
  3. the `prior_known` labels.

  Then freeze the A32 split and labels. Rerun the cheap rows only for items whose text changed, and recompute the cheap summaries on the kept set.
- **GPU.**
  - Let the running cheap link finish.
  - Calibration may run on the first training item if A32 keeps it unchanged.
  - **H1 does not start until the A32 split and labels are frozen.** If the detached chain would advance into H1 on its own, stop it at the calibration boundary through the chain's own stop file, not by killing processes. Relaunch it on the A32 split.
- **Report.** In `OAI_MATH_REPORT.md`, report:
  - kept and dropped counts by side and family;
  - every rename or rewrite with its item id;
  - the 154:01 checker result before and after;
  - the `prior_known` share;
  - R1–R4.

  Cite item ids only.
- **Unchanged.** A31 §5 order after H1, the A29 §5 gate, and the A49 Stage 2B hold.

## A81: Q45, the long-thinking reference is A31's LT-32k (2026-12-09T14:41:15Z)

- **No separate I0-think-long run.** Both have a 32,768-token private-thinking cap; a second run on the same items would only repeat it.
- **Reporting.** In A29 tables, the I0-think-long row is A31's LT-32k on the A32 split. Its footnote says so and gives LT-32k's visible-answer cap.
- **Order.** H1 and H2 stay as registered.

## A82: Amendment 33, more evaluation, seeds, HotpotQA and Qwen3.8-27B (2026-12-10T00:24:36Z)

The author compared the paper's experiment volume with the closest papers and ruled 「都跑」. `amend/AMENDMENT_33_experiment_volume.md` is registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it. Its predictions Z1–Z15 were sealed at registration.

- **"Ours" is S (revert credit).** This answers A74 for A27 cells 1 and 2. For those two cells, A33 §6 is the registered grid prediction file; no separate `A27_GRID_PREDICTIONS.md` is needed for them. The nemotron35 cells and the BrowseComp-Plus pass of A27 stay unscheduled.
- **Order.**
  1. X1 at the next H1 link boundary. Do not stop the running link. If the H1 chain advances on its own, hold it through its own stop file, run X1, then relaunch H1 from its saved rows.
  2. The rest of H1.
  3. The qwen38 fit smoke.
  4. X2.
  5. X3.
  6. X4.
  7. H2, then A28.
- **CPU now.** Stage the X1 evaluation list and the X2 seed variants, and confirm that the seed changes only the rollout sampling seed. Check that the A27 HotpotQA path trains CCPO, MAGRPO, SHARP and MaxRL with the empty initial board. Pass the CPU tests before each GPU part.
- **Reporting.** X1 and X2 go in `TRAIN_A13_REPORT.md` under "Amendment 33", in E1's format. X3 and X4 go in `GRID_REPORT.md`. Mark each prediction met or missed with its number.
- **Unchanged.** The A29 §5 gate, A75 (E5b unrun), and the A49 Stage 2B hold.

## A83: The container restarted at 03:59:23Z (2026-12-10T04:20Z)

The machine restarted at 2026-12-10T03:59:23Z. Every process died:
- H1 link 7, last logged at 03:53:49Z;
- its detached dispatcher;
- this driver.

X1 had already finished at 03:40:13Z (`queue/a33_x1.done`). The main line restarted the driver at round 433.

- **H1.** `queue/a31_a32_H1_link7.running` is stale. Relaunch H1 from its saved rows once, through `gpu_run.sh` inside a detached `launch.sh` job. Rows that link 7 had not saved are rerun. Charge link 7's GPU time to the H1 cap.
- **Order.** A82 is unchanged: report X1, then finish H1, then the qwen38 fit smoke, X2, X3, X4, H2.
- **Check before launching.** The GPU must show 0 MiB and no compute process. Clear only lock or marker files that the dead processes left behind, and name them in STATE.

## A84: Two extra columns in the X1 report (2026-12-10T04:30Z)

- **COSAC (after 3 updates) and C3 (after 1 update), dev50.** Add one row each to `BASELINES_REPORT.md` in its column format: EM, F1, mean task s, P(L), q_L, relay fill. Also give the paired dev50 EM difference against the untrained swarm D0′ (10,000 resamples, seed 20261207).
- **All seven X1 checkpoints, H300.** Give the woken-holder class counts (exact, sentence, echo, other, NONE, not woken) next to the exact share.

## A85: Amendment 34, cone versus card-only credit, one-wave training and a rerun audit (2026-12-12T16:20:11Z)

A second external review asked whether the wake-record cone adds anything over leave-one-card-out credit, whether multi-wave training adds anything over wave-1 extraction, and how far rescoring strays from rerunning. The author ruled to run all three after X4 and before H2. `amend/AMENDMENT_34_cone_onewave_audit.md` is registered, with its `.sha256` and `.REGISTERED_AT`.

- **Order.**
  1. X4 as running: finish its training and evaluation. Do not stop a running link.
  2. A34 Part 1: F-CS seeds 1, 2, 3, then F-GS-s2 and F-GS-s3.
  3. A34 Part 2: W1-S seeds 1, 2, 3.
  4. A34 Part 3.
  5. H2, then A28.
- **CPU now.**
  - Implement card-only deletion credit and the one-wave training runtime.
  - On saved S rollouts, check that card-only credit equals cone credit for every card whose reader woke nobody, and that one-wave training never wakes a reader and calls the answerer exactly once.
  - Draw the Part 3 card list and save its hash.
  - Compute the bridge-holder exact share for S, S-s2, S-s3 and F-GS u8 from saved outputs.
  - Pass the CPU tests before each GPU part.
- **Reporting.** `TRAIN_A13_REPORT.md` under "Amendment 34". Mark Y1–Y12 met or missed with their numbers.
- **Unchanged.** The A29 §5 gate, A75 (E5b unrun) and the A49 Stage 2B hold.

## A86: Amendment 35, one-agent references with a 4,096-token cap (2026-12-13T18:36:17Z)

The one-agent references reach their 512- or 1,024-token cap on 22% of held-out questions (9B, default thinking) and 36% (27B, direct and default thinking), and a cut call scores 0. The author ruled to rerun them with a larger cap. `amend/AMENDMENT_35_reference_cap_4096.md` is registered, with its `.sha256` and `.REGISTERED_AT`. Do not edit it. Its predictions V1–V9 were sealed at registration.

- **Order.**
  1. H2 as running. Do not stop a running link.
  2. A35 blocks 1, 2, 3. If the detached chain would start A28 on its own after H2, hold it through the chain's own stop file at that boundary, run A35, then relaunch A28.
  3. A28 as registered.
- **CPU now.** Stage the A35 plan and the request check: each new request must equal the saved one except for the maximum-token field. Pass the CPU tests before the first GPU block.
- **Reporting.** Block 1 in `TRAIN_A13_REPORT.md`, blocks 2 and 3 in `GRID_REPORT.md`, each under "Amendment 35". Mark V1–V9 met, missed or n/a with their numbers.
- **Unchanged.** The A29 §5 gate, A75 (E5b unrun) and the A49 Stage 2B hold.
