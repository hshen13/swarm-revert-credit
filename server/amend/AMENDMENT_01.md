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
