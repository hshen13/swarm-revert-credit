# Amendment 18 — one update rule, no hand-set gate

Applies to qwen35_9b stage D (amendments 13 to 17). Everything not named here is unchanged.

## 1. Why

**The A17 gate measured the wrong thing.** Arm E stopped at its repeatability gate: 2 of 20 pairs differed by more than 0.01, with a maximum of 0.0116. The fixed threshold of 0.01 does not depend on the size of the effects being learned.

- Over the 60 repeated pairs of the three gate runs, the evaluator difference has SD 0.0034, which is 0.0024 per evaluation.
- In E update 1, the evaluator differences have SD 0.26 for posted wave-1 cards (n = 303) and SD 0.18 for posted cards of readers woken by a board value at wave 2 or later (n = 43).
- Evaluator noise therefore adds about (0.0034/0.18)² ≈ 0.04% to the variance of an advantage. Training does not need a gate on it.

**Per-role normalization changes the direction of the update.**
- The reader loss is divided by the reader positive advantage mass M_r, and the answerer loss by its own M_a. The update is then ĝ_r/M_r + ĝ_a/M_a. Its direction depends on the random ratio M_a/M_r and is not the gradient of the objective.
- In E update 1, 67.5% of first-token reader advantages were exactly 0, so M_r was set by a small number of outputs.

**Time is a constraint, not a reward term.** The project requires a mean of at most T* = 1.64 s per task. Every swarm readout so far took 1.03 to 1.48 s, so the constraint is slack. Its Lagrange multiplier λ is therefore 0 (KKT).

## 2. Update rule (arm F)

**F1 (credit).** Reader credit is the two-branch estimator of amendment 16, with the A17 evaluator as the return (E1, E2), the A53 rules and the arm B forced samples. Rejected outputs leave the board unchanged and receive 0 from the estimator itself.

**F2 (one normalizer).**
- All reader and answerer terms of an update are summed and divided by one constant, the number of rollouts in the update.
- The answerer advantage is R minus the mean of the kept group (A47), with no division by positive mass.
- No other rescaling is applied.

**F3 (no repeatability gate).**
- Before update 1, evaluate the unchanged factual boards of the 8 P update-8 development rollouts twice, as in E3.
- Report the SD of the differences and compare it with the SD of the advantages. This is a report and does not stop training.

**F4 (time).**
- λ = 0 while the mean training-rollout time per task stays at or below 1.64 s.
- Log that mean for every update. If it exceeds 1.64 s, stop after that update and report. The time term then becomes active and needs its own ruling.

**F5 (diagnostic, measurement only).** Score the 50 final boards of B update 8 at the final answerer prompt only, with no continuation, by teacher-forced alias probability.
- Score them twice: with the base model (adapter off) and with the B update-8 adapter.
- Report the mean probability and the share above 0.5, split by whether some card on the final board contains the last-hop answer as text (gold hops for measurement only).

**Alias scoring.** Use the bounded, synchronous scheduling of E link 4. If the CUDA illegal memory access recurs, retry once in a fresh process. If it happens again, stop and report.

## 3. Run

1. **D5, arm F.**
   - Starts from the base model (update 0), U = 8, runtime I8⁗, the tasks, seeds and injections of arm E.
   - Evaluations at updates 4 and 8: ungated, plus the injection probe.
2. **Order.** Takes the next GPU hold. Do not stop a running job.
3. **Cap.** 4 GPU-hours, evaluator calls and F5 included.

**CPU tests.**
- One normalizer for all roles; no positive-mass division remains.
- No code path stops training on the F3 statistic.
- The F4 stop fires on a synthetic mean above 1.64 s.

## 4. Predictions

Gold hops are used for measurement only. ρ is the share of tasks without the last hop on the board after wave 1 that have it on the final board (hop_fact). It was 0.13 for D0′ (b′), 0.12 for P u8 and 0.16 for B u8.

- **G-1.** ρ at F update 8 is at least 0.30.
- **G-2.** At F update 8, with some final card containing the last-hop answer, the answerer is right in at least 0.78.
- **G-3.** EM at F update 8 is above 25/50 at no more than 1.64 s. Report paired 95% CIs against D0′ (b′), P u8, B u8.
- **Project targets**, reported as met or not met: EM at least 0.69, and mean task seconds at most 1.64.

## 5. Report

Add a section "Amendment 18" to `TRAIN_A13_REPORT.md` with:

- The F3 and F5 results.
- F rows in the D1 table format, with the relay breakdown, ρ, and the injection probe.
- Per update:
  - evaluator calls and GPU seconds;
  - the advantage distribution of each role (mean, SD, share exactly 0);
  - the norms of the reader and answerer gradient terms before they are summed;
  - the mean training-rollout time per task.
- G-1 to G-3 as passed or failed.

When arm F finishes, record "Amendment 18 qwen35_9b F update 8 recorded" in STATE.

## 6. Unchanged

- The hard rules. After the first frame, no gold information enters the runtime. The training signal is the task answer. Gold hops are used for measurement only.
- The runtime I8⁗, development items and one-agent references.
- Gemma and all other bases. Stage 2B stays held under A49.
