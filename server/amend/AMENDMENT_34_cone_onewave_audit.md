# Amendment 34 — cone versus card-only credit, one-wave training, and a sampled rerun audit, with predictions

Applies to qwen35_9b stage D on MuSiQue. Predictions are written before any run. Gold hops label outputs only; they never enter training or the runtime.

## 1. Why

A second external area-chair review of the paper (2026-12-12) asked three questions that existing runs cannot answer.

- **Does the cone matter?** S deletes a card together with every card it caused. No arm deletes only the card itself under the same score, so the paper cannot tell whether the wake records add anything over leave-one-card-out credit. Group credit with s_sync (F-GS) has one seed.
- **Relay or extraction?** On H300, S answers 114/300 after wave 1 and 124/300 after all waves; most of its gain is already present after wave 1. No swarm has been trained with a one-wave runtime, so the paper cannot tell whether multi-wave training adds anything beyond better wave-1 extraction.
- **How far does rescoring stray from rerunning?** E3 compared rescore and rerun credit on 153 cards drawn by wave, with one rerun per card. The reviewer asks for a larger uniform sample drawn before any credit is seen, rerun noise, and the error in the gradient rather than only in the sign.

## 2. Experiments

Run the parts in this order after X4 (training and evaluation) is recorded and before H2. Total cap: 24 GPU-hours.

### Part 1 · Cone versus card-only versus group credit, training

Every arm follows the S protocol exactly: Amendment 22 schedule, 8 updates × 8 optimizer steps, s_sync as the board score, the same answerer credit as S (Equation 7 of the paper: board-licensed correctness minus s_sync(B)), and a 4 GPU-hour cap per run. Seed k adds 1000·(k−1) to the rollout sampling seed only, as in X2; the task schedule and LoRA initialization are unchanged.

| Order | Arm | Reader credit | Seeds |
|---|---|---|---|
| 1 | F-CS | Card-only deletion: A_m = s_sync(B) − s_sync(B∖{m}). Only card m is removed; every other card stays on the board, including cards of readers that m woke. NONE and rejected outputs get 0 | 1, 2, 3 |
| 2 | F-GS-s2, F-GS-s3 | Group leave-one-out with s_sync, exactly as A25 F-GS | 2, 3 |

- **Cone arm.** S, S-s2 (A25) and S-s3 (X2) are the three cone seeds; they are not rerun.
- **Evaluation.** Each new arm at u8 on dev50 and H300, full and wave-1-only, in the A25 E4 format, with fresh engines.
- **New measure for every cone, card-only and group run (including the existing S, S-s2, S-s3, F-GS u8 evaluations, recomputed on the CPU from saved outputs).** Bridge-holder exact share: among wave-1 outputs of holders of a hop that is not the last hop, the share that is exactly that hop's span. Report it on dev50 and H300.
- **Logging.** Save per-output advantages as in A24.

### Part 2 · One-wave training

| Arm | Runtime during training | Reader credit | Seeds |
|---|---|---|---|
| W1-S | Wave 1 only: readers post once, the router wakes nobody, and the answerer is asked once after wave 1 and must answer (no MORE) | Revert credit with s_sync; with one wave the cone of a card is the card itself | 1, 2, 3 |

- Everything else as S: schedule, seeds as in Part 1, 8 × 8 steps, answerer credit, 4 GPU-hour cap per run.
- **Evaluation.** Each W1-S seed at u8 on dev50 and H300, in both the wave-1-only runtime (as A25 E2) and the full runtime. Report woken-holder exact share for the full-runtime evaluations.

### Part 3 · Sampled rerun audit, inference only

- **Sample.** From the saved S u8 H300 full-runtime evaluation rollouts, draw 300 posted cards uniformly at random with seed 20261213, before computing any credit. Add every posted card in each of the three A25 E0 classes — (a) its deletion re-admits a suppressed duplicate, (b) its reader was woken by more than one value, (c) its deletion would change a MORE decision — up to 40 per class, drawn with the same seed. Save the card list and its hash before any GPU work.
- **Rescore credit.** As in training: s_sync(B) − s_sync(B∖C(m)).
- **Rerun credit.** Replay the rollout with the card's reader emitting NONE at that call and regenerate every later call. Do this with 4 sampling seeds per card (recorded seed, then +1, +2, +3). Rerun credit = s_sync(B) − mean over the 4 reruns of s_sync(rerun board). Also report the standard deviation across the 4 reruns.
- **Gradient comparison.** On the 300 uniform cards, with the S u8 adapter and no update, compute g_x = Σ_m A_x(m) ∇ log π(a_m | o_m) over the LoRA parameters for A_x = rescore credit and for A_x = rerun credit. Report cos(g_rescore, g_rerun) and ‖g_rescore‖ / ‖g_rerun‖.
- **Report.** Sign agreement on cards with nonzero rerun credit, Spearman correlation, mean absolute difference, and mean signed difference, for the uniform sample and for each class (a)–(c).

## 3. Predictions

**Reference numbers (H300 unless stated).**

| Readout | Full EM | Wave-1-only EM | Woken-holder exact share | Wave-1 holder exact share |
|---|---|---|---|---|
| D0′ (a′) | 0.307 | 0.267 | — | — |
| S u8 | 0.413 | 0.380 | 0.291 | — |
| S-s2 u8 | 0.420 | 0.407 | 0.298 | 0.521 |
| S-s3 u8 | 0.413 | — | 0.323 | — |
| F-GS u8 | 0.370 | 0.320 | 0.147 | 0.317 |

**Part 1.** Card-only credit equals cone credit for every card whose reader woke nobody, so the two rules differ only on cards that woke a holder. Judgment, not derived.

| Id | Prediction |
|---|---|
| Y1 | F-CS three-seed mean H300 EM in [0.37, 0.43] |
| Y2 | Cone (S, S-s2, S-s3) minus F-CS, seed-pooled H300 EM difference in [−0.02, +0.05] (point +0.02) |
| Y3 | Bridge-holder exact share on H300, three-seed means: cone minus F-CS ≥ +0.05 |
| Y4 | F-CS woken-holder exact share on H300, three-seed mean, within ±0.08 of the cone mean |
| Y5 | F-GS-s2 and F-GS-s3 each: H300 EM in [0.33, 0.41], woken-holder exact share ≤ 0.20 |
| Y6 | Cone minus group (F-GS, F-GS-s2, F-GS-s3), seed-pooled H300 EM difference ≥ +0.03 with the interval above 0 |

**Part 2.**

| Id | Prediction |
|---|---|
| Y7 | W1-S three-seed mean H300 EM in the wave-1-only runtime in [0.35, 0.42] |
| Y8 | Cone full-runtime three-seed mean minus W1-S wave-1-only three-seed mean, seed-pooled, in [−0.02, +0.06] (point +0.02) |
| Y9 | W1-S in the full runtime: woken-holder exact share ≤ 0.15 (three-seed mean), since woken calls never occur in its training |

**Part 3.**

| Id | Prediction |
|---|---|
| Y10 | Uniform sample: sign agreement ≥ 0.85 on cards with nonzero rerun credit, and Spearman ≥ 0.70 |
| Y11 | cos(g_rescore, g_rerun) ≥ 0.80 |
| Y12 | Class (a): sign agreement ≤ 0.75 |

## 4. Report

- **TRAIN_A13_REPORT.md.** Add an "Amendment 34" section with the Part 1 and Part 2 rows in the A25 E4 format, the bridge-holder exact shares, the seed-pooled intervals (10,000 resamples of questions, seed 20261207, averaging over seeds within each question, as in X2), the Part 3 tables, and Y1–Y12 each marked met, missed or n/a.
- **Files.** Save per-question correctness, per-output advantages, the Part 3 card list with its hash, and the rerun scores under `results/a34/`.
- **STATE.** Record "Amendment 34 Part <n> recorded" after each part.

## 5. Unchanged

- **Hard rules.** Gold hops never enter training or the runtime.
- **Order after this amendment.** H2, then A28, as registered.
- **Process.**
  - Do not stop a running job.
  - If a part conflicts with an existing card, write a question in QUESTIONS.md and continue with the other parts.
  - A run that reaches its cap is evaluated at its last completed update and labelled with it.
