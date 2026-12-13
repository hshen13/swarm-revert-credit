# Amendment 25 — checks requested by an external review, with predictions

Applies to qwen35_9b stage D. Predictions are written before any run. Gold hops label outputs only; they never enter training or the runtime.

## 1. Why

An external area-chair review of the paper (2026-12-07) raised four questions that existing runs cannot answer.

- **Where the gain comes from.** From base a′ to S u8, P(L1) rose from 8/50 to 25/50, and boards that gained the last hop only in later waves rose from 3 to 6. So 17 of the 20 extra last-hop boards already had it after wave 1. The relay may account for only a small part of the EM gain.
- **Score versus credit.** S changes two things at once: the synchronized score and wake-cone deletion. B3 tested the score on one batch only. A group credit given the same synchronized score has never been trained.
- **Evaluation size.** Fifty development questions and one seed per arm. The paired intervals against CCPO (+0.12 [−0.04, +0.28]) and SHARP (+0.10 [−0.04, +0.24]) include zero.
- **Deletion versus rerun.** Deletion changed 22.7% of next-wave outputs of readers the card did not wake. Duplicate suppression can also make a deleted card's residual board differ from the board a rerun would give. For example, if reader i's card suppressed an identical card from another reader, deleting i's card does not bring the suppressed copy back.

## 2. Experiments

Run them in this order. Total cap: 24 GPU-hours.

### E0 · CPU, before any GPU work

- **H300 manifest.** Sample 300 answerable MuSiQue development questions that are not among the 50 development questions and not in the training schedule.
  - Use seed 20261207.
  - Match the hop mix of the whole answerable development split.
  - Save the IDs and the manifest hash before any evaluation.
- **Deletion audit.** On the saved S training rollouts (updates 1–8), count posted cards:
  - (a) whose deletion would re-admit a card suppressed as a duplicate;
  - (b) that were woken by more than one value;
  - (c) whose wave was followed by a MORE call that the deletion would change.
  - Also state in the report how the current code builds B∖C(m) in each of these cases.

### E1 · Held-out evaluation, inference only

- **Swarm checkpoints.** Evaluate each on H300, ungated, in the A22 format:
  - D0′ (a′)
  - S u8
  - BL-CCPO u8
  - BL-SHARP u4
  - BL-MAGRPO-8 u8
  - BL-1GRPO u8
- **One-agent references.** Direct answer and default thinking on all 300 questions. Long thinking on the first 100 manifest items.
- **Timing.** Run everything in one session, as in A68: a fresh engine per checkpoint, random order, and the order recorded.
- **Statistics.** Report paired 95% bootstrap intervals over questions: 10,000 resamples, percentile method, seed stated. Save per-question correctness for every checkpoint.

### E2 · Wave-1-only answering, inference only

- **Checkpoints and sets.** D0′, S u8, BL-CCPO u8 and BL-SHARP u4, each on the 50 development questions and on H300.
- **What changes.** The answerer reads the board after wave 1, and no later wave runs. Everything else is as in the full evaluation.
- **Report.** EM, P(L), and the per-question pairs of full execution against wave-1-only.

### E3 · Rescore versus rerun, inference only

- **Sample.** 200 posted cards from the S u8 development evaluation rollouts, stratified by wave (wave 1 / wave 2 / wave 3+ = 100 / 60 / 40), with seed 20261207.
- **Rescore credit.** As in training: s_sync(B) − s_sync(B∖C(m)).
- **Rerun credit.** Replay the rollout with the card's reader emitting NONE at that call. Regenerate every later call with the recorded sampling seeds, run the answerer, and take s_sync of the rerun board.
- **Report.**
  - sign agreement on cards whose rerun credit is nonzero;
  - Spearman correlation between the two credits;
  - mean absolute difference;
  - each of these by wave, and for the cards flagged in E0 (a)–(c).

### E4 · Score × credit, training

Four arms. Each follows the S protocol exactly: Amendment 22 schedule and seeds, 8 updates × 8 optimizer steps, the same answerer treatment as S, and a 4 GPU-hour cap.

| Order | Arm | Reader credit | Score of a board |
|---|---|---|---|
| 1 | F-GS | Group leave-one-out: rollout g gets s(B_g) minus the mean of the task's other three rollouts, broadcast to every reader output of g | s_sync, as in S |
| 2 | S-s2 | Revert credit, as in S | s_sync. Rollout sampling seed +1000; the task schedule is unchanged |
| 3 | F-RU | Revert credit, as in S | Ungated: the answerer's probability of the gold answer (the B3 variant), with no board licence |
| 4 | F-GU | Group leave-one-out, as in F-GS | Ungated, as in F-RU |

- **Evaluation.** Evaluate each arm at u4 and u8 on the 50 development questions and on H300, in full and wave-1-only.
- **Logging.** Save per-output advantages, as in A24, and report r_within, R_within, the exact-span share curve and C_K, as for the A24 arms.

## 3. Predictions

**Reference numbers (50 development questions):**

| Readout | P(L1) | Last hop | q_L | q_¬L | EM |
|---|---|---|---|---|---|
| a′ | 8 | 11 | 11/11 | 6/39 | 17 |
| S u8 | 25 | 31 | 25/31 | 0/19 | 25 |

**Wave-1-only.** Derived from the identity EM = Σ_L P(L)·q_L, holding q fixed at the full-run values:

| Id | Prediction | Derivation |
|---|---|---|
| G1 | S u8 wave-1-only EM 17–23 (point 20) | 25·25/31 + 25·0 = 20.2 |
| G2 | a′ wave-1-only EM 11–17 (point 14) | 8·1 + 42·6/39 = 14.5 |
| G3 | S u8 minus a′, wave-1-only, ≥ 4 questions (point 6) | Most of the 8-question gain is already present after wave 1 |
| G4 | Full minus wave-1-only ≤ 3 questions for BL-CCPO u8 and BL-SHARP u4 | Relay fill ≤ 5/34 |

**Held-out set (H300).** H1–H5 are judgment, not derived; the distribution shift is in the questions only.

| Id | Prediction |
|---|---|
| H1 | S u8 − a′ EM in [+0.06, +0.20] (point +0.12), with a paired interval above zero |
| H2 | S u8 − BL-CCPO u8 in [−0.02, +0.14] (point +0.06); S u8 − BL-SHARP u4 in [−0.04, +0.12] (point +0.04) |
| H3 | Woken-holder exact share: S ≥ 0.30; every baseline ≤ 0.25 (aliasing law, as U2) |
| H4 | S u8 − one-agent default thinking EM in [−0.10, +0.06] |
| H5 | S u8 mean seconds per question ≤ 0.25 × default thinking, measured on the same 300 items |

**Rescore versus rerun:**

| Id | Prediction |
|---|---|
| R1 | Sign agreement ≥ 0.80 on cards with nonzero rerun credit, and Spearman ≥ 0.60 |
| R2 | Cards flagged in E0 (a) ≤ 5% of posted cards. Judgment |

**Score × credit**, at u8 on the 50 development questions unless stated. Law W3: the exact-span share moves by logit ≈ 0.64·C_K, where C_K sums the within-rollout contrast. Broadcast credit has zero within-rollout contrast.

| Id | Arm | Prediction | Basis |
|---|---|---|---|
| X1 | F-GS | Exact-span share change in [−0.06, +0.04], P(L1) ≤ 14/50, EM ≤ 21 | W3 with r_within = 0 |
| X2 | F-GU | Exact-span share change in [−0.06, +0.04], EM ≤ 21 | W3 |
| X3 | F-RU | Woken-holder exact share ≤ 0.25, and exact-span share change ≤ +0.05; EM 15–23 (point 19) | Aliasing: the ungated score pays a sentence that contains the answer (B3: −0.59 log-odds) |
| X4 | S-s2 | EM 21–29 (point 25), exact-span share change ≥ +0.10, woken-holder exact share ≥ 0.30 | S replicated |
| X5 | H300 | S u8 and S-s2 each exceed F-GS by ≥ 0.04 EM | X1 against H1 |

## 4. Report

- **TRAIN_A13_REPORT.md.** Add an "Amendment 25" section with:
  - E0 counts and the H300 manifest hash;
  - E1–E3 tables;
  - the E4 rows in the A24 format;
  - G1–G4, H1–H5, R1–R2 and X1–X5, each marked passed, failed or n/a.
- **Files.** Save per-question correctness and bootstrap seeds under `results/a25/`.
- **STATE.** Record "Amendment 25 <part> recorded" after each part.

## 5. Unchanged

- **Hard rules.** Gold hops never enter training or the runtime.
- **A49.** The Stage 2B hold stays.
- **Process.**
  - Do not stop a running job.
  - If a part conflicts with an existing card, write a question in QUESTIONS.md and continue with the other parts.
  - E1–E3 take precedence over E4.
