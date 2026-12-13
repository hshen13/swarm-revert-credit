# Amendment 22 — sync removal credit vs MAGRPO at equal optimizer steps (outcome-level test)

Applies to qwen35_9b stage D. Adds two training arms with predictions written first. Runtime I8⁗ (not the A21 C closed reads, which cost EM and time). Amendment 21 holds stay.

## 1. Why

Amendment 21 B:
- **Confirmed** the mechanism prediction B3. On one batch, 8 steps of removal credit scored with the lenient answerer moved woken holders from exact toward sentence (−0.59). The same credit scored with s_sync moved them toward exact (+0.215). MAGRPO was flat (−0.006).
- **Failed** the quantitative share law (holdout R² −0.27; a post-hoc class-level version also failed on frozen cells, R² −1.32).

This amendment tests whether the confirmed mechanism moves the relay over training. MAGRPO, run at the same number of optimizer steps, is the control.

## 2. Arms

Both arms:
- **Schedule and budget.** Start from the base model and run U = 8 updates on the Amendment 19 schedule: 16 tasks × 4 rollouts per update, the same seeds, runtime I8⁗, answerer_samples = 1.
- **Steps.** 8 optimizer steps per update: two passes × 4 minibatches split by task.
- **Loss.** The A21 B loss: PPO token-ratio clip 0.2, old = the adapter before the update, clipped terms summed over completion tokens × A, divided by 64.
- **Optimizer.** The A19 LoRA configuration, AdamW, learning rate and gradient clip 1.0. No KL.

**Arm S (sync removal credit).**
- s_sync(B) is the sum, over gold aliases whose normalized text equals the normalized value of a card on B, of the teacher-forced P(`ANSWER: <alias>`) at the final answerer prompt rebuilt on B. Score with the adapter that generated the rollouts, with no gradient.
- **Posted reader card m:** A = s_sync(B) − s_sync(B ∖ C(m)). The cone C(m) is defined as in A21 §4.2, and shared children stay.
- **Every other reader output:** A = 0.
- **Final answerer call:** A = 1[normalized parsed answer is a gold alias and equals a board value] − s_sync(B).
- **Non-final answerer calls:** A = 0.

**Arm BL-MAGRPO-8.** The BL-MAGRPO joint advantage (EM − task-group mean) on every executed reader and answerer output, with the loss above. It is the BL-MAGRPO card's credit at 8 optimizer steps per update, so its step count matches arm S's.

**Evaluation.**
- **When:** updates 4 and 8.
- **What:** ungated, on the 50 development items, with the injection probe and the D1 relay table.
- **Woken-holder output classes in relay situations:** exact / sentence / echo / other / NONE, as in `amend/claude_relay_kind4.py`, with gold hops for measurement only.
- **Other measures:** P(L1), q_L, q_¬L, ρ, posted cards per task and mean task seconds.
- **Time.** It is reported but not enforced (λ = 0).

**Order and cap.** Run S, then BL-MAGRPO-8, with a cap of 4 GPU-hours each.

## 3. Predictions (written before any run)

The predictions extrapolate the measured A21 B 8-step responses at the base:
- **E5 → S:** exact−NONE +1.87, exact−sentence +0.215, exact−echo +0.345.
- **E1 → MAGRPO-8:** +0.59, −0.006, +0.08.

The extrapolation applies each response once per update to the base woken-holder output mix (exact 12, sentence 45, echo 30, other 24, NONE 12, out of 123). "Other" moves like echo. The result goes through ρ ≈ 0.64 × p_exact × 0.8 and EM = P(L)q_L + (1−P(L))q_¬L, with P(L) = P(L1) + (1−P(L1))ρ, P(L1) = 0.42, q_L = 0.81, and q_¬L = 0.10 for S and 0.17 for MAGRPO-8.

| Id | Quantity at update 8 | Arm S | BL-MAGRPO-8 |
|---|---|---|---|
| T1 | Exact share of woken-holder outputs in relay situations | 0.30–0.60 (point 0.51) | 0.05–0.25 (point 0.14) |
| T2 | Sentence share of the same | ≤ 0.25 | ≥ 0.25 |
| T3 | ρ (relay fill) | 0.15–0.35 (point 0.26) | ≤ 0.12 |
| T4 | ρ(S) − ρ(MAGRPO-8) | ≥ 0.10 | |
| T5 | EM | 21–30 (point 25) | 18–27 (point 23) |
| T6 | Posted cards per task vs D0′ (a′) | higher by ≥ 1 | lower or equal |
| T7 | Mean task seconds | 1.2–1.9 | 0.9–1.3 |

Report each prediction as passed or failed. EM is the least constrained prediction: 50 items give a paired SE of about 0.055.

## 4. Report

- **Report section.** Add "Amendment 22" to `TRAIN_A13_REPORT.md`. Give S and BL-MAGRPO-8 rows in the D1 format, the woken-holder class table at updates 0, 4 and 8, and T1–T7.
- **Baselines report.** Add a BL-MAGRPO-8 row to `BASELINES_REPORT.md`, with its optimizer steps.
- **STATE.** Record "Amendment 22 <arm> update 8 recorded".

**CPU tests.**
- On a toy row: S's reader and answerer advantages, including the zero for an answer that is not a board value.
- The MAGRPO-8 minibatch order matches A12.

## 5. Unchanged

- Hard rules: the training signal is the task answer, through s_sync and the parsed answer. Gold hops never enter training.
- The Amendment 21 holds on the remaining Amendment 19 arms.
- Gemma and other bases.
