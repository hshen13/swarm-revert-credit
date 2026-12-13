# Amendment 33 — More evaluation, seeds, a second task and a second base for revert credit

Predictions are written before any run (§6). Gold labels are for measurement only and never enter training or the runtime. The hard rules, the A49 hold and the process rules are unchanged.

## 1. Why

The author compared the experiment volume of the paper with the twelve closest papers and ruled on 2026-12-09 「都跑」. The paper reruns more baselines than any of them. It is behind on four counts:

- seven baselines have no held-out (H300) score;
- one seed per baseline;
- one training task;
- one base.

This amendment runs the four additions. It adds no method and changes no hyperparameter.

## 2. "Ours"

"Ours" is revert credit as in the paper: arm S of Amendment 22 (s_sync, 8 updates × 8 optimizer steps, S's LoRA configuration, loss and answerer treatment). This answers the A74 question for the A27 cells run here. A28 keeps its place after H2, and A26 E5b stays unrun (A75).

## 3. Parts

### X1 · Held-out scores for the seven baselines (inference only)

- **Checkpoints.**
  - MaxRL, Dr. MAS, MAPPO, AT-GRPO, LEAD-RL: the checkpoint behind each one's Table 1 dev50 row in `BASELINES_REPORT.md`.
  - COSAC: `train_a24/.../BL-COSAC/update_3`.
  - C3: `train_a24/.../BL-C3-8/update_1`.

  COSAC and C3 are the last adapters each run saved before it closed. Label them "after 3 updates" and "after 1 update".
- **Sets.**
  - H300 for all seven.
  - dev50 for COSAC and C3 only, since the other five already have dev50 rows.
- **Protocol.** E1 of `TRAIN_A13_REPORT.md` exactly: fresh engine per checkpoint, the recorded random order, seed 20261207, paired intervals against S u8.
- **Columns.** The E1 columns, plus the wave-1-only EM of E2.
- **Cap.** 2.5 GPU-h.

### X2 · Three seeds for revert credit, CCPO and SHARP

- **Runs.** Five training runs:
  - S-s3;
  - BL-CCPO-s2 and BL-CCPO-s3;
  - BL-SHARP-s2 and BL-SHARP-s3.
- **Seeds.** Seed index k changes only the rollout sampling seed, by +1000·(k−1), exactly as S-s2 did in A25. The task schedule, LoRA initialization and everything else are unchanged. Each run otherwise repeats its Table 1 arm (A22 for S, A24 for CCPO and SHARP).
- **Per-run cap.** 4 GPU-h, as in A24. A run that reaches the cap is evaluated at the last completed update and labelled with it, as SHARP was.
- **Evaluation.** dev50 and H300 for each new adapter, E1 protocol. Then, for each method, the mean over its three seeds.
- **Seed-pooled intervals.** For ours minus CCPO and ours minus SHARP: resample questions (10,000 resamples, seed 20261207) and average correctness over the three seeds of each method within each resample.
- **Cap.** 26 GPU-h for the five runs and their evaluations.

### X3 · Second training task: HotpotQA on qwen35_9b (A27 cell 1)

- **Data and partition.** As in A27 and `GRID_REPORT.md`: 128 scheduled training tasks, dev50, H300; readers 1–10 hold one paragraph each and readers 11–16 hold none; every training rollout starts from an empty board (Q44).
- **Trained arms.** Ours, CCPO, MAGRPO, SHARP, MaxRL. MaxRL is added to A27's list, so that the four baselines with the highest Table 1 dev50 EM are all present. Hyperparameters are each arm's Table 1 settings with no per-cell tuning; memory-only settings may differ (A27 §4). Per-run cap 4 GPU-h.
- **Not trained.** The untrained swarm, and the three single-agent references (direct, default thinking, long thinking on the first 100 H300 questions).
- **Report.** In `GRID_REPORT.md`, in Table 1's format (A27 §6). Holders are labelled by supporting-fact titles, for measurement only. Bridge and comparison questions are also reported separately.
- **Cap.** 24 GPU-h, replacing A27's 12 for this cell.

### X4 · Second base: Qwen3.8-27B on MuSiQue (A27 cell 2)

- **Fit smoke first.** Run the A27 §5.3 fit smoke for qwen38 only, with cap 3 GPU-h. nemotron35 is not fetched under this amendment.
- **Trained arms.** Ours and CCPO, 8 updates × 8 optimizer steps, Table 1 settings, memory-only settings recorded.
- **Per-run cap.** 12 GPU-h each, the same for both. A run that reaches it is evaluated at the last completed update and labelled with it.
  - If the fit smoke projects fewer than 4 completed updates within 12 GPU-h, write a question and do not train.
- **Not trained.** The untrained swarm, and the three single-agent references on qwen38.
- **Evaluation.** dev50 and H300, E1 protocol, in `GRID_REPORT.md`.
- **Cap.** 30 GPU-h for the cell, replacing A27's 20.

## 4. Order on the GPU

1. **X1 at the next H1 link boundary.** When the running H1 link exits, run X1 before the next H1 link starts. Do not stop a running link.
2. The rest of H1.
3. The qwen38 fit smoke (A31 §5 step 4; this is X4's smoke).
4. X2.
5. X3.
6. X4's training and evaluation.
7. H2 (A31 §5 step 5), then A28 as registered.

The A29 §5 gate is evaluated when H1 ends, as registered. It does not change this order.

## 5. Statistics and files

- Paired 95% bootstrap intervals over questions: 10,000 resamples, percentile method, seed 20261207.
- Save per-question correctness for every checkpoint under `results/a33/`.
- After each part, record "Amendment 33 X<k> recorded" in STATE, with GPU-hours used.

## 6. Predictions (sealed at registration)

H300 EM of S u8 is 0.413 and of the untrained swarm 0.307 (E1). "Exact woken share" is E1's column.

| ID | Part | Prediction |
|---|---|---|
| Z1 | X1 | MaxRL, Dr. MAS, MAPPO, AT-GRPO and LEAD-RL each have H300 EM in [0.28, 0.39]. |
| Z2 | X1 | S u8 minus each of those five is ≥ +0.03, and the paired interval lies above zero for at least 3 of the 5. |
| Z3 | X1 | Exact woken share ≤ 0.10 for each of those five. |
| Z4 | X1 | COSAC (after 3 updates) and C3 (after 1 update) each have H300 EM within ±0.05 of 0.307. |
| Z5 | X2 | S-s3: H300 EM in [0.37, 0.46], dev50 EM in [0.40, 0.56], exact woken share ≥ 0.20. |
| Z6 | X2 | Each new CCPO and SHARP seed: H300 EM in [0.32, 0.40], exact woken share ≤ 0.12. |
| Z7 | X2 | Three-seed means on H300: ours minus CCPO ≥ +0.03, ours minus SHARP ≥ +0.02. |
| Z8 | X2 | The seed-pooled interval of ours minus CCPO lies above zero. |
| Z9 | X3 | HotpotQA H300: ours minus the untrained swarm ≥ +0.04, with the paired interval above zero. |
| Z10 | X3 | HotpotQA H300: ours has the highest EM of the five trained swarms. |
| Z11 | X3 | HotpotQA, bridge questions: ours' exact woken share is at least twice the largest among CCPO, MAGRPO, SHARP and MaxRL. |
| Z12 | X3 | HotpotQA H300: the untrained swarm is below default thinking. |
| Z13 | X4 | qwen38 MuSiQue H300: ours minus the untrained swarm ≥ +0.04, with the paired interval above zero. |
| Z14 | X4 | qwen38 MuSiQue H300: ours ≥ CCPO. |
| Z15 | X4 | qwen38: ours' exact woken share ≥ 0.20, and CCPO's ≤ 0.12. |

A miss is reported as a miss, with its cause.
