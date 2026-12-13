# Amendment 12 — enough optimizer steps, one estimator for every arm

Registered before any run under it. Amends section 4 of amendment 11 ("Common") for both bases. Interface I8″, tasks, arms, credit rules, critic, runtime gate and predictions C1–C4 are unchanged.

## 1. Why

- Stage C on qwen35_9b ran 4 updates per arm under the 12 GPU-hour cap, i.e. 4 AdamW steps at learning rate 2e-5. Every arm stayed at 10/50 EM, the share of posted cards carrying a hop fact moved by at most 0.005, and the A3″ probe moved from −5.6 to −2.8 points. Four optimizer steps do not move the policy. The registered design (one step per update, 16 updates) would have made 16 steps; it could not test C1–C4 at its full length either. The 4-step run stays reported as is in `TRAIN_V4PP_REPORT.md`.
- Cost per step was dominated by fixed work: model loading and process start (about 90 s per update), and in arm O the per-output gradient norms (937–1,347 s per update, one backward per output).
- GT, MX and MC used the vLLM sampled log-probabilities as the old policy in the clipped ratio. Sampled and replayed log-probabilities differed by 0.14–0.19 nats per token on average across updates (maximum 16.5), and by 0.19 already at GT update 1, when the adapter was still zero. With clip 0.2 a large share of their tokens lost their gradient, while O and SF used the plain likelihood. The arms did not share one estimator.

## 2. Changes

1. **Padding check, before any update.** On the first batch of the first arm, replay 64 sampled outputs both padded and one at a time. If the mean absolute difference exceeds 0.02 nats per token, fix the padded replay (left padding through the linear-attention layers) before training, and report the difference before and after.
2. **One estimator.** Before the first step of an update the training model recomputes the log-probabilities of the batch without gradient; these are the old policy. In every arm (O, GT, MX, MC, SF, 1A) every weighted term `w · log π(a|o)` of the arm's loss becomes, per token, the clipped surrogate `−min(r·w, clip(r, 0.8, 1.2)·w)` with `r = π / π_old`. Constructed targets of arm O enter the same way. The vLLM-versus-replay difference is reported (mean, 99th percentile, maximum) and does not enter the loss.
3. **Steps.** Each update makes 2 passes over its batch in 4 minibatches split by task: 8 optimizer steps per update. Learning rate, rank and clip are unchanged.
4. **Resident models.** One process keeps the training model and the vLLM engine loaded across the updates of a cell; each new adapter reaches vLLM as a new LoRA request.
5. **Gradient norms of arm O.** The per-output gradient norms used by the role baseline are computed exactly inside the replay backward (per-example norms of the LoRA gradients), not with one backward per output. If that is not possible, write a question; do not change the weights.

## 3. Schedule and budget

- Order on the GPU: the old-procedure 1A job may finish or be stopped by its owner at a safe point; then qwen35_9b under this amendment; then pilot part 20, A6, and gemma4_12b under this amendment.
- Caps for this amendment: qwen35_9b 12 GPU-hours, gemma4_12b 8 GPU-hours, counted from the first run under it.
- Every arm of a base runs the same number of updates `U`: 16 if the cap allows, otherwise the largest even number that fits, from the measured cost of the first update of arm O and of arm GT. Say which.
- Arm order: O, GT, 1A, SF, MC, MX on qwen35_9b; O, GT, 1A, SF on gemma4_12b. Each arm is evaluated as soon as it finishes.
- Evaluations at updates 0 (the shared update-0 rows are reused), `U/2` and `U`, with the report items of amendment 11 section 4 and the A3″ probe for arm O.
- Add one readout per evaluation: the mean absolute per-token change of the reader log-probability on the update-0 evaluation outputs, `|log π_u − log π_0|`, so that a policy that did not move is visible as such.

## 4. Predictions

C1–C4 of amendment 11 section 6, read at update `U`. A failed prediction is reported as failed.

## 5. Report

`TRAIN_A12_REPORT.md`, with the padding check, the replay difference, the schedule `U`, GPU-seconds per update split into sampling, old log-probabilities, steps and evaluation, and the tables of `TRAIN_V4PP_REPORT.md`.

## 6. Unchanged rules

Seeds, no remote code other than the pinned exception, no new downloads, kill only by numeric process id, append-only shared files, development items 101 to 200 untouched, test items untouched, the data rules of amendment 08.
