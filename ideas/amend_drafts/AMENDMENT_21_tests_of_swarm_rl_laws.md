# Amendment 21 — tests of the swarm-RL laws (measurement only)

Applies to qwen35_9b stage D. It adds three measurements, holds the remaining Amendment 19 arms, and adds no training arm.

## 1. Why

**Optimizer steps were unequal.** Every Amendment 19 arm and arm L took one optimizer step per update, so 8 steps in total. Arms O, OA, P, B, E and F took 8 steps per update, so 64 in total. KL to the base after the last update was:

| Arm | KL to base |
|---|---|
| BL-DrMAS | 0.51 |
| BL-LEAD | 0.03 |
| BL-C3 (update 4) | 0.04 |

The derivation (`DERIVATION_v17.md` in the workspace root) states three laws. This amendment tests them before any further training:

1. **Removal credit.** Credit is computed by deleting a card and its descendants.
2. **Credit share under Adam.** The change in a behaviour's log-odds over S steps is about c · S · share_b, where share_b = Σ_m A_m(1[m∈b] − p_b) / sqrt(Σ_m A_m² ℓ_m).
3. **Aliasing.** A shared policy cannot tell a last hop from a middle hop. Plain policy gradients therefore favour whichever of two equally good actions is sampled more often. At the last hop, a sentence that contains the answer is about as good as the exact span, and sentences are sampled far more often. So the shared behaviour drifts to sentences, which do not route.

## 2. Hold

- **Held arms.** BL-SHARP, BL-CCPO, BL-COSAC, BL-MaxRL, BL-1GRPO, BL-MAPPO and BL-DrMAS-r2 do not start.
- **Later reruns.** They will be rerun, with the completed arms, at 8 optimizer steps per update under a later amendment. That amendment will state their predicted results first.
- **BL-SHARP.** It was stopped about 20 minutes into its first link on 2026-12-01 at 21:25Z. Its partial outputs are not used.
- **Completed rows.** The completed Amendment 19 rows stay in `BASELINES_REPORT.md`, labelled "1 optimizer step per update (8 in total)".

## 3. Measurement A: decoding noise floor

- **Inputs.** The 20 wave-1 boards in `results/train_a18/qwen35_9b/repeatability.json`.
- **Runs.** Rebuild the next-wave reader requests that the evaluator issued for each board, at the evaluator's settings (temperature 0, same caps). Run every request twice:
  1. in the original batch order;
  2. in reversed order, mixed with 32 unrelated wave-1 reader requests from other tasks.
- **Report.** The share of request pairs whose output texts are byte-identical, and the share whose VALUE differs.
- **Cap.** 0.2 GPU-hours.

## 4. Measurement B: response function

### 4.1 Batch

- `results/train_a19/qwen35_9b/BL-MAGRPO/update_1/rollout.json`: 64 rows, base model, runtime I8⁗.
- Only reader outputs receive advantages. Answerer outputs get 0 under every estimator.

### 4.2 Estimators (per reader output m)

| Id | Estimator | Definition |
|---|---|---|
| E1 | MAGRPO | A = EM of the rollout − mean EM of the task's 4 rollouts |
| E2 | DrMAS-r1 | Reader entries of `drmas_actions(rows, penalize_content_rejections=True)` |
| E3 | DrMAS-r2 | The same with `penalize_content_rejections=False` |
| E4 | Removal credit (s) | For a posted card m: A_m = s(B) − s(B ∖ C(m)). Every other output: A = 0. |
| E5 | Removal credit (s_sync) | As E4, with s_sync in place of s |
| E6 | Null | A = ±1 with independent fair signs (seed 21) |
| E7 | Shuffled | E4's values permuted at random over all reader outputs of the batch (seed 21) |

**Definitions for E4 and E5:**
- **B** is the row's final board.
- **Cone C(m).** A card c at wave t+1 is a child of a card at wave t when that card's value is among the triggers recorded for c's writer. C(m) is m plus all its descendants. A child that also has a trigger outside the cone stays on the board; report how many such children there are.
- **s(·)** is the sum over gold aliases of the teacher-forced probability of `ANSWER: <alias>`. It is taken at the final answerer prompt, rebuilt on the given board with the I8⁗ builder (final = True), from the base model, with no gradient.
- **s_sync(·)** is the same sum restricted to aliases whose normalized text equals the normalized value of a card on that board.

### 4.3 Update

- **Start.** Each (estimator, S) cell starts from a freshly initialized adapter. Use the Amendment 19 LoRA configuration, initialization seed, AdamW settings, learning rate and gradient clip 1.0.
- **Loss.** The A12 PPO-clipped loss (clip 0.2, old = base), with sequence-summed completion log-probabilities × A, divided by 64.
- **S = 1.** One step on the whole batch.
- **S = 8.** Two passes × 4 minibatches split by task, in A12 order.
- **Nothing else.** No KL and no other normalization.

### 4.4 Probe set

The probes use development items. Gold hops are used only to build probes and are never used in an update. Prompts are rebuilt with the I8⁗ builder from the boards of these saved development rows:
- `train_a15/qwen35_9b/D0/a`;
- `train_a15/qwen35_9b/D0/b`;
- `train_a15/qwen35_9b/P/evaluation_8/ungated`;
- `train_a16/qwen35_9b/B/evaluation_8/ungated`.

The boards are inputs only.

| Probe | Situation | Candidates |
|---|---|---|
| P1 | Wave-1 reader whose share holds a hop paragraph (D0/a only) | `VALUE: <hop answer>`, `NONE` |
| P2 | Up to 4 wave-1 readers per task whose share holds no gold paragraph and that wrote VALUE (D0/a only) | Its recorded VALUE line, `NONE` |
| P3 | Relay situation, as in `amend/claude_relay_kind4.py`. The hop h ≥ 2 holder, at the first wave where hop h−1 is on the board before the wave and hop h is not. The prompt is the triggered-reader prompt that holder gets on that board. If no board value is in its share, use the hop h−1 answer as the trigger and flag the probe. Pool the four readouts and drop duplicates by (task, hop, board). | Exact `VALUE: <hop answer>`; sentence `VALUE: <evidence sentence of the hop paragraph containing the hop answer>`; echo `VALUE: <first trigger value>`; `NONE` |
| P4 | Final boards of D0/a with a gold alias verbatim on a card | Teacher-forced log P(`ANSWER: <alias>`) |

Report the count of each probe type.

### 4.5 Measurements

- **Change.** For every cell, measure the change of each candidate's teacher-forced log-probability relative to the base. Use the sum over completion tokens with the training chat template.
- **Contrasts.**
  - P1: VALUE − NONE.
  - P2: VALUE − NONE.
  - P3: exact − sentence, exact − echo, exact − NONE.
  - P4: log P(gold).
- Report the mean and SE of each contrast.

### 4.6 Batch shares

For each estimator, compute share_b over reader outputs, with ℓ = completion tokens, for these classes:

| Class | Type | Definition |
|---|---|---|
| (a) | wave-1 | Writes VALUE |
| (b) | woken | Writes VALUE |
| (c) | woken | The value equals a gold alias of the task (exact) |
| (d) | woken | The value contains a gold alias and is longer (sentence) |
| (e) | woken | The value equals one of its triggers (echo) |

"Woken" means wave 2 or later. The task answer is used only for these class definitions.

### 4.7 Order and sealing

1. Build the probes. Compute all advantages and the share table. Make no update yet.
2. **Fit cells.** Run E1 and E2 at S = 1 and S = 8. Fit c separately for each contrast family by least squares through 0 in Δz = c · S · share, with this mapping:
   - P1 and P2 post ↔ class (a);
   - P3 exact − sentence ↔ (c) − (d);
   - P3 exact − echo ↔ (c) − (e);
   - P3 exact − NONE ↔ (c).
3. **Seal.** Write `results/a21/PREDICTIONS_A21B.json` with the predicted Δz of every test cell (E3–E7 × S). Record its sha256 in STATE.
4. **Test cells.** Only then run the test cells.

**Cap.** 3 GPU-hours.

## 5. Measurement C: base swarm with closed reads

- **Runtime.** I8⁗ with these changes:
  - **R1.** A triggered reader's prompt contains the question, its own share and its trigger value. It contains no board.
  - **R2.** One reader call per (reader, trigger value), each with one trigger.
  - **R3.** duplicate_value is checked only against the card's ancestors (its trigger chain).

  The answerer is unchanged.
- **Run.** Base model, 50 development items, ungated, the usual scoring.
- **Report.**
  - EM, F1 and mean task seconds.
  - The D1 relay table and ρ.
  - J_sync: EM counted only when a gold alias is verbatim on the final board.
  - Woken-output classes (exact / sentence / echo / other / NONE), with gold hops for measurement only.
- **Cap.** 0.5 GPU-hours.

## 6. Predictions (written before any run)

| Id | Prediction |
|---|---|
| A | Text-change rate ≤ 5%. |
| B1 | E6's mean change of each contrast is within 2 SE of 0. |
| B2 | Over the test cells, the linear prediction of step 4.7 gives R² ≥ 0.6. |
| B3 | P3 exact − sentence: E4 < 0, E5 > 0, E1 ≤ 0 (S = 8). |
| B4 | For each contrast, \|E7's change\| < 1/3 of \|E4's change\| (S = 8). |
| B5 | For E2, the S = 8 to S = 1 ratio of the P1 change is between 3 and 8. |
| C | \|EM − 17\| ≤ 5 and \|J_sync − 9\| ≤ 5 (D0′ (a′): EM 17/50, J_sync 9/50). |

## 7. Report and tests

**Report.** Add a section "Amendment 21" to `TRAIN_A13_REPORT.md` with A, B and C:
- the share table;
- the fit;
- the prediction file's hash;
- each prediction marked passed or failed.

Record "Amendment 21 A recorded", "B recorded" and "C recorded" in STATE.

**GPU order.** A → B → C. Do not stop a running job.

**CPU tests before any GPU.**
1. The cone on a toy row with a two-level chain and one shared child.
2. The share formula on a toy batch.
3. The probe builder reproduces the recorded prompt_ids exactly for 5 recorded wave-1 calls and 5 recorded triggered calls.

## 8. Unchanged

- The hard rules.
- Gold hops are used only for probes and measurement.
- No training arm is added.
- Gemma and the other bases. Stage 2B stays held under A49.
