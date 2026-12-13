# Amendment 35 — one-agent references with a 4,096-token output cap, with predictions

Inference only. Applies to the one-agent references of A25 E1 (Qwen3.5-9B, MuSiQue), A33 X3 (Qwen3.5-9B, HotpotQA) and A33 X4 (Qwen3.8-27B, MuSiQue). Predictions are written before any run. Gold hops label outputs only; they never enter the runtime.

## 1. Why

The one-agent references write at most `no_thinking_cap` = 512 tokens (direct answer) and `default_cap` = 1,024 tokens (default thinking). A call that reaches the cap usually stops before its final answer and scores 0. Shares of held-out questions whose call reached the cap, from the saved rows:

| Reference | Run | H300 cut share | H300 EM | s / question |
|---|---|---|---|---|
| 9B MuSiQue direct | A25 E1 checkpoint_05 | 0.007 | 0.323 | 0.40 |
| 9B MuSiQue default thinking | A25 E1 checkpoint_06 | 0.223 | 0.447 | 5.43 |
| 9B HotpotQA direct | A33 X3 | 0.000 | 0.517 | 0.35 |
| 9B HotpotQA default thinking | A33 X3 | 0.047 | 0.577 | 4.04 |
| 27B MuSiQue direct | A33 X4 | 0.363 | 0.450 | 11.83 |
| 27B MuSiQue default thinking | A33 X4 | 0.357 | 0.473 | 23.59 |

The paper compares the trained swarm with default thinking in accuracy and time. With a fifth to a third of the reference answers cut off, that comparison favours the swarm. The author ruled to rerun the references with a larger cap.

## 2. Experiment

**One change.** `no_thinking_cap` and `default_cap` become 4,096 for both bases and both benchmarks. Everything else is exactly as in the saved runs: prompts, thinking mode, temperature, request seeds, engine settings, sequential timing, item order and splits. Long thinking (8,192) is not rerun.

**CPU check before any GPU work.** For every item, render the new request and the saved request. They must be identical except for the maximum-token field. Save the check and its result under `results/a35/`.

**Rows, in this order.** Each on dev50 and H300, with a fresh engine per row and the order inside each block drawn with seed 20261207 and recorded.

| Block | Base | Benchmark | Rows |
|---|---|---|---|
| 1 | qwen35_9b | MuSiQue | direct-4096, default-4096, S u8 (timing anchor) |
| 2 | qwen35_9b | HotpotQA | direct-4096, default-4096, S u8 X3 (timing anchor) |
| 3 | qwen38 | MuSiQue | direct-4096, default-4096, S u8 X4 (timing anchor) |

- **Timing anchors.** S is rerun in the same session only so that its seconds per question and the references' come from one session. EM comparisons use the registered S evaluations (A25 E1, A33 X3, A33 X4); report the anchor's EM next to them as a check.
- **Cap.** 10 GPU-hours in total. A block that the cap stops is reported with the rows it finished.

**Statistics.** For each reference row on H300: EM, F1, cut share, unparsable share, mean completion tokens, seconds per question. Paired 95% bootstrap intervals of S minus the reference (10,000 resamples of questions, seed 20261207, percentile method). Also report, on the questions whose saved 1,024-token or 512-token call was cut, EM under the new cap.

## 3. Predictions

Judgment, not derived. EM on H300 unless stated.

| Id | Prediction |
|---|---|
| V1 | 9B MuSiQue default-4096: EM in [0.47, 0.57]; cut share ≤ 0.05 |
| V2 | 9B MuSiQue S u8 (0.413) minus default-4096: in [−0.16, −0.04], with the interval's upper end below 0 |
| V3 | 9B MuSiQue default-4096 takes ≥ 7.1 s per question (1.3 × 5.43), and the S anchor takes ≤ 0.20 of its time |
| V4 | 9B MuSiQue direct-4096: EM within ±0.02 of 0.323 |
| V5 | 9B MuSiQue: on the 67 questions cut at 1,024 tokens, default-4096 EM ≥ 0.30 |
| V6 | 9B HotpotQA default-4096: EM in [0.56, 0.62]; direct-4096 within ±0.01 of 0.517 |
| V7 | 27B MuSiQue direct-4096: EM in [0.52, 0.66]; cut share ≤ 0.10 |
| V8 | 27B MuSiQue default-4096: EM in [0.53, 0.67]; cut share ≤ 0.10 |
| V9 | 27B MuSiQue S u8 (0.483) minus default-4096: ≤ −0.05, with the interval's upper end below 0 |

## 4. Report

- **TRAIN_A13_REPORT.md**, section "Amendment 35": block 1. **GRID_REPORT.md**, section "Amendment 35": blocks 2 and 3. Mark V1–V9 met, missed or n/a with their numbers.
- **Files.** Per-question rows, block timing files and the CPU check under `results/a35/`.
- **STATE.** Record "Amendment 35 block <n> recorded" after each block and "Amendment 35 closed" at the end.

## 5. Unchanged

- **Order.** H2 finishes as running. A35 runs after H2 closes and before A28. A28 then runs as registered.
- **Process.**
  - Do not stop a running job.
  - If the detached chain would advance from H2 into A28 on its own, hold it at that boundary through the chain's own stop file, run A35, then relaunch A28.
  - If a row conflicts with an existing card, write a question in QUESTIONS.md and continue with the other rows.
- **Unchanged rulings.** The A29 §5 gate, A75 (E5b unrun) and the A49 Stage 2B hold.
