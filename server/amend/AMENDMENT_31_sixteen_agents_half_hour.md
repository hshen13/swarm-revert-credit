# Amendment 31 — Sixteen agents thinking half an hour per problem on OAI-Math, with predictions

Author ruling, 2026-12-08: on each problem the swarm is 16 agents that think for half an hour. This replaces the grid of Amendment 30, none of which has run. Written before any OAI-Math item exists or is run.

## 1. Arms (qwen35_9b, thinking on, pinned MathArena checker)

| Arm | What it is |
|---|---|
| SW-16×30min | I5 blackboard, N = 16, R = 4. Each round every agent reads the board, thinks with cap c, then writes a visible post capped at 1,024 tokens. The 16 posts of a round are generated in parallel. The board holds visible posts only. After round 4 an aggregator reads the board, thinks with cap 8,192 and answers. |
| VOTE-16×30min | 16 independent single agents, each with thinking cap 4c + 4,096. Majority answer over parsable answers by MathArena equivalence, ties to the earliest sample. Same agents, same per-agent tokens, no board. |
| LT-30min | One agent, one sample, thinking cap L. |
| LT-32k | One agent, thinking cap 32,768. This is the cheap reference. |

## 2. Calibration (done once, before the first scored item; the caps are then fixed)

- **c.** Run round 1 of SW on the first training item, which is not scored with these caps. Measure the median per-stream decode rate v₁₆ over the 16 streams. Set c = 1,024 · ⌊(1,800 s − t_agg) · v₁₆ / (4 · 1,024)⌋ − 1,024, where t_agg = 8,192 / v₁₆. Then rerun that item with the fixed caps.
- **L.** Measure the single-stream decode rate v₁ on the same engine. Set L = min(245,760, 1,024 · ⌊1,800 · v₁ / 1,024⌋).
- **Engine.** max_model_len 262,144. Record c, L, v₁₆ and v₁ in `OAI_MATH_REPORT.md` before the scored runs.

## 3. Runs

- **Concurrency.** SW and VOTE run one problem at a time, since 16 long streams fill the KV cache. LT runs several problems at once.
- **H1 · Training items.** All four arms on every training item. Cap 60 GPU-hours. If the projection after the first 5 items passes the cap, finish SW and both LT arms on every training item, and run VOTE on as many items as fit, in order.
- **H2 · Validation items, rolling.**
  - Run in seeded order (seed 20261208), in blocks of 10.
  - Each block runs SW-16×30min, LT-30min and LT-32k. VOTE-16×30min runs on the first 50 validation items only.
  - After every block, update `OAI_MATH_REPORT.md` with cumulative accuracy and 95% CIs.
  - H2 continues until every validation item is done or the author stops it. There is no other cap.
- **Report.**
  - For every arm: accuracy on all items and on Verified items; wall minutes per item; total tokens; depth; thinking tokens used; share of calls that hit a cap.
  - For SW: how often the final answer first appears on the board in each round.
- **qwen38.** It is not run under this amendment. Sixteen streams of half an hour do not fit on one A800 beside its 54 GB of weights. Its A27 fit smoke still runs.

## 4. Predictions (judgment, written before any item exists)

| Id | Prediction | Basis |
|---|---|---|
| D1 | c is between 12,288 and 32,768 (point 20,480); SW wall time per item 25–40 minutes (point 31) | 86 tok/s single-stream; 16 streams at long context share bandwidth |
| D2 | Training items: SW-16×30min ≤ 0.12 (point 0.05); VOTE-16×30min ≤ 0.10 (point 0.04); LT-30min ≤ 0.08 (point 0.03); LT-32k ≤ 0.06 (point 0.02) | A29 O2: research problems at the model's floor |
| D3 | Validation: SW-16×30min minus LT-30min between −0.02 and +0.06 (point +0.02) | Sixteen times the tokens at equal wall time, near the floor |
| D4 | SW-16×30min minus VOTE-16×30min on the items where both run: between −0.04 and +0.05 (point +0.01) | Equal tokens; the board helps only when an agent finds a usable step |

## 5. Order

- **GPU after 2026-12-09T16Z:**
  1. A29 §4's cheap rows on qwen35_9b (I0, I0-think, default I5);
  2. calibration;
  3. H1;
  4. the A27 qwen38 fit smoke;
  5. H2.

  A28 T0–T3 wait until the author stops H2 or it ends.
- **Gate.** A29 §5's training gate uses the best of LT-30min, VOTE-16×30min and SW-16×30min on training items.
- **STATE.** Record "Amendment 31 <part> recorded".
- **Unchanged.** Hard rules; A49; do not stop a running job; write a question for any conflict and continue with the other parts.
