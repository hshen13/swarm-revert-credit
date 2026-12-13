# Amendment 30 — Maximum thinking on OAI-Math: long thinking against the swarm, with predictions

Author ruling, 2026-12-08: on these problems long thinking and the swarm matter, so let both think as much as the hardware allows. This adds a thinking-budget grid to Amendment 29 §4. Written before any OAI-Math item exists or is run.

## 1. Quantities

- **Total.** All tokens generated for an item, thinking included. This is the compute.
- **Depth.** The largest number of tokens generated in sequence along any chain of calls. A swarm round counts once, at its longest post. This is the wall-clock proxy.
- **Wall seconds per item.** Measured.

Every row reports accuracy against all three.

## 2. Arms

Thinking is on in every arm. Answers are parsed and compared by the pinned MathArena checker.

| Arm | What it is | Depth cap | Total cap |
|---|---|---:|---:|
| LT-32k / LT-128k / LT-240k | One agent, one sample, thinking cap 32,768 / 131,072 / 245,760 | as cap | as cap |
| VOTE-16×32k | 16 independent LT-32k samples; majority answer over parsable answers by MathArena equivalence, ties to the earliest sample | 32,768 | 524,288 |
| SW-16×4×8k | I5 blackboard, N = 16, R = 4 | ≈ 45k | ≈ 600k |
| SW-16×4×32k | As SW-16×4×8k, with each post's thinking cap 32,768 and the aggregator's thinking cap 32,768 | ≈ 168k | ≈ 2.2M |

**SW-16×4×8k details.**
- Each post: thinking cap 8,192, then a visible post capped at 1,024 tokens.
- The board holds visible posts only; thinking stays private.
- Each round's 16 posts are generated in parallel from the same board.
- After round 4, an aggregator call reads the board, thinks with cap 8,192, and answers.

**Matching.**
- VOTE-16×32k and SW-16×4×8k have nearly equal totals. They differ in whether the agents talk through the board.
- LT-240k has the larger depth and about half their total.

## 3. Runs, in order

| Part | Base | Items | Arms | GPU-hour cap |
|---|---|---|---|---:|
| G1 | qwen35_9b | training | LT-32k, LT-128k, LT-240k, VOTE-16×32k, SW-16×4×8k | 12 |
| G2 | qwen35_9b | training | SW-16×4×32k | 10 |
| G3 | qwen38 | training | LT-32k, SW-16×4×8k, then LT-128k if its fit smoke shows it fits | 12 |
| G4 | qwen35_9b | validation | LT at the best training cap (ties to the smallest), VOTE-16×32k, SW-16×4 at the better per-post cap on training (ties to 8k) | 36 |

- **Engine.** max_model_len 262,144 (both bases' native length). Report concurrency and KV usage.
- **Cap limits.** After the first block of each part, write the projected hours. If a part would pass its cap, run its arms in the listed order and stop at a complete arm.
- **Logging.** Save every call's thinking and visible text, token counts and timing. Report thinking tokens used per arm (mean, median, share that hit the cap).
- **A29 §4.** The I0, I0-think and untrained default-I5 rows still run. LT-32k here replaces I0-think-long there.

## 4. Predictions (judgment, written before any item exists)

| Id | Prediction | Basis |
|---|---|---|
| C1 | qwen35_9b on training items: every arm ≤ 0.10, including SW-16×4×32k (points: LT-240k 0.04, VOTE-16×32k 0.04, SW-16×4×8k 0.04, SW-16×4×32k 0.06) | A29 O2 |
| C2 | qwen38 on training items: LT-32k ≤ 0.12 (point 0.05); SW-16×4×8k ≤ 0.12 (point 0.05) | A29 O3 |
| C3 | LT-240k on qwen35_9b: mean thinking tokens 40k–150k (point 90k); share hitting the cap 0.10–0.50 (point 0.25) | The 8,192 cap cut every ArXivMath answer |
| C4 | Wall seconds per item: SW-16×4×8k ≤ 0.70 × LT-240k on the same items (point 0.50) | Depth ≈ 45k against C3's ≈ 90k, with 16 concurrent streams slowing each one |
| C5 | SW-16×4×8k minus VOTE-16×32k on training items within ±0.04 | Both near the floor |

## 5. Order and relation

- **GPU order after 2026-12-09T16Z.** This replaces A76's order:
  1. G1, with the A29 §4 rows for qwen35_9b;
  2. G2;
  3. the A27 qwen38 fit smoke;
  4. G3, with the A29 §4 rows for qwen38;
  5. G4, with the A29 validation rows;
  6. A28 T0–T3.
- **Reports.** Write each part to `OAI_MATH_REPORT.md`, with C1–C5 marked passed or failed. Record "Amendment 30 <part> recorded" in STATE.
- **Gate.** A29 §5's training gate uses the best long-thinking arm here.
- **Unchanged.** Hard rules; A49; do not stop a running job; write a question for any conflict and continue with the other parts.
