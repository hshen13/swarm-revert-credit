# Amendment 10a — difference credit on the answerer's log-likelihood (adds arm C4 to amendment 10)

Registered after stage A of amendment 10. Amendment 10 is unchanged and runs as registered.

## 1. Why

Stage A (`CREDIT_REPORT.md`): the credit of arm C3 has correlation 0.013 (Qwen) and 0.001 (Gemma) with the oracle at B = 16; the machine check alone (C1) has 0.490 and 0.607. In C3 the residual `Y − h(s)` is the same for every output of a rollout and carries the variance, and the importance fitted from outcomes is small. Prediction Q3 of amendment 10 is therefore expected to fail; it stays registered and is reported as it comes out.

The machine check cannot tell a needed fact from a verbatim distractor: 27% (Qwen) and 40% (Gemma) of posted cards are gold facts. The team outcome cannot either: for a hard AND of K parts, even the exact change of the success probability when one part is removed has squared correlation `odds(p^K) / odds(p)` with that part's correctness, the same ceiling as the outcome itself (`check_v10.py`).

Two changes follow.

1. Replace the sampled outcome Y by the frozen answerer's log-likelihood of the gold final answer given the board, `l(B) = log P_answerer("ANSWER: a*" | question, B)`. It is a deterministic function of the board, so the answerer's sampling noise is gone. A product of per-part terms is a sum in the log domain, so removing one card changes `l` by that card's own term whether or not the other parts are in place.
2. Credit a posted card i by the difference `D_i = l(B) − l(B without i)`. For one wave, `l(B without i)` does not depend on output i, so `D_i` is a difference reward with a null action and is an unbiased policy-gradient credit for `E[l(B)]`. An output that posts nothing has `D_i = 0`.

Across waves a card can matter only through a later card. For a card j posted in a later wave by another reader, let `e_ij = log P_reader(text_j | share_j, board before j) − log P_reader(text_j | share_j, that board without i)` and `n_ij = clip(1 − exp(−e_ij), 0, 1)`, the probability that j would not have been written without i. The credit is the backward recursion `C_i = D_i + sum_j n_ij · C_j` over later cards j, last wave first.

`a*` is the task's gold final answer, the same label Y uses. The hop annotation is used only to measure, never in a credit.

## 2. Stage A2 — measurement on saved rollouts (GPU scoring only, no generation, no training)

On the saved amendment 09 rollouts at B = 16, both bases, with the registered prompts and the frozen base model:

- `l(B)` for the final board, `l` for the empty board, and `l(B without i)` for every posted card i; `e_ij` for every pair of a posted card i and a card j posted in a later wave by another reader.
- Report per base: the correlation of `D_i` and of `C_i` (zero for outputs that posted nothing) with the oracle of stage A, task-centred, with the same bootstrap; among posted cards, the AUC of `D_i` and `C_i` for gold fact against other cards, next to the AUC of Y and of chain use U; the share of posted non-gold cards with `D_i < 0`; and the additivity gap `l(B) − l(empty) − sum_i D_i` (mean and mean absolute value).
- Add the rows to `CREDIT_REPORT.md`. Cap 0.5 GPU-hours.

## 3. Arm C4 (training), gated by stage A2

Credit of reader output i: `C_i − mean C` over the task's outputs. Everything else as in section 3 of amendment 10 (clipped policy-gradient update, same rollout layout, same evaluations and reports, plus GPU-seconds spent on scoring).

Run the C4 cell of a base only if its stage A2 correlation of `C_i` with the oracle is above that of C1 on that base at B = 16. If the gate fails, report the numbers and do not run the cell. Cap 1 GPU-hour for the two cells, on top of the cap of amendment 10.

Order on each base: C1, C0, C4 (if the gate passes), C2, C3, then the remaining cells of amendment 10. This replaces the order in section 3 of amendment 10; nothing else there changes.

## 4. Predictions, registered before the measurement

- R1. Among posted cards, `C_i` separates gold facts from other cards better than Y and better than U on both bases (higher AUC).
- R2. The task-centred correlation of `C_i` with the oracle is above that of C1 (0.490 Qwen, 0.607 Gemma).
- R3. If the gate passes, C4 raises the share of posted cards that are gold facts, where C1 lowers it (Q2 of amendment 10).

A failed prediction is reported as failed.
