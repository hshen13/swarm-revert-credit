# Revised-theory predictions for Amendment 22 arm S, update 8 (written before the S update-8 evaluation exists)

Written by Claude at the time stamped in `.SEALED_AT`, while S update 8 was still training (results/train_a22/qwen35_9b/S
contained evaluation_4 and update_1..update_7 only). These are additional to, and do not replace, the registered T1–T7.

## Revised theory used

1. **Indifference / spillover law.** Under λ = 0 the objective is indifferent to whether a non-holder posts a card, and removal credit gives NONE and every unposted output (duplicate-blocked echo) exactly zero credit. Such decisions move only through parameter sharing with credited decisions. Under S the credited mass is dominated by holders writing the exact hop at wave 1: summed credit +7, +20, +36, +21 at updates 1, 3, 5, 6, against −3.4 to +2.3 for all wave-1 non-holder cards together. So every reader is pulled toward VALUE.
   - **Evidence so far:** in the S training rollouts, wave-1 non-holder NONE went 307 → 29 → 4 → 0 outputs at updates 1, 3, 5, 6. Woken non-holder echo went 35 → 120 → 114 → 118 → 172, with no credit, because echo is never posted.
2. **Distraction law.** The answerer's accuracy with the last hop on the board falls with k, the number of non-hop cards on the final board: q_L = σ(2.228 − 0.193 k), slope s.e. 0.059. This was fitted on 159 last-hop items pooled from 12 development readouts (D0′, A19 baselines, A22 u4/u8). Script `amend/claude_ql_vs_board.py`.
3. **Accuracy identity.** EM = P(L)·E[q_L(k)] + (1 − P(L))·q_¬L.

## Predictions for S at update 8 (50 development items, ungated)

| Id | Quantity | Prediction | Reason |
|---|---|---|---|
| R1 | Posted cards per task | 10–14 (point 11) | Spillover keeps raising non-holder posting; training cards/rollout were 5.1, 9.8, 9.5, 10.9 at u1, u3, u5, u7 |
| R2 | Wave-1 non-holder outputs that are NONE | ≤ 0.03 | Spillover |
| R3 | Woken non-holder outputs that are echo | ≥ 0.50 | Spillover: VALUE is forced and the trigger is the only span |
| R4 | q_L (EM among items with the last hop on the final board) | 0.50–0.75 (point 0.62) | Distraction law at k ≈ 9 |
| R5 | P(L) (last hop on the final board) | 0.42–0.62 (point 0.52) | Wave-1 direct posting carries the gain |
| R6 | EM | 17–25 (point 20); not above u4's 22 by more than 3 | Identity: 0.52·0.62 + 0.48·0.17 |
| R7 | Mean task seconds | 1.4–1.9 | More cards, so more waves |
| R8 | Relay fill ρ | 0.10–0.30 | Relay credit is tiny: 3–13 relay-exact outputs per update |

The registered T1 (0.30–0.60 exact) and T5 (21–30, point 25) are now expected to miss on the low side. T1 would miss because echo absorbs the exact span, and T5 because distraction offsets the P(L) gain.
