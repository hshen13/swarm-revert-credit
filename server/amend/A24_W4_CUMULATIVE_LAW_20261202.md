# A24 sealed predictions, set W4-W6: the cumulative within-rollout law (Claude, 2026-12-02 23:45Z)

Written before any BL-C3-8, BL-ATGRPO-8 or BL-LEAD-8 training or evaluation file was read. BL-C3-8 took the GPU at
23:30:17Z; none of its files have been opened. Read-only after writing; sha256 recorded below. Set W
(A24_W_WITHIN_ROLLOUT_LAW_20261202.md) stays as sealed and is scored as written.

## Why a second form

BL-COSAC stopped at the compute cap after three updates. Under set W its change is the share at update 2 minus the
share at update 1, which reflects one update, while the W2 range was calibrated on the mean over updates 2-7. The law
itself is per update: Adam moves the exact class's log-odds at each update in proportion to that update's r_within.
Summed over updates:

    logit(share_k) - logit(share_1) = c * C_k,   C_k = r_within(1) + ... + r_within(k-1).

Retro fit through the origin on the seven finished arms plus COSAC (amend/claude_cumlaw.py): c = 0.64. Own c: S 0.59,
COSAC 0.56, CCPO 0.97, SHARP 2.07. Mean residual over k = 2..K with c = 0.64: S -0.04, MAGRPO-8 -0.03, CCPO +0.16,
SHARP +0.29, MaxRL +0.07, DrMAS-r2 -0.21, MAPPO -0.10, COSAC -0.02 (K = 4, using the update-4 rollout).

## Predictions

Statistic: amend/claude_cumlaw.py, run from code/ on the arm folder, with K = min(7, the largest k whose rollout is
saved and whose earlier r_within are all available). An arm with K < 3 is not scored.

| Id | Arm | Prediction |
|---|---|---|
| W4 | BL-C3-8 | mean residual in [-0.25, +0.25] |
| W4 | BL-ATGRPO-8 | mean residual in [-0.25, +0.25] |
| W4 | BL-LEAD-8 | mean residual in [-0.25, +0.25] |
| W5 | BL-C3-8 | R_within (claude_contrast.py SUMMARY) >= +0.03 and C_K > 0 |
| W6 | each of the three arms with C_K >= 0.2 | own c in [0.32, 1.28] |

Retro rates of the same tests: W4 7 of 8 arms; W6 3 of 4 arms with C_K >= 0.2 (SHARP fails).
