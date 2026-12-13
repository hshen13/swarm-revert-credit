# A24 sealed predictions, set W: the within-rollout credit law (Claude, 2026-12-02 ~19:50Z)

Written before any BL-COSAC, BL-C3-8, BL-ATGRPO-8 or BL-LEAD-8 training or evaluation file was read. BL-COSAC took
the GPU at 19:29:38Z; none of its files have been opened. Read-only after writing; sha256 recorded below.

## Law

For the wave-1 holders' choice between writing their hop's exact span and any other output, the policy-gradient step
on the exact class at a fixed context is driven by the credit of the exact output relative to the other outputs of
the same context. A credit that is broadcast to every reader output of a rollout gives the exact output and the
sentence output of that rollout the same value, so its exact-versus-rest contrast lives only between rollouts, where
it is mixed with the outcome noise of every other output (Proposition 2) and, with one rollout per task, with task
difficulty. Such a credit should not move the exact share. Only the within-rollout part should.

Statistic (amend/claude_contrast.py, run from code/ on the arm folder):
- r_within(u) = mean over exact wave-1 holder outputs of (credit minus the mean credit of the holder outputs of the
  same rollout), divided by the RMS credit over all reader outputs of the update.
- R_within = mean of r_within(u) over updates 1..last-1.
- change = mean exact share over updates 2..last-1 minus the exact share at update 1 (exact share as in
  claude_holder_rate.py).

Retro fit on the seven finished arms (amend/claude_contrast_retro_20261202.txt):

| arm | R pooled | R_within | change |
|---|---|---|---|
| S (ours) | +1.009 | +0.376 | +0.216 |
| CCPO | +0.179 | +0.087 | +0.099 |
| SHARP | +0.134 | +0.056 | +0.100 |
| MAGRPO-8 | +0.103 | 0.000 | -0.005 |
| MaxRL | +0.087 | 0.000 | +0.017 |
| DrMAS-r2 | +0.072 | -0.001 | -0.045 |
| MAPPO | +0.331 | 0.000 | -0.021 |

Spearman with change: pooled R 0.571 (MAPPO is the outlier), R_within 0.927 (scipy.stats.spearmanr; R_within values
with absolute value below 0.005 are set to 0 and tied, here and when scoring W3). Broadcast arms spread around zero
with SD about 0.026; change/R_within is 0.57 to 1.79 for the three non-broadcast arms.

## Predictions

| Id | Arm | Prediction |
|---|---|---|
| W1 | BL-ATGRPO-8 (readers get the broadcast team score plus a 0.20 format term) | abs(R_within) <= 0.02 and change in [-0.06, +0.04] |
| W2 | BL-COSAC | change in [0.5 R_within - 0.05, 2 R_within + 0.05] |
| W2 | BL-C3-8 | change in [0.5 R_within - 0.05, 2 R_within + 0.05] |
| W2 | BL-LEAD-8 | change in [0.5 R_within - 0.05, 2 R_within + 0.05] |
| W3 | all eleven arms | Spearman(R_within, change) >= Spearman(pooled R, change) |

Scoring: claude_contrast.py output for each arm once its eighth update (or its last update under the cap) is saved.
An arm that stops before update 3 is not scored.
