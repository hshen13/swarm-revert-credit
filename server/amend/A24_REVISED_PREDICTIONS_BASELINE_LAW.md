# A24 revised predictions — the baseline law (sealed before reading any BL-SHARP credit, class or evaluation number)

Written after BL-CCPO closed (11:03Z). Its prediction results:
- **Passed:** U1–U4 and F1.
- **Failed:** F5, holder-exact credit positive in 6 of 8 updates.

The registered predictions in AMENDMENT_24 §3 are unchanged. This file adds predictions from a corrected law. They are checked with read-only CPU scripts in amend/ on the saved advantages and rollouts.

## 1. What CCPO showed (`claude_a24_groups.py`, `claude_a24_nonzero.py`, `claude_holder_rate.py`)

**Where the credit comes from.**
- A group is one (task, reader slot) pair across the 4 rollouts of a task.
- Pure groups, where every output is holder-exact, contributed exactly 0.0000 to the holder-exact sum in all 8 updates.
- All of the class sum came from 10–14 mixed groups per update.

**Update 8.**
- 14 of 16 tasks had the same EM in all 4 rollouts.
- All 54 holder-exact outputs got credit 0, so the sum was 0.

**Holder-exact rate in training rollouts, paired by update.** The same tasks are used in every arm at each update. Over updates 2–7:

| Arm | Mean rate | Positive updates | P(L1) at u8 |
|---|---|---|---|
| S | 0.556 | 8/8 | 25 |
| CCPO | 0.439 | 6/8 | 16 |
| MAGRPO-8 | 0.335 | 5/8 | 14 |

## 2. Law

Take one reader decision with context s. Its output class c has rate p under π. Let Q_x = E[R | s, output in x].

- **Policy baseline.** The credit is A = R − b with E[b] = E_π[Q]. This covers group-mean centering, leave-one-out among same-context alternatives, replacement draws and an unbiased critic.
  - The expected class credit per decision is p(1 − p)(Q_c − Q_¬c).
  - It vanishes at p = 0 and p = 1.
  - Its sign is the contrast between c and the policy's *other* outputs at the same decision. Under the lenient answerer, a sentence carrying the hop scores about like the exact value (aliasing), so the contrast is small.
- **Null baseline.** This is S: A = Q̂(a) − Q̂(∅), where ∅ is the board without this card and its cone.
  - The expected class credit is p(Q_c − Q_∅).
  - It is linear in p and does not vanish as p → 1.
  - Its sign is the sign of "this card versus no card". Q̂(∅) does not depend on the sampled output, so the gradient stays unbiased.
- **Outcome-constant groups.** With 0/1 outcomes and K = 4, a task-centered rule gives 0 to every output of a task whose reward does not vary.
- **Std normalization.** When the main outcome terms are constant inside a group, (r − mean)/std rescales whatever small term still varies to unit size. That term then becomes the whole signal for the group.
- **Biased learned baseline.** A critic that has not learned task difficulty acts partly like no centering. Credit then follows cross-sectional co-occurrence with success: holder-exact is +0.23 to +0.30 more likely in EM = 1 rollouts. The sign flips when the critic lags a drop in batch difficulty.

## 3. Predictions (each arm at its own 8 updates; signs from the saved per-output advantages, A24 report's class definition)

| Id | Arm | Prediction | From |
|---|---|---|---|
| V1 | BL-SHARP | Holder-exact credit positive in ≥ 7 of 8 updates | Process term (posted-card share). Std normalization makes it full size in the many outcome-constant groups, where it favors exact over NONE and over unlocated values. |
| V2 | BL-SHARP | ≥ 50% of the absolute holder-exact credit comes from (task, slot) groups whose outcome and removal terms are constant | Same |
| V3 | BL-LEAD-8 | Holder-exact credit negative in ≤ 1 of 8 updates | The judge gate zeroes a reader's team advantage when its label has the opposite sign. Exact cards labelled +1 receive only non-negative credit. |
| V4 | BL-MAPPO | Holder-exact credit positive in ≥ 6 of 8 updates | Critic baseline that does not track task difficulty (co-occurrence) |
| V5 | BL-MAPPO | In ≥ 5 of the 7 updates u2–u8, the mean advantage over all wave-1 outputs has the sign of (batch EM − previous batch EM) | Critic lag |
| V6 | BL-MaxRL, BL-DrMAS-r2 | Mean training holder-exact rate over u2–u7 ≤ 0.44 (CCPO 0.439; point 0.34, as MAGRPO-8) | Task-centered broadcast EM. Signal only in the 2–6 tasks per update whose EM varies. |
| V7 | All eight remaining swarm arms | Training holder-exact rate below S's in the same update in ≥ 5 of the 6 updates u2–u7 | Every remaining arm uses a policy baseline; only S uses the null baseline. |
| V8 | BL-SHARP | Mean training holder-exact rate over u2–u7 in [0.44, 0.556) | Dense process push above CCPO, but no null baseline and no sync |

Not predicted:
- COSAC's credit signs: its ridge-model features were not derived.
- ATGRPO-8 and C3-8: the corrected law gives about 6–7 positive updates for both, which straddles the registered thresholds. Their registered F5 parts stand as written.

## 4. Measurement note (not a prediction)

- **Engine speed drifts within an engine's lifetime.**
  - Each decode step gets slower over training updates: CCPO training rose from 119 to 194 ms over u1–u5, fell to 79 ms in the new engine at u6, then rose again.
  - Evaluation shows the same drift. Wave-1 prompts are identical across arms, yet wave-1 time to first token was 361–446 ms for D0′, S, MAGRPO-8 and CCPO u4, against 695 ms for CCPO u8 and 836 ms for SHARP u4.
- **Consequence.** Mean task seconds across checkpoints measured at different engine ages are not comparable at the 2× level.
- **Request (ANSWERS A68).** Re-time every final checkpoint in one session with a fresh engine per checkpoint.
