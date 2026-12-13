# Amendment 07a: ten concurrent sub-agents, and training in every smoke

Addendum to amendments 07 and 08, registered before any number of either exists. Where it differs from them, this file wins. Reason: the author's setting is ten agents running concurrently and trained with RL; amendment 07 capped the plan at eight parts and amendment 08 had no training.

## 1. Width is ten

- In structure I6 every part round runs exactly B = 10 attempt sequences as one batch. This replaces "n in {1, 2}" in amendment 07 and "n = 1" in amendment 08.
- The plan may have up to 10 parts (K <= 10; this replaces K <= 8).
- Slot assignment, round 1: one attempt per part; the remaining 10 - K slots go to the parts in plan order, cycling, one extra attempt at a time. On T1, K is the number of evidence shares and the same rule applies.
- Redo round: the parts whose best unfitted score is below 0.5 share all 10 slots equally (remaining slots in plan order). If no part is below 0.5 there is no redo round.
- Keep, check and merge are as in amendment 07. Log the slot assignment per round.
- The cells "n = 1" and "n = 2" of amendment 07 are replaced by one cell "B = 10". Width 4 and width 16 are ablations for stage 2 and are not run now.

## 2. What the single-agent rows are for

The single-agent reference of amendment 07 section 3 and the row I0-tool of amendment 08 are comparison rows. They give the denominator of the speed ratio and the accuracy of one agent on the same items. They are not a configuration of OURS. Name them "reference: one agent" in every table.

## 3. Training in every smoke

- Cell S5 of amendment 07 (two updates of OURS v2 on qwen35_9b x T1) runs with B = 10.
- Add the same cell on T2 (16 tasks per update, from the ArXivMath training split), on T4 (16 tasks per update, from the registered training split) and on T5 (16 tasks per update, from the T5 train list of amendment 08). Two updates each, qwen35_9b only. Same checks: recomputed log-probabilities against those recorded at sampling time, finite losses, adapter reload and evaluation on 16 development tasks.
- On T5 the tool results are part of the context and carry no gradient; the log-probabilities of the sub-agents' own tokens (reasoning, tool calls, card) are recomputed with the recorded tool results in place.
- Advantage on plan tokens (T2, T4, T5): `A_plan = Y - Vbar`, with Vbar the mean outcome of the other tasks in the update batch. The rest is as in amendment 07.

## 4. Caps

Amendment 07: 11 GPU-hours (was 8). Amendment 08: 4 GPU-hours (was 3). Order and all other rules unchanged.
