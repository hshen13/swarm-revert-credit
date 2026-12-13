# Amendment 09: OURS v3 (waves with a board), smoke on T1 only

Registered before any of these numbers exist. Background: `DERIVATION_v8.md` in the workspace root. This file is the specification; where the two differ, this file wins.

## 0. Why and scope

Smoke v2 (structure I6) was slower than one agent and not more accurate. The saved rollouts show where: a part that holds a later hop cannot see the result of the earlier hop (kept card right at the first hop 0.68 and 0.86 for qwen35_9b and gemma4_12b, at a middle hop 0.38 and 0.57); the probe does not separate right from wrong well enough to gain from repeated attempts; the merge call loses answers that are on the cards; a blind redo round and the checks double the time.

- The structure of OURS becomes I7 below. I6 stays in the reports as a row. Nothing registered for the baselines changes.
- This smoke is T1 only, without training. T2, T4, T5 and training of I7 come in a later amendment if section 5 passes.
- The author's targets, for orientation: twice the accuracy and five times the speed of one agent, both read off the one-agent curve of section 3.
- Cap: 3 GPU-hours, reported separately. No WAITING_APPROVAL; questions go to QUESTIONS.md.
- GPU order from now: the replay checks of A28; this amendment; amendment 07c section 1; pilot part 11. Do not start further T5 cells (section 6).

## 1. Structure I7 on T1

All roles use the same base model.

1. **Parts.** The task's evidence paragraphs are partitioned into B shares with `policy_evidence(B)`; one reader per share, so the number of parts equals the width B. The reference rows of section 3 see all evidence, as before. If a task has fewer than B non-empty shares, the free slots stay empty.
2. **Board.** An ordered list of posted cards, empty at the start. It only grows by appending.
3. **Wave.** In wave w every reader gets: system text, the question, its own share, the board as it stands, and the instruction to report a fact from its share that is needed to answer the question given what is on the board, or to say there is nothing new. Choose the prompt order that keeps the largest part of each reader's prompt cached across waves, and report cached prompt tokens.
   Output format, at most 64 tokens in total, no free reasoning before it:
   `ANSWER: <short span>` newline `QUOTE: "<one sentence copied from the share>"`, or the single word `NONE`.
4. **Check, run by the machine, no model call.** A card is posted when (a) its QUOTE, after the normalisation of `qa_normalize`, is a substring of the reader's share, (b) its ANSWER span occurs in the QUOTE, and (c) the same normalised ANSWER and QUOTE are not already on the board. `NONE` and cards that fail are not posted. Record which condition failed.
5. **Answerer.** From wave 2 on, the batch of the wave also holds one answerer sequence. It reads the question and the board as it stood at the start of the wave and writes either `ANSWER: <shortest answer span>` or `MORE`, at most 32 tokens. If it answers, the task ends when that sequence ends and the readers of the wave are cancelled (if the engine cannot cancel, let them finish, do not use their cards, and time the task up to the end of the answerer sequence; say which was done).
6. **Stop.** At most 4 waves of readers. If no answer has been given, one last answerer sequence must answer (`MORE` is not offered). The final answer is scored with the registered T1 scorer.

There is no plan call, no probe, no separate merge call and no redo round in I7 on T1.

Log per task: per wave the cards written, the check outcome of each, the board, the answerer output; per sequence prompt tokens, cached prompt tokens, completion tokens, start and end time.

## 2. Cells

Development items of T1 in the registered order, items 51 to 100 (the 50 after those used in amendment 07). Prompts are written once and frozen before the first run; no tuning on these items.

- qwen35_9b: B = 2, 4, 8, 16.
- gemma4_12b: B = 4 and 16.

Timing: one task at a time, nothing else on the engine. One pass over the 50 items per cell.

## 3. Comparison rows (same items, "reference: one agent")

Three operating points of one agent with all evidence:

- (a) no thinking: the prompt and settings of pilot row I0;
- (b) default: the reference prompt of amendment 07, same cap;
- (c) long thinking: the prompt and settings of pilot row I0-think-long.

Accuracy on all 50 items (may be run with all tasks submitted at once). Seconds per task one at a time: all 50 items for (a) and (b), the first 20 items for (c).

## 4. Report (`SMOKE_V3_REPORT.md`)

Per cell:

1. EM and F1 of I7, and of the three reference rows, with paired differences against (b).
2. With the labels of `qa_gold_labels` adapted to B shares: the share of first-hop, middle-hop and last-hop facts that were posted on the board by the end, and the wave in which they were posted. Next to it the smoke v2 values (kept card right by hop position; compute them from the saved rollouts).
3. EM on tasks where every hop fact is on the board, and on the other tasks.
4. Waves of readers used; share of tasks ended by the answerer before wave 4; EM of those.
5. Cards written, posted, and rejected by each check condition; share of `NONE`.
6. Seconds per task (median and mean), completion tokens on the critical path (sum over waves of the longest sequence, plus the answerer), prompt tokens read and cached.
7. Two readings against the one-agent curve through (a), (b), (c), using linear interpolation between the measured points:
   - at equal accuracy: seconds of one agent at the EM of I7, divided by the seconds of I7;
   - at equal time: EM of I7 divided by the EM of one agent at the seconds of I7.
   If I7 lies outside the range of the curve, say so and give the ratio to the nearest point.
8. Predicted seconds per task from `sum over waves of (longest sequence in the wave) * (W + kappa * live context of the wave) + prompt tokens read * prefill seconds per token`, with W, kappa and the prefill rate fitted on the per-sequence timings of this run; print the fitted constants.
9. Time credit (CPU, from the logs). For each reader or answerer sequence i of a wave: `dT_i = kappa * sum_{t=1..len_i} (c_i + t) + W * max(0, len_i - longest other sequence of the wave)`, with c_i its prompt tokens. Report the share of sequences whose second term is zero, and the correlation between dT_i and the completion tokens of the sequence.

Every number comes from a script output saved under `results/smoke_v3/`.

## 5. Pass criteria (fixed now)

For each base, at B = 16:

- P1: the share of middle-hop and last-hop facts on the board is at least 0.15 above the smoke v2 share of kept cards right at those positions.
- P2: EM of I7 is not below the EM of reference (b) on the same items.
- P3: median seconds per task of I7 is not above that of reference (b).

Report pass or fail for each. Do not rerun a failed cell with changed prompts; write what failed.

## 6. T5

The qwen35_9b T5 cell of amendment 08 ended at its time limit. Report in SMOKE_V2_REPORT.md what it reached, with ids and counts only: queries completed for I0-tool and for I6, seconds per query, tool calls, tokens read and written per query, and what was saved. Do not start the gemma4_12b T5 cell or any further T5 cell; T5 returns in a later amendment with I7.

## 7. Unchanged rules

Seeds, no remote code other than the pinned exception, no new downloads, kill only by numeric process id, append-only shared files, the data rules of amendment 08.
