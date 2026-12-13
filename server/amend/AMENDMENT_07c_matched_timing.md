# Amendment 07c: matched timing, and three CPU tables

Addendum to amendments 07, 07a and 07b. It adds measurements; no registered number is replaced. The accuracy rows of SMOKE_V2_REPORT.md stay as they are.

## 0. Why

In `ours_v2.rollout` the part rounds run one task at a time (B sequences on the engine), while the plan, check, merge and the one-agent reference are submitted for all tasks at once. The column "Time ratio" therefore divides a time measured with all tasks decoding together by a time measured mostly one task at a time. It is not the quantity of amendment 07 section 4. Keep the column, rename it "Time ratio (mixed batching)", and add the two matched measurements below.

## 1. Matched timing (GPU)

Cells: qwen35_9b x musique x B=16, qwen35_9b x AIME26 x B=16, gemma4_12b x musique x B=16. Same items, prompts, caps and seeds as the saved repeat 0. One repeat.

- **One task at a time.** Reference: each task's single sequence alone on the engine. Swarm: each task's plan, part rounds, checks and merge with nothing else on the engine. Report, per cell: median and mean seconds per task for both, their ratio, completion tokens per second for both, and seconds per phase.
- **Engine saturated.** Reference: all tasks submitted at once (this is the saved measurement; copy it, do not rerun). Swarm: every phase submitted for all tasks at once. Report tasks per hour for both and their ratio.
- Next to each ratio print `K / (g*E[R] + sigma)` with g, E[R] and sigma measured in the same mode.

Accuracy of these reruns is printed in the same table and labelled "timing rerun".

## 2. CPU tables from saved rollouts (no GPU)

1. **Where T1 loses.** From `results/smoke_v2/protocol/*/musique/b16/repeat0.json` with the labels of `qa_gold_labels`: for parts whose share holds a hop, the share right at the first attempt, at the kept attempt, and at any attempt; the share of right and of wrong attempts with unfitted s0 >= 0.5; the share right per round; EM of the merge and of the reference on tasks where every hop part kept a right card and on the other tasks.
2. **Why plans fall back.** For every plan call that did not parse (gemma4_12b: all T2 and T4 tasks; qwen35_9b: the fallback tasks), classify the saved plan text: cut at the cap, no part delimiter, missing acceptance questions, more parts than B, other. Counts per base and dataset. No rerun.
3. **Serial share.** Per cell: completion tokens of plan + merge divided by completion tokens of the reference, and merge tokens per task.

## 3. Caps

GPU: 1.5 GPU-hours for section 1, reported separately from amendment 07. The remaining allowance of amendment 07 (0.737 GPU-hours) is for the replay checks of A28. Section 1 runs after the Qwen and Gemma T5 smoke cells and must not interrupt a running job. No WAITING_APPROVAL; questions go to QUESTIONS.md.
