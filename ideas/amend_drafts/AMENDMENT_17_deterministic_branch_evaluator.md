# Amendment 17 — branch replay scored by a deterministic evaluator

Applies to qwen35_9b stage D (amendments 13 to 16). Everything not named here is unchanged.

## 1. Why

**Result of arm B.** B fixed the silence:
- The first-hop holder wrote NONE at wave 1 in 0/50 tasks at update 8 (P: 30/50).
- The first-hop fact was on the board after wave 1 in 31/50 (P: 5/50).
- The injected penultimate card raised last-hop posts by 0.389 at update 4 and by 0.250 at update 8.

EM nevertheless fell to 21/50 at update 8, at 1.478 s per task, because posting inflated:
- Posted cards per task rose to 6.88, against 4.42 for P and 5.14 for D0′ (b′).
- Between 785 and 872 outputs per update from update 3 onward started with `VALUE` and were rejected.
- Reader cap cuts rose to 4.6%.
- With the last hop on the board, the answerer was right in 16/24 (0.67), against 23/27 for P.

**Cause: the replay difference is mostly sampling noise.**
- When the unchanged factual branch of 8 P rollouts was replayed, the final answer differed in 3/8.
- Edited replays changed the final answer in 107 to 148 of 356 to 508 replays per update (0.26 to 0.31). This is no more than the unchanged rate.
- The mean wave-1 first-token advantage was at most 0.012 in magnitude in every update.

The replay re-samples every later reader and the answerer at temperature 0.7. Batch-dependent arithmetic also breaks seed reuse: 22 of 128 wave-1 outputs with matching seeds differed. Under this noise, the gradient detects only the large effect, the on-chain cards (positive). It misses the small cost of each off-chain card. The extra cards then add up and pull q_L down.

The estimator of amendment 16 is unbiased for any return R that is a function of the branch. Its variance comes from R. Taking R as a deterministic function of the board at the edited wave removes the sampling term. Each advantage is then the effect of the edit alone.

## 2. Changes

**E1 (evaluator).** For a rollout and a wave w, Eval(board) is computed as follows.
- Continue from wave w under I8⁗ with temperature 0 for every reader and for the answerer's ANSWER/MORE decision. Use the adapter that sampled the rollout.
- At the final answerer prompt, compute the teacher-forced probability of `ANSWER: <alias>` for each gold alias. Use the engine's prompt scoring path, and take the maximum over aliases.

**E2 (return).** In the advantages of amendment 16 §1, R(o), R(empty) and R(v′) are the Eval of the corresponding board at wave w.
- The factual Eval at wave w is computed once per rollout and wave, and shared by all edits at that wave.
- Rejected outputs leave the board unchanged, so their advantage stays 0.
- Forced samples, the prefix rule (A53), the reader loss, the normalization, the answerer training (A47), the seeds, the tasks and the injections are those of arm B.

**E3 (gate before training).**
- Evaluate the unchanged factual boards of the 8 ungated P update-8 development rollouts twice each, at every wave.
- If |ΔEval| > 0.01 in more than 5% of these pairs, stop before training and report.
- Also report, on these rollouts, the mean Eval difference of removing a posted card. Split it by readers holding a supporting paragraph and other readers (measurement only).

## 3. Runs, order, cap

1. **D4, arm E.** Starts from the base model (update 0), U = 8, runtime I8⁗. Evaluations at updates 4 and 8: ungated (temperature as before), plus the injection probe.
2. **Order.** The next GPU hold after the job that holds the lock now. Do not stop a running job. No further variance link starts before arm E.
3. **Cap.** 4 GPU-hours, evaluator calls included.

**CPU tests.**
- Eval uses temperature 0 and the prompt scoring path.
- The factual Eval is shared within a wave.
- A rejected output issues no evaluation.
- The maximum over aliases matches a direct computation on a toy prompt.

## 4. Predictions

Gold hops are used for measurement only.

- **H-1.** At E update 8, posted cards per task are at most 5.2.
- **H-2.** At E update 8, the answerer is right in at least 0.80 of the tasks with the last hop on the board.
- **H-3.** The first-hop holder writes NONE at wave 1 in at most 12/50 tasks at updates 4 and 8.
- **H-4.** E at update 8 scores above 25/50 EM and takes at most 1.64 s per task. Report the paired 95% CIs against D0′ (b′), P u8 and B u8.
- **Project targets**, reported as met or not met: EM at least 0.69, and mean task seconds at most 1.64.

## 5. Report

Add a section "Amendment 17" to `TRAIN_A13_REPORT.md` with:

- The gate result.
- E rows in the D1 table format, with the relay breakdown and the injection probe.
- Per update:
  - evaluator calls and GPU seconds;
  - the distribution of advantages (mean, SD, share exactly 0);
  - the mean first-token advantage at wave 1 for supporting and other readers;
  - the NONE share at wave 1;
  - rejected VALUE starts;
  - the answerer statistics of A47.
- H-1 to H-4 as passed or failed.

When arm E finishes, record "Amendment 17 qwen35_9b E update 8 recorded" in STATE.

## 6. Unchanged

- The runtime I8⁗, development items, one-agent references and evaluation scoring.
- The answerer training of A47.
- Gemma and all other bases.
- The hard rules. After the first frame, no gold information enters the runtime. The training signal is the task answer, scored as a probability instead of a sampled EM. Gold hops are used for measurement only.
