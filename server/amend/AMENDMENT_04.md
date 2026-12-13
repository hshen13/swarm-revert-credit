**Amendment 04: finish the smoke and run the baselines (registered before any baseline training run exists).** The author asked on 2026-11-26 to run the baselines and the smoke now. The definition of OURS is still open and will come as amendment 05; everything here is independent of it.

**1. Smoke.** Finish every cell that does not depend on OURS (A08, A11). Cells of OURS stay "held". When the independent cells are done, finalise `SMOKE_REPORT.md` with the S-G table (measured generation and training rates per base, peak memory, GPU-h used).

**2. Pilot parts that are lifted from hold** (qwen35_9b first, then gemma4_12b):
- P-1 (seed scores, post caps U, vote sizes m, evidence placement) and the engine-ablation rows of P-2, as already allowed.
- The learning-rate choice of P-4: R2 on qwen35_9b x T1 with {1e-5, 2e-5, 5e-5}, 200 training episodes each, chosen by development accuracy, then fixed for every arm, base and task. Ties go to the smaller rate.
- P-5 for the baselines R1 to R8 (cost of each on one GPU), as defined in amendment 01 point 3, without OURS.

**3. Baseline training runs (stage 2B).**
- Arms: R1, R2 (also the rule of Avalon-M1), R3, R4, R5, R7, R8. R6 only if the cap below allows it after the others.
- Base and tasks, in this order: qwen35_9b on T1, then T2, then T4. A (base, task) cell runs only if its seed score passed the 0.20 to 0.80 rule in P-1. Then gemma4_12b on the same tasks. The three large bases wait for a later amendment.
- Seed 0 for every cell first. Seeds 1 and 2 on qwen35_9b only, after all seed-0 cells of both small bases are done.
- **Equal GPU time is the budget.** T_run = the measured GPU time R2 needs for 800 training episodes on that (base, task) in P-5, rounded up to the next half hour, at most 3 h. Every arm trains for T_run on that cell. Counted time: GPU seconds inside the lock spent on generation, judge calls, reruns or continuations, and updates. Model loading and evaluation are not counted and are reported separately. A run is split into chain links of at most 2 h; a link resumes from the saved adapter and optimiser state.
- Evaluation of every run: development set (200 problems) at 0, 25, 50, 75 and 100% of T_run; test set (500 problems; plus HiddenBench for T1-trained runs and AIME26 and HMMT26 for T2-trained runs) once, at 100%. Each arm is evaluated in its own structure with its own final readout. Save the adapter at each evaluation point and log the number of training episodes and trained posts reached, so the equal-episode comparison can be read from the same runs.
- Untrained rows on the same test sets, once per base and task: I0, I0-think, I0-think-long, I1, I1-tok, I2, I3, I4, I5, I5-nc, and on T1 also I0-share.
- Report per run: test accuracy with a 95% cluster-bootstrap interval over problems (EM and F1 on T1), the development curve against counted GPU seconds, the cost breakdown, cut and unparsable shares. No comparison with OURS is made yet.
- The "out of reach" subset of each test set is fixed now from the untrained I1-tok samples and saved in `plan/` before any trained model is scored.
- Cap: 60 GPU-h for stage 2B seed 0 on the two small bases together, including evaluation. If the estimate from P-5 times 1.2 exceeds it, drop R6 first, then T4 on gemma4_12b, and say so.

**4. Reporting.** `PILOT_REPORT.md` now covers P-1, P-2 (engine rows), the learning-rate choice and P-5 for baselines. `BASELINE_REPORT.md` holds the stage 2B tables and is updated when a (base, task) cell completes. Do not stop at `WAITING_APPROVAL` between these stages; stop there only when all of this amendment is done or the cap is reached.
