# Amendment 05a: variance components of the swarm outcome (measurement only)

Date: 2026-11-26. Reference: `DERIVATION_v4.md` in the workspace root (Chinese; formulas are language-independent). This amendment asks for one measurement. It does not define OURS. The hold in A11 on everything specific to OURS stays until these numbers are reported and a later amendment arrives.

## Why

The derivation gives the size of every training-side choice (number of boards M, number of readouts K, whether a control variate pays) as a closed form in a few variance components and three engine times. The same numbers quantify how diluted the team outcome is as a per-post score, which the paper needs in any case.

## What to run

Untrained bases, inference only. Order: qwen35_9b T1 dev, qwen35_9b T2 dev, gemma4_12b T1 dev, gemma4_12b T2 dev. T4 only if the cap below leaves room.

Per (base, task): up to 200 development tasks (fixed seed, ids listed in the output). Structure I5 with the registered N, R and post cap for that (base, task), no roles.

Write rule for this measurement: every post enters the board independently with probability 1/2. Board order is random and independent of content. If a board exceeds the context cap, drop posts uniformly at random and count how often this happens.

Per task, two independent chains. Each chain:

1. Rounds 1 to R-1: one N-way sampling per round, one sampled write per round.
2. Round R: one N-way sampling. Then M = 16 inclusion vectors from a balanced design: take the 16 x 16 Sylvester Hadamard matrix, drop the all-ones column, assign N of the remaining 15 columns to the posts at random, map +1 to "on the board", and flip each column as a whole with probability 1/2. Log the seed. Every post is then on exactly 8 of the 16 boards. (Requires N <= 15.)
3. Each of the 16 boards: K = 4 readouts with the registered readout settings.

That is 2 x 16 x 4 = 128 outcomes per task. Use shared-prefix batching: the 16 boards share the prior board, the 4 readouts share their board.

Record per readout: task id, chain, board index, inclusion vector, post ids, correctness, token counts. Record wall time and batch size of each phase (each round, board prefill, readout decode).

Also, for each of the 16 boards, with the policy model itself and no judge: the log-likelihood of the gold answer under a direct-answer readout prompt (teacher-forced, one forward). Call it f_lik. Skip tasks whose gold answer is longer than 64 tokens and report how many were skipped.

Timing sweep, once per base: run the readout phase with 1, 16 and 64 concurrent readouts on boards of the registered length, and the board prefill with 1 and 16 boards. Reuse P-1 numbers where the same quantity is already measured.

## What to report (`VARCOMP_REPORT.md`, numbers from scripts at full precision, 95% bootstrap intervals over tasks)

1. p and sigma_Y^2 = p(1-p).
2. Nested variance components with levels task > chain > board > readout, each estimated without bias (subtract the lower level's contribution): between tasks; between chains within a task; nu_b = between boards within a chain; nu_o = between readouts within a board. Report them also restricted to tasks with 0 < task mean < 1, and the share of tasks at 0 and at 1.
3. Per-post contrast at the last round: Ahat_j = 0.5 x (mean of the 8 boards with post j - mean of the 8 boards without it). Its noise variance from the residuals. A' = variance of Ahat_j over posts minus the mean noise variance.
4. Reliability of the team outcome as a per-post score: A' / sigma_Y^2 (an upper proxy, since interactions with the other posts of the round are included).
5. Engine times: c_chain (one chain including one readout), c_board (marginal time of one more board), c_read (marginal time of one more readout), from the timing sweep.
6. The allocation of DERIVATION_v4 section 3, proposition 9, computed by the script with pi = 1/2 (so pi/(1-pi) = 1):
   M* = sqrt( nu_b x c_chain / (A' x c_board) ), K* = sqrt( nu_o x c_board / (nu_b x c_read) ),
   minPhi = ( sqrt(A' x c_chain) + sqrt(nu_b x c_board) + sqrt(nu_o x c_read) )^2,
   Gamma = (A' + sigma_Y^2) x c_chain / minPhi. Give intervals. If A' is not distinguishable from zero, say so and give the bound instead.
7. For f_lik: the share of the between-board variance of board means that a linear fit on f_lik explains, and the correlation between the per-post contrast computed from f_lik and Ahat_j.
8. Counts: boards cut by the context cap, unparsable readouts, tasks skipped.

## Limits

- Cap: 3 GPU-hours in total. Run it in the first free slot after the independent pilot parts; it must not delay a baseline job that is already running. If the cap is reached, report what is complete.
- No WAITING_APPROVAL before or after. Append the report link to STATE.md and continue with A13.
- Judge calls and rubric scores are not part of this amendment.
