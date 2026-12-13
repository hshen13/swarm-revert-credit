# Amendment 05a2: additions to the variance-components measurement (measurement only)

Date: 2026-11-27. Addendum to `AMENDMENT_05a.md`. Registered before any 05a data exists. If 05a collection has already started when this is read, apply it from the next (base, task) cell and mark each cell with the amendment it followed.

The derivation has been extended (`DERIVATION_v5.md`, to be copied to the workspace root; every formula needed here is written out below). The extension shows that the best training design depends on whether the run-time write rule is random or keeps every post, and that the comparison between the two can be computed from the same boards if the 16 boards cover every subset of the posts. It also gives an unbiased score for posts of earlier rounds that needs one scoring forward per post. The additions below measure the constants these two results need. Everything in 05a stays as registered unless stated here.

## 1. Column choice (replaces the random column assignment when N <= 4)

When N <= 4, assign the posts to N independent columns of the 16 x 16 Sylvester Hadamard matrix (no column is the product of others; for N = 4 use the four generator columns). With N = 4 the 16 boards are then the full factorial: every subset of the four posts appears exactly once, including the board with all four posts and the four boards with exactly one post removed. Keep the random whole-column flips and log them. When N > 4 nothing changes.

## 2. A third chain per task

Add one chain per task, `chain_type = keep_all`: rounds 1 to R-1 run as plain I5 (every post is written, as in the baseline structure). Round R is the same 16-board, 4-readout block as in 05a. The two 05a chains are `chain_type = half`. Record the chain type on every row.

## 3. Scores on intermediate boards (scoring forwards only, no generation)

For every chain and every round r < R: compute f_lik (same definition as in 05a: gold-answer log-likelihood under the direct-answer readout prompt, policy model, one teacher-forced forward, skip gold answers longer than 64 tokens) on
- the board after round r, and
- each board obtained from it by changing one post of round r: remove one written post, or (on half chains) add one unwritten post. That is N boards per round.

Record round index, post id, whether the post was written, and the two f_lik values.

## 4. Additions to `VARCOMP_REPORT.md`

All from scripts, full precision, 95% bootstrap intervals over tasks, per (base, task) and per chain type where it applies.

a. Outcome by write rule. Mean correctness of: keep_all chains on the all-posts board (this is plain I5); half chains averaged over the 16 boards; and, within keep_all chains, the average over the 16 boards (keep-all in earlier rounds, probability 1/2 in the last).

b. Leave-one-out contrast under keep-all (N = 4 cells). On each chain, D_j = mean of the 4 readouts on the all-posts board - mean of the 4 readouts on the board without post j. Report its variance over posts minus its noise variance (from the readout residuals). Call it A_det. Report it for both chain types. Next to it the 05a quantity for the half rule (A' = variance of 0.5 x in/out contrast, net of noise), and the correlation over posts between D_j and the 05a contrast Ahat_j.

c. Walsh coefficients of the 16 cell means per chain (N = 4): w_T = (1/16) x sum over boards of chi_T(board) x cell mean, chi_T = product over posts in T of (+1 if on the board, -1 if not). Report the mean square of the 4 first-order and of the 6 second-order coefficients, each minus its noise term ((1/256) x sum of cell variances / 4).

d. Allocation for a keep-all rule, next to item 6 of 05a:
   K_tot* = sqrt( nu_o x (sqrt(N)+1)^2 x (c_chain + N x c_board) / (A_det x c_read) ), split sqrt(N) : 1 between the all-posts board and each one-removed board;
   minPhi_det = ( sqrt(A_det x (c_chain + N x c_board)) + (sqrt(N)+1) x sqrt(nu_o x c_read) )^2;
   signal per variance-time: A_det / minPhi_det, next to A' / minPhi from 05a, and next to A_det / ((A_det + sigma_Y^2) x c_chain) for the team outcome. Here nu_o is the readout variance on keep_all chains.

e. Earlier rounds. For each r < R and each chain type: the share of Var(chain mean outcome) explained by a monotone fit on f_lik(board after round r); the variance over posts of the contrast f_lik(board) - f_lik(board with the post changed), on the probability scale after that fit; and the mean of that contrast for written posts.

f. Check of f_lik at the last round: correlation over posts between the f_lik contrast (all-posts board against one-removed board) and D_j.

## 5. Limits

- The cap for 05a and 05a2 together is 4.5 GPU-hours. If it binds, lower the number of tasks per cell equally for all chain types. Never drop a chain type.
- Shared sampling seeds across boards are not part of this amendment. Readouts keep independent seeds as in 05a.
- Same scheduling rule as 05a: first free slot after the independent pilot parts, never ahead of a running baseline job, no WAITING_APPROVAL.
- The A11 hold on everything specific to OURS stays.
