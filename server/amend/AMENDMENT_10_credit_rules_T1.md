# Amendment 10 — credit rules for the reader policy on T1 (replaces 09a)

Registered after the reports of amendments 09 and 07c section 1 and after the author's ruling on 09a. Amendment 09a stays on hold; none of its cells run. This amendment trains. Its arms are credit-assignment and update rules, each tied to a term of the estimator, with predictions written before any training run.

## 1. What the arms come from

One episode of structure I7 has many reader outputs and one team outcome Y. The policy gradient of reader output i uses a credit A_i. The useful part of that gradient grows with the squared correlation R² between A_i and the credit an oracle would give (the oracle knows whether output i added a needed fact to the board). Two results fix the arms.

1. Outcome-only credit has a ceiling. For a series team of K required parts, each right with probability p, and a final step right with probability m, the squared correlation between ANY function of Y and the correctness of one part is at most `odds(J) / odds(p)`, `J = m p^K` (exact enumeration, `check_v9.py`, maximum difference 2.8e-16). At K = 16, p = 0.75, m = 0.6 this is 0.002.
2. A local signal with a likelihood ratio raises the ceiling and does not decay with width (same script: 0.30 to 0.61 at K = 32 for the two signals tested).

Measured on the saved amendment 09 rollouts at B = 16 (`amend/AMENDMENT_10_credit_signals_v3.py`, CPU, hop annotation used as the oracle, all reader outputs that could still change the board):

| signal about "this output added a gold hop fact" | Qwen3.5-9B R² | Gemma-4-12B R² |
|---|---:|---:|
| team outcome Y | 0.004 | 0.021 |
| machine check passed (M) | 0.246 | 0.387 |
| chain use (U): posted, and its answer span is reused by a later card of another reader or by the final answer | 0.241 | 0.327 |
| Y, M and U fused, fitted on the hop annotation with the task left out (upper reference) | 0.343 | 0.480 |

The same rollouts show where facts are lost at B = 16: the owner of a gold paragraph wrote the fact in 61% (Qwen) and 50% (Gemma) of hops, and 38% and 37% reached the board. Readers without a gold paragraph wrote NONE in 13% (Qwen) and 81% (Gemma) of outputs. 27% and 40% of posted cards were gold facts.

## 2. Stage A — CPU, before any GPU use

On the saved amendment 09 rollouts of both bases at B = 16 (and B = 4 where saved), compute for every credit rule of section 3 its correlation with the oracle credit, with a 1,000-draw task bootstrap. The oracle is the indicator that the output added a gold hop fact, centred within the task. The hop annotation is used only for this measurement. No credit rule may read it.

Fit the outcome model of rule C3 on these rollouts without the hop annotation, with the task left out. Report the table in `CREDIT_REPORT.md`. Stage B runs whatever the table says; the table decides nothing by itself.

## 3. Stage B — training arms

Policy: one LoRA adapter shared by all readers. The answerer is frozen. Structure, prompts, caps, checks and seeds are those of amendment 09 at B = 16. Optimiser, rank, learning rate and clip are those of S5 after the A28 fix. Every arm uses the same rollout layout: each update draws 32 tasks from the registered T1 training pool and runs 4 rollouts per task; 8 updates per cell. If a cell would pass 30 GPU-minutes including its evaluations, cut updates for all cells of that base to the same smaller number and say so. The update-0 evaluation is run once per base and shared by its cells.

Credit of reader output i in rollout g of task x:

| arm | credit A_i | role |
|---|---|---|
| C0 | `Y_g − mean_g Y` (the group baseline over the 4 rollouts of the task) | comparison: outcome-only credit, as in group-baseline policy gradient |
| C1 | `M_i − mean M` over the task's outputs | comparison: the local check alone as reward |
| C2 | `(Y_g − mean_g Y) + (M_i − mean M)` | comparison: fixed-weight sum |
| C3 | `(Y_g − h(s_g)) + I · (s_i − mean s)` | ours |

For C3, `s_i = 1` if the output was posted and its span was reused (U), `0.5` if posted and not reused, `0` otherwise. `h(s_g)` is a logistic model of Y on the rollout's counts of posted and reused cards and the number of waves, fitted on the rollouts of earlier updates and of stage A, never on the hop annotation. `I` is the derivative of h with respect to the count of reused cards at the rollout's values. This is the success credit of DERIVATION_v8 section 5 with the machine check and chain use as the local score.

Update rule: all four arms with the clipped policy-gradient update of S5. Two further cells repeat C0 and C3 with weighted imitation of the sampled outputs, weights `exp(A_i / β)` clipped to [0, 20], β the standard deviation of A in the batch.

One-agent comparison: one cell per base trains the default one-agent prompt with `Y − mean_g Y` on the same tasks and rollout count.

Order: Qwen3.5-9B C3, C0, C1, C2, the two imitation cells, the one-agent cell; then Gemma-4-12B in the same order.

## 4. What every cell reports

At updates 0, 4 and 8 on development items 51 to 100: EM with its bootstrap interval, median seconds per task with one task at a time, share of gold hop facts written by their owner and on the board by hop position, NONE share of readers without a gold paragraph, share of posted cards that are gold facts, check failures by kind, and GPU-seconds spent. On the cell's own training rollouts: the correlation of its credit with the oracle credit. Report to `CREDIT_REPORT.md`.

## 5. Predictions, registered before the runs

- Q1. C0 moves the share of gold facts on the board by less than 0.05 in either direction on both bases.
- Q2. C1 raises the share of reader outputs that are posted and lowers the share of posted cards that are gold facts, because the check rewards form on every share.
- Q3. C3 has the largest rise of gold facts on the board among C0 to C3 on both bases, and its credit has the highest correlation with the oracle credit on its own rollouts.
- Q4. If C3 brings the on-board share up to the written share of section 1, the series model gives EM 0.30 (Qwen) and 0.29 (Gemma). These two numbers are model predictions, not results. EM above them requires the written share itself to rise.

A failed prediction is reported as failed.

## 6. One diagnostic cell without training

Qwen3.8-27B, structure I7 at B = 16 on development items 51 to 100, with the no-thinking and default one-agent rows, one task at a time. No long-thinking row. It answers one question: whether the card format and NONE failures of section 1 are specific to the 9B base. Use the Qwen3.8-27B weights already on the server. If they are not there, write a question; do not download. Run it after the Qwen3.5-9B cells. Cap 0.75 GPU-hours.

## 7. Limits

Cap 8 GPU-hours for stage B and 0.75 for section 6. Kill nothing that belongs to another project. Development items 101 to 200 stay untouched. If a rule is ambiguous, write a question and continue with the cells it does not affect.
