# Amendment 07: OURS v2 (division-of-labour swarm), smoke only

Registered before any of these numbers exist. Background: `DERIVATION_v7.md` in the workspace root (theory, model-level modifications, design). This file is the specification; where the two differ, this file wins.

## 0. Scope

- The definition of OURS changes. Its structure becomes plan -> parts -> check -> merge, called I6 below. The author's definition: a swarm is different sub-agents handling different parts of one task.
- The I5 blackboard stays as a baseline structure. Every baseline arm, the running pilot, amendments 05a/05a2/06 and all caps are unchanged.
- The hold of A11 is lifted for the smoke in this file only. No stage 2 training of OURS before a later amendment.
- Cap: 8 GPU-hours for everything in this file, reported separately. It runs after the pilot row that is running when you read this and must not interrupt a running job. No WAITING_APPROVAL; questions go to QUESTIONS.md.

## 1. Structure I6

All roles use the same base model and, in training, one adapter.

1. **Plan.** Input: system text and the task. Output: a plan with K parts, K <= 8. Each part has an id, one instruction, and one to three acceptance questions that can be answered yes or no from the part's result alone. Use a strict, parseable format and reject and resample a plan that does not parse (at most two resamples, then fall back to a single part).
   On T1 the parts are given by the task: one part per evidence share, no plan call. Use two fixed acceptance questions for every T1 part: (a) "Does the card state a fact that comes from this evidence and is needed to answer the question?" (b) "Does the card name a specific entity, date or number?"
2. **Parts.** Shared prefix: system text, task, plan. Private suffix: the part's instruction (on T1 also its evidence share). Each part gets n attempts, n in {1, 2}; all K*n sequences are submitted as one batch. An attempt writes free reasoning and then a card between `<card>` and `</card>`. Card cap: 128 tokens on T1, 256 on T2 and T4. Generation stops at `</card>`. Total cap per attempt: the registered per-turn cap of the task.
3. **Check (probe).** For every attempt and every acceptance question j, send a continuation whose prompt is the attempt's full sequence (prefix, suffix, reasoning, card) followed by `\n[check] <question>\nAnswer (yes or no):`, with max_tokens 1 and the top 20 log-probabilities. Record `l_j = logsumexp(logp of yes variants) - logsumexp(logp of no variants)`; list the variants you count. The prompt must hit the prefix cache of the attempt; record cached prompt tokens to show it. Unfitted score: `s0 = sigmoid(mean_j l_j)`.
4. **Keep or redo.** For each part keep the attempt with the highest s0. If that s0 < 0.5, redo the part once with the same n and keep the best of all its attempts. One redo round at most in this smoke.
5. **Merge.** Prompt: system text, task, plan, the kept cards in part order. Output: the final answer in the registered format of the task.

Log per task, as JSON: plan text and parse status; for every attempt its part id, round, token counts (reasoning, card), sampling log-probability sum, the l_j, s0, kept flag; merge output; correctness Y from the registered scorer; wall-clock seconds and token counts per phase (plan, parts per round, check, merge); cached prompt tokens per call.

## 2. Model-level modifications

- **M1 shared-prefix attention (reference engine).** In a PyTorch reference engine built on transformers, for qwen35_9b and gemma4_12b, implement attention for a batch of b sequences that share a prefix of L_s tokens and have private parts of L_p tokens so that the prefix keys and values are read once per step: one matrix product of all b queries against the prefix keys, a per-sequence product against the private keys, and the two softmax parts merged through their normalisers, `out = (Z_s*Att_s + Z_p*Att_p)/(Z_s + Z_p)`. This is exact.
  Tests: (a) maximum absolute difference of next-token logits against the stock forward pass on 20 prefixes x 8 suffixes, in float32 on a truncated context if memory requires, and in bf16; (b) seconds per decode step for b in {1, 2, 4, 8, 16, 32, 64}, L_s in {2000, 8000}, L_p = 256, 128 generated tokens, three repeats, with M1 and with the stock attention in the same reference engine. Fit seconds per step on (1, b*L_p, b*L_s) and report the coefficients. If a cell does not fit in memory record the largest b that fits.
- **M2 probe against a judge call.** On the attempts of S2 (first 200 attempts per base and task): compare the probe l_j with the same question asked in a separate call whose prompt holds the task and the card only. Report sign agreement, Spearman correlation, and seconds per check for both.
- **M3 rubric head and critic (CPU, offline).** On the logs of S2 fit `s = sigmoid(w_0 + sum_j w_j * l_j)` with one weight per question slot per task family and one scalar m in (0, 1), by minimising `-[Y*log(h) + (1-Y)*log(1-h)]` with `h = m * prod_k s_k` over the kept attempts of a task. Report the weights, the Brier score of h against Y, the Brier score of the constant predictor, and a ten-bin reliability table. On T1, where the gold supporting facts say which share holds which hop, define a part as right when its card contains the gold bridge entity or answer of its hop (normalised string match) and report the area under the ROC curve of s0 and of the fitted s against that label, and the share of wrong parts with s >= 0.5.
- **M5, M6** are part of the protocol above (cards; stop at the end of the card). Slot reuse inside a round is not required in this smoke.
- **M7 copy-lookup drafting in the merge.** One cell on qwen35_9b x T1: the merge call with the engine's n-gram prompt-lookup speculation on and off, same seed. Report tokens per second and whether the outputs are identical. If the installed engine does not support it, write "not supported" and do not build it.
- M8 (re-using the parts' key-value states in the merge) is not in this smoke.

## 3. Smoke cells

- **S2 protocol.** qwen35_9b and gemma4_12b; T1 (50 development items), T2 (the AIME26 and HMMT26 smoke sets and 30 items of the ArXivMath development split), T4 (the registered smoke set); n = 1 and n = 2. Order: qwen35_9b x T1 x n=1 first, as the plumbing check.
- **Single-agent reference for speed.** For the same items, one sequence that is given the plan (or, on T1, all evidence shares) and asked to do the parts in order and then answer, with a token cap equal to K times the per-part cap plus the merge cap. Same engine settings.
- **S1, M2, M3, M7** as in section 2.
- **S4 advantage noise (CPU, offline).** With the fitted s and m: for a task with K required parts let `h = m * prod_k s_k`. For n = 2 let `own_k = s_(1) - s_(2)` (kept minus runner-up of part k). For n = 1 let `own_k = s_k - sbar`, sbar the mean fitted score of kept attempts over the same task family and part position. Let `I_k = m * prod_{j != k} sbar_j` with sbar_j the family mean kept score. Define `A_k = (Y - h) + c * I_k * own_k`. Report, per base and task: `E[(Y - Ybar)^2]`; `E[(Y - h)^2]`; the least-squares c that minimises the mean of `A_k^2` over kept attempts; the mean of `A_k^2` at c = 1 and at that c. These are scalar proxies; say so in the report.
- **S5 training.** OURS v2, two updates on qwen35_9b x T1, 32 tasks per update, n = 2. Policy loss: the registered clipped surrogate with advantage A (c = 1) on the tokens of every attempt (the first term for every attempt, the second term for the kept attempt only) and `A_merge = Y - h` on the merge tokens; token sums; one adapter. Head loss: the likelihood of M3. Checks: the log-probabilities recomputed in the training forward pass agree with those recorded at sampling time (report the maximum absolute difference per token); losses are finite; the adapter reloads and evaluates on 16 development tasks.

## 4. Report

`SMOKE_V2_REPORT.md` with, per base and task: items, accuracy, parse rates, the distribution of K, redo share, tokens and seconds per phase, tokens per second of the whole pipeline and of the single-agent reference, and

- the measured ratio of single-agent seconds to swarm seconds next to `K / (g*E[R] + sigma)`, where g is the measured ratio of seconds per decode step at width K*n to width 1, E[R] the mean number of part rounds, and sigma the plan, check and merge seconds divided by the seconds of one part round;
- for the same items, the pilot's I0, I0-think-long, I1 and I5 rows (accuracy, tokens, seconds), copied, not rerun;
- the tables of section 2 and of S4, S5.

Every number comes from a script output saved under `results/smoke_v2/`. No tuning on these items: prompts are written once and frozen; if a prompt has to change because nothing parses, say what changed and rerun the affected cell from the start.

## 5. Unchanged rules

Sandbox for generated code, the pinned MathArena checker, the gold exclusion list, seeds, no remote code other than the pinned exception, no new downloads of gated data, kill only by numeric process id, append-only shared files.
