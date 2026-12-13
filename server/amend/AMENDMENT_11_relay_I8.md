# Amendment 11 — structure I8 (keyed relay with short cards) on T1: measurement, replay, training of the derived update

Registered before any of these numbers exist. Background: `DERIVATION_v12.pdf` in the workspace root (chapters 21–23 and 13). This file is the specification; where the two differ, this file wins. Amendments 10 and 10a stay as registered; their held cells stay held.

## 0. Why and scope

A35 found that I7 is not a relay: the last-hop fact is posted blind in wave 1, EM depends on that one card, and a later reader almost never writes after reading an earlier card. In I7 the only target that matters can be built from the gold answer, so nothing there needs reinforcement learning. The derivation gives three consequences.

1. The credit problem appears only once a later reader writes after reading an earlier card. If later readers and the answerer see only fields the machine has checked, the value of an output depends only on what it posted, and its policy gradient needs no share of any other agent's outcome (derivation thm:relay).
2. Time. A wave of I7 costs 1.5–1.6 s; 88–90% of the characters of a card are the copied quote; runs that use all four waves take 64% of the time and are almost all wrong. A relay adds one wave per hop, so the wave must become cheap first.
3. The update of derivation alg:update (role posterior credit, construction for the last role, chain verification, a calibrated critic that is also the runtime posting gate, injection of verified earlier cards) is the method to train.

This amendment is T1 only. T2, T4 and T5 follow later.

Caps: stage A 3 GPU-hours, stage A6 1.5, stage B 1, stage C 12 (Qwen3.5-9B) and 8 (Gemma-4-12B). No WAITING_APPROVAL; questions go to QUESTIONS.md and work continues on what they do not affect.

## 1. Structure I8

All roles use the same base model. What is unchanged from I7 (amendment 09) stays as it was.

1. **Parts.** As in I7: `policy_evidence(K)` gives K shares, one reader per share. Inside its share every sentence is numbered: split each paragraph's text with `re.split(r"(?<=[.!?])\s+", text)`, number the sentences from 1 across the share, and show each paragraph as its title followed by `[n] sentence` lines.
2. **Card.** One line, at most 32 tokens: `KEY: <span> | VALUE: <span> | S: <n>`, or the single word `NONE`. KEY is what the fact is about (an entity of the question, or a VALUE already on the board); VALUE is the new entity; S is the number of the sentence of the reader's own share that states it. No free text before or after.
3. **Check, by the machine, no model call.** A card is posted when (a) it parses; (b) sentence S exists in the reader's share; (c) the normalised VALUE (`qa_normalize`) is a substring of sentence S; (d) the normalised KEY is a substring of the paragraph that contains sentence S (title or text); (e) the same normalised (KEY, VALUE) is not on the board; (f) this reader has not posted the same normalised VALUE before. Record which condition failed. Record two further facts about every card without using them in the check: whether KEY matches a span of the question, and whether KEY matches a VALUE already on the board (and whose).
4. **Display.** The board shows, for each posted card in posting order: `[r] KEY → VALUE: "<sentence S verbatim from the share>"`, where r is the reader index. Nothing else a reader wrote is shown to anyone. This is what makes later outputs depend on a card only through its checked fields.
5. **Wave.** Wave w gives every reader: system text, the question, its numbered share, the board, then the instruction: report one fact from your share that is needed to answer the question given the board (its KEY should be an entity of the question or a VALUE on the board), or NONE. Keep the I7 prompt order (share before board, instruction last), so a reader's prompt in wave w+1 extends its prompt in wave w. Use the smallest prefix-cache block size the engine allows for each model and report it.
6. **Answerer.** As in I7, from wave 2 on, one answerer sequence in the batch of the wave reads the question and the board (display form) as it stood at the start of the wave and writes `ANSWER: <shortest span>` or `MORE`, at most 16 tokens.
7. **Stop.** The run ends when the answerer answers; or after a wave that posts no new card, in which case one answerer sequence must answer; or after 4 reader waves, as in I7. Outputs of a wave cancelled by an answer are logged and marked unused, as in I7.

Log per task: per wave the outputs, check results, the extra card facts of 1.3, the board, the answerer output; per sequence prompt tokens, cached prompt tokens, completion tokens, first-token and last-token times.

## 2. Stage A — generation only, no training (cap 3 GPU-hours)

Prompts are written once and frozen before the first run of A1. No tuning on development items.

- **A1.** I8 on development items 51 to 100 for qwen35_9b and gemma4_12b, K = 16 and K = 4. One task at a time on the engine. The one-agent rows (a) no thinking, (b) default, (c) long thinking are already saved for these items; reuse them.
- **A2. Slots.** K = 16 slots as 4 shares × 4 attempts: `policy_evidence(4)`, each share given to 4 readers with distinct seeds, everything else as A1. Both bases.
- **A3. Injection probe, measurement only.** For each development item with at least 2 hops: a run of I8 at K = 16 whose board at the start of wave 1 holds one card for the hop before the last, built from the hop annotation (KEY = that hop's own key, VALUE = its answer, sentence = the sentence of its supporting paragraph that contains the answer; if none, skip the item), shown in display form. This is the only place the hop annotation enters a prompt. It is a measurement of how readers behave in the guided state; it never enters training, credit or any method row.
- **A4. Cost of a wrong card, answerer only.** On the boards of A1 (K = 16 and K = 4) at the moment the answerer answered, for every task whose last-hop card is on the board: add one card at a random position, taken from a posted card of another run of the same task (other width or A2) that carries no hop fact, and ask the answerer again with the same seed. Report EM with and without the added card, per base.
- **A5. Training-pool rollouts.** I8 at K = 16 on 128 tasks of the registered T1 training pool (the first 128 in the registered order that stage C will not use first; say which), one rollout each, both bases. These seed the critic of stage C and feed stage B.

Report `SMOKE_V4_REPORT.md`, every number from a script output under `results/smoke_v4/`:

1. EM and F1 per cell, with paired differences against one-agent (b) and against I7 at the same K.
2. Last-hop fact on the board (by the end and in wave 1), EM given it is on the board, EM given it is not.
3. By hop position: share written by the owner, share posted, by wave; check failures by condition; NONE share of readers without a gold paragraph.
4. Guided writes: outputs of the owner of hop h written when the card of hop h−1 was on the board, and the share of them posted right; next to it the same share for blind writes. In A3, the same for the last-hop owner with the injected card.
5. Chain verification with keys: a posted card is verified when its VALUE matches the gold answer or an alias, or when its VALUE matches (normalised containment) the KEY of a verified card of another reader. Report coverage and precision against the hop annotation, by hop position, and separately when the last-hop card is and is not on the board.
6. Time per task (mean and median, one task at a time): first wave before first token, first-wave decoding, later waves, answerer calls; waves per task; tokens written per task (used, unused, answerer); cached share of prompt tokens. The two readings against the one-agent curve of amendment 09 section 4.7.
7. A2 against A1 at K = 16: last-hop fact posted in wave 1, by the end, EM.
8. A4: EM with and without the added card, the difference with its paired bootstrap interval.

Predictions, registered now (a failed prediction is reported as failed):

- **S1.** Of the last-hop owner's outputs that contain the last-hop fact, the posted share is at least 0.80 on both bases at K = 16 (I7: 0.30/0.58 for Qwen in wave 1). Source: the check of I8 has no quote to copy, the failure mode of 1,158 of 2,059 Qwen I7 outputs.
- **S2.** Mean seconds per task at K = 16 is at most 2.5 s for qwen35_9b (I7: 4.43 s). Source: derivation chapter 23 arithmetic; 2.5 s leaves margin above it.
- **S3.** EM of I8 at K = 16 is at least that of I7 at K = 16 on both bases (11/50 and 12/50).
- **S4.** With keys, among earlier-hop cards that carry their fact, the verified share when the last-hop card is on the board is at least 0.50 on both bases (I7: 3/12 and 6/16).
- **S5.** In A3, the last-hop owner posts the last-hop fact in wave 1 more often than in A1 (paired by item). Empirical hypothesis; no theorem gives its direction.

## 2b. Stage A6 — the other three bases (cap 1.5 GPU-hours)

After A1–A5: I8 at K = 16 on development items 51 to 100 for gemma4_26b, qwen38 and gemma4_31b, with the one-agent rows (a) and (b) where they are not yet saved for these items. Use the weights already on the server; if a model is missing, write a question and skip it. Report in the same file.

## 3. Stage B — replay only, no weight change (cap 1 GPU-hour)

On the saved batch `results/credit_v3/qwen35_9b/C1/update_1` (4,064 reader outputs and their C1 coefficients):

- **B1. Prefix-tree replay.** Implement replay that computes each shared prefix once: either a packed tree with per-branch reuse of keys and values, or one prefix forward whose keys and values are detached with gradient hooks, suffix micro-batches, and one delayed prefix backward (PrefixFlow, arXiv 2606.01143). Dropout off in both. Compare with the existing padded replay on the same outputs and coefficients: cosine of the two LoRA gradients (must be at least 0.999), loss difference, seconds, peak memory. Group by task (all 4 rollouts of a task in one tree) and report the tokens computed.
- **B2. V/A.** From one replay pass, the per-rollout and per-task LoRA gradients (a fixed Gaussian projection to 4,096 dimensions is fine; give the seed). Estimate A = trace of the covariance of the task means across tasks and V = mean within-task trace, with a task bootstrap. Report V/A and the implied G* of derivation prop:G (i) for c0/c1 = 0.74.
- **B3. Adapter on output positions only.** Report whether the installed vLLM can sample from an adapter that is active only on generated tokens (activated LoRA, arXiv 2504.12397) for qwen35_9b. If it can, measure the replay of B1 with the prompt keys and values under the base weights (no gradient) and the adapter on output tokens. If it cannot, say so; nothing trains with it in this amendment.

Report `REPLAY_REPORT.md`.

## 4. Stage C — training on I8 (caps: qwen35_9b 12 GPU-hours, gemma4_12b 8)

Runs after stage A and B1. Gate: at least 90% of reader outputs in A1 parse as a card or NONE on that base; otherwise write a question and do not train that base.

**Common.** One LoRA shared by all readers; the answerer is frozen. Optimiser, rank, learning rate and clip as in S5 after the A28 fix. Use the B1 replay if it passed, otherwise the existing one, the same for every cell of a base. Training tasks from the registered T1 training pool. Every update uses 64 rollouts at K = 16. Every cell of a base runs the same number of updates, 16 if the cap allows; otherwise cut all cells of the base to the same smaller number and say so. Evaluate at updates 0 (once per base, shared), 8 and 16 on development items 51 to 100 with the report items of section 2 (1–6), plus GPU-seconds spent. One gradient step per update; no reuse of a batch.

**Arms, qwen35_9b** (order: O, GT, MX, MC, SF, 1A):

| arm | rollouts per update | credit / update | what it is |
|---|---|---|---|
| O | 64 tasks × 1 | the update of section 5 | ours |
| GT | 16 tasks × 4 | `Y_g − mean_g Y` to every reader output of rollout g | team outcome with a group mean baseline (MAGRPO, Dr. GRPO) |
| MX | 16 tasks × 4 | `G · Y_g / k_x` (0 if k_x = 0), k_x the successes of the task's 4 rollouts | success-normalised (MaxRL, arXiv 2602.02710) |
| MC | 16 tasks × 4 | `M_i − mean M` over the task's outputs, M the machine check | local check as reward |
| SF | 16 tasks × 4 | weighted likelihood of every reader output of rollouts with Y = 1 | filtered imitation |
| 1A | 16 tasks × 4 | one agent, default prompt, `Y_g − mean_g Y` | one-agent RL |

**Arms, gemma4_12b:** O, GT, SF, 1A, in this order.

## 5. The update of arm O (derivation alg:update, as it applies on T1)

1. **Sampling.** 64 tasks, one rollout each. For a quarter of the tasks (chosen by seed), if a verified card of the hop before the last exists for that task in the cell's earlier rollouts or in A5, start wave 1 with it on the board (injection). Outputs of discarded waves are kept as samples.
2. **Roles, from evidence that does not use the reader's own outputs.** Last role: readers whose share contains the gold answer or an alias. Role before it: readers whose share contains the KEY of a verified last-role card written by another reader. All other readers: undetermined. A reader keeps one role for the whole task.
3. **Evidence.**
   - (a) Construction, last role: if exactly one sentence of the reader's share contains the gold answer, build the target card `KEY: <title of that sentence's paragraph> | VALUE: <the gold answer span as it occurs in the sentence> | S: <its number>`, once per task, reader and observation (empty board or injected board). c = 1.
   - (b) Verification: last-role outputs whose VALUE matches the gold answer: c = 1; other last-role outputs: c = 0. Role-before-last outputs: c = 1 if VALUE matches the KEY of the verified last-role card, c = 0 otherwise (this is "verified wrong").
   - (c) Undetermined readers: their outputs do not enter step 5 unless the critic is calibrated (step 7); then c = c(φ).
4. **Weights.** In role h: `u_i = c_i / Σ_{j∈I_h} c_j`, `p̂_h = n_h / N_h` over sampled outputs, `κ_h = n_h / (n_h + Σ_{j∈S̃_h} c_j)` with S̃_h the constructed outputs and I_h sampled plus constructed. A role with no positive output is skipped in this update.
5. **Loss.** `L = −Σ_h [ Σ_{i∈I_h} u_i log π(a_i|o_i) − (κ_h / N_h) Σ_{i∈S_h} log π(a_i|o_i) ]`, the second term kept only when `p̂_h < 2 b̂*_h` as in derivation lemma update:baseline. One step.
6. **NONE target.** In tasks where the chain is verified end to end, readers whose share contains none of the chain's KEY or VALUE strings get the target NONE, as a separate class with the same normalisation.
7. **Critic.** A logistic regression `c(φ)` on runtime features only: check passed, KEY matches a question span, KEY matches a board VALUE, wave, card tokens, reader's share length. Fit on outputs with c ∈ {0, 1} from steps 3a–3b whose verifying card was written without this output on its board (A5 and the cell's own history). Refit every 4 updates. Report its calibration on held-out tasks.
8. **Runtime gate.** At evaluation, cell O is evaluated twice: as trained, and with the gate that posts a card only if `c(φ) > c* = Δ⁻ / (Δ⁺ + Δ⁻)`, with Δ⁻ from A4 and Δ⁺ the measured EM given the last-hop card on the board in A1. Report both.

## 6. Predictions for stage C, registered before the runs

- **C1.** GT changes the share of posted cards that carry a hop fact by less than 0.05 in either direction after 16 updates (derivation thm:ceiling and thm:within).
- **C2.** MX and GT give the same change of that share within ±0.05 (derivation prop:bl:weights: same signal, one scalar per task).
- **C3.** O raises the last-hop fact on the board (by the end) more than every other cell of its base.
- **C4.** O lowers waves per task more than GT (derivation chapter 23: more tasks end after wave 2 when the last hop is posted in wave 1).

A failed prediction is reported as failed. Report `TRAIN_V4_REPORT.md`.

## 7. GPU order

Pilot part 19, which holds the GPU now, finishes. Then: A1 (Qwen, then Gemma), A4, A3, A2, A5, B1, B2, B3, stage C qwen35_9b, the remaining pilot parts, A6, stage C gemma4_12b.

## 8. Unchanged rules

Seeds, no remote code other than the pinned exception, no new downloads, kill only by numeric process id, append-only shared files, development items 101 to 200 untouched, test items untouched, the data rules of amendment 08.
