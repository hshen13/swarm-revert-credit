# Amendment 13 — relay credit in the right direction, one relay wave before the first answer, readers only where the board points (stage D)

Registered before any run under it. Amends amendment 11b section 2.4 (chain verification), amendment 11 sections 4–5 (runtime and credit of arm O) and the stage order of amendment 12 section 3. Tasks, items, K = 16, the estimator, steps and resident models of amendment 12, learning rate, rank, clip, critic features, the runtime gate c*, seeds and the comparison arms' credit rules are unchanged. Results under amendments 11b and 12 stay reported as they are.

## 1. Why (measured; gold hops are used only to measure)

Final amendment-12 numbers on qwen35_9b, 50 development items: O 17/50 EM, GT 12, MC 13, MX 12, SF 11, 1A 21; the one-agent default 23/50. O took 2.41 s per task (mean), the one-agent default 8.22 s. EM = P(L)·q_L + (1 − P(L))·q_¬L with L = last hop on the board; for O at update 4 P(L) = 24/50, q_L = 15/24, q_¬L = 2/26 (derivation v13, chapter 26).

1. **The relay is available but unused.** In the 31 O update-4 tasks without the last hop after wave 1, the last-hop holder's share contains a VALUE posted at wave 1 by another reader in 24 (0.77). On the development items the next-hop paragraph contains the previous hop's answer on 77/83 gold links (0.93). The relay filled 1 of 27 tasks.
2. **The chain runs the wrong way in value-only mode.** In I8″ the credit links a card to a card whose paragraph contains the first card's VALUE, starting from the alias cards; this walks from the answer to cards in paragraphs that mention the answer, not back to the bridge cards that lead to it. On the 50 development rollouts of O update 4 and of update 0 the chain used by `task_evidence` is empty in 50/50 tasks, so the `none` role never forms, and verification marks 0 first-hop and 1 middle-hop card. Walking back instead (card i joins when the paragraph of a chain card of another reader contains VALUE_i) credits 9 first-hop and 4–5 middle-hop cards.
   - Linking through the whole paragraph text finds 77/83 gold links but credits 13 hop facts against 22 cards without one (O update 4). Linking through the paragraph title finds 41/83 links and credits 8 against 3.
   - Readers outside the text-linked chain: 219 in the 20 tasks with an alias card; 9 of them hold a supporting paragraph.
3. **Targets stop at wave 1.** Constructed targets are built only at wave 1. After wave 1, the critic gives NONE 0.067 and a value not found in the reader's own share 0.051; 673 of 848 later outputs (0.79) are such values.
4. **The answerer stops before the relay.** At the first answerer call (after wave 1) with the last hop off the board, the frozen answerer answered in 18 of 27 tasks (EM 1/18). In 8 of the 9 tasks it let continue, the wave-2 readers posted nothing.
5. **Speed.** The answerer shares a batch with 16 speculative readers: 1.42 s to its first token, against about 0.27 s alone; readers' prompts put the private share before the board, and the prefix cache hit 3.9% of prompt tokens (block size 528).

## 2. Runtime I8‴ (every swarm arm and the shared update 0)

1. **Wave 1** is unchanged: all 16 readers, empty board.
2. **Readers at wave w ≥ 2** are only those whose share contains, in some paragraph, the VALUE of a card posted at wave w − 1 by another reader (`contains` on the paragraph text). The set is the frontier of wave w.
3. **Answerer.** It is first asked after wave 2, then after each later wave, alone (not in a batch with readers). After ANSWER the episode ends; after MORE the frontier readers of the next wave run. An empty frontier, or the end of wave `MAX_WAVES` = 4, leads to the final answerer call. Every question of the task has at least two hops, and wave 1 cannot tell the later-hop paragraphs from distractors (derivation v13, lemma gap:symm), so one relay wave precedes the first answer.
4. **Prompt order.** Reader prompt: system, question, board, own evidence, instruction. The answerer prompt is unchanged (question, board, instruction), so readers and answerer share the prefix through the board.

## 3. Credit of arm O under I8‴

Two backward sets on the final board, both seeded by the cards whose VALUE is a gold alias: the **credited chain** adds card i when the **title** of the located paragraph of a member card of another reader contains VALUE_i; the **reach set** does the same through the paragraph **text**. Repeat until nothing is added. Roles of each reader output:

1. **last** (share contains a gold alias; unchanged): c = 1 when its VALUE is an alias, else 0. Its constructed target `VALUE: <alias span>` (construction card as registered) is built at **every wave in which this reader ran**, not only wave 1.
2. **bridge** (not last; its posted card is in the credited chain): c = 1.
3. **none** (the final board holds an alias card; not last; the share contains no key or VALUE of any reach-set card): c = 1 for NONE, 0 otherwise; constructed target NONE at every wave in which this reader ran.
4. **undetermined** (all others): the critic, as registered, except that an output at wave ≥ 2 whose VALUE is not located in the reader's own share gets c = 0.

These replace `verified_chain`, `value_verified_indices` and the verified-wrong rule of 11b section 2.4 in arm O's roles and in the critic's labels; the critic is refit as registered on the outputs whose c this section fixes. The role baseline, normalizer and gradient norms are unchanged. The comparison arms GT, MC, MX and SF keep their credit and run under I8‴. 1A does not use the swarm runtime; its amendment-12 rows are reused.

## 4. Stages

**D0 (no training), on the 50 development items.**
- (a) the base under I8‴ (shared update 0 of stage D);
- (b) the amendment-12 O update-4 adapter under I8‴;
- (c) the amendment-12 O update-4 adapter under I8″ with one change only: from wave 2 on, the answerer is asked alone before the readers of that wave, and the readers run only after MORE.

**D1 (training).** Arms O, GT, MC, MX, SF under I8‴, from update 0, U = 4 updates of 8 optimizer steps each, as in amendment 12. Evaluations at updates 2 and 4 with the readouts of amendment 12 and the additions in section 6. Cap 10 GPU-hours on qwen35_9b, counted from D0. If the cap cannot fit all five arms, run them in the order O, GT, MC, MX, SF, and report which finished.

**Order on the GPU.** Pilot part 20 and A6 as staged, then qwen35_9b D0 and D1, then the gemma4_12b adapter and padding check of A42, then gemma4_12b D0 and D1 (cap 8 GPU-hours; arms O, GT, SF). Gemma stage C under amendment 12 does not run.

## 5. Predictions (read at the end of D0, and at U = 4 for D1)

- **D-1.** D0 (c) against the amendment-12 O update-4 ungated row: paired EM difference within ±0.06, and mean task seconds between 1.2 and 1.7 (derivation v13 S45: 1.43 s).
- **D-2.** D1 arm O: relay fill (tasks without the last hop after wave 1 that have it by the end) at least 0.30.
- **D-3.** D1 arm O: EM above D0 (a) (paired), and above the amendment-12 O update-4 row (17/50).
- **D-4.** D1 arm O: last hop on the board by the end higher than every D1 comparison arm.
- **Project targets**, reported as met or not met: EM at least 0.69 (1.5 × 23/50) and mean task seconds at most 1.64 (5 × faster than 8.22 s).

A failed prediction is reported as failed.

## 6. Report

`TRAIN_A13_REPORT.md`: the tables of `TRAIN_A12_REPORT.md`, plus relay fill; frontier size per wave; answerer calls per task; P(L) and q_L; posted cards per task; prompt, cached-prompt and completion tokens per task; and the gold-measured precision of the credited chain and of the none role by hop position (measurement only).

## 7. Unchanged rules

Seeds, no remote code other than the pinned exception, no new downloads, kill only by numeric process id, append-only shared files, development items 101 to 200 untouched, test items untouched, the data rules of amendment 08. The gold hop annotation is read only by the report.
