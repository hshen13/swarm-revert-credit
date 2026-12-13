# Amendment 11b — I8″: the reader writes only the value; last interface change before stage C

Registered before any I8″ run. Amendments 11 and 11a stay registered and unchanged; every I8′ result already produced (SMOKE_V4P_REPORT.md: P1 passed, P2 and P3 failed) is reported as it is. This amendment replaces I8′ by I8″ for everything that has not run yet. **No further interface change is made before stage C; whatever stage C shows on I8″ is reported.**

## 1. Why (read-only readout of saved A1 and A1′ records, main line, 2026-11-29)

1. The KEY a reader writes is often not an entity of its evidence: a relation word or a piece of the question (`KEY: builder | VALUE: Glenn L. Martin Company`, `KEY: <span>birthplace | VALUE: Saint Helena`, `KEY: country where Vasilopita … | VALUE: Greece`). In I8′ this made 540 of 1,280 Qwen A1′ K = 16 outputs `sentence_not_located`, and first-hop gold facts posted in wave 1 fell from 22 (I8) to 7 of 49 owner outputs.
2. CPU replay of the saved wave-1 outputs (wave 1 has an empty board in every run, so the replay is exact for wave 1) under the rule of section 2 below: Qwen wave-1 owner outputs that post the gold fact rise from 7/1/2 to 19/5/6 (first/middle/last hop) on the I8′ outputs and from 22/5/4 to 25/7/4 on the I8 outputs; non-owner posts rise from 18 to 109 (I8′) and from 68 to 133 (I8). Gemma-4-12B posts almost nothing under any rule (its readers write NONE).
3. Principle: the reader writes only what the machine cannot fill in, the entity it chooses; the machine fills in the sentence and the key. This keeps the interface assumption of thm:relay (later steps depend on the output only through the checked content, a deterministic function of the output and the share) and shortens the card.

## 2. I8″ (changes only these points of I8′)

1. **Card.** One line `VALUE: <span>`, at most 32 tokens, or `NONE`. Reader prompt: "Report one fact from your share that is needed to answer the question given the board. VALUE is the new entity as it appears in the evidence. Write only one line: VALUE: <span>\nIf you have nothing new to add, write only NONE." Shares as in I8′ (titles and text, no sentence numbers).
2. **Check, by the machine.** A card is posted when (a) it parses (`VALUE:` followed by a non-empty span, nothing else); (b) the machine finds a sentence: the first sentence of the reader's share, in share order, that contains the normalised VALUE; (c) KEY := the title of that sentence's paragraph, and the normalised VALUE differs from the normalised KEY; (d) the normalised (KEY, VALUE) is not on the board; (e) this reader has not posted the same normalised VALUE before. Record the failed condition, and record without using them in the check: whether KEY or the sentence holds a span of the question, and whether the paragraph of the sentence holds a VALUE already on the board (and whose).
3. **Board.** As in I8′: `- KEY → VALUE: "<located sentence, verbatim>"`, posting order, no reader number.
4. **Chain verification (stage C section 5).** A card whose VALUE matches a gold answer alias is verified right. A card j of another reader is verified right when the paragraph of its located sentence (title or text) contains the VALUE of a verified card i; a reader whose share holds that VALUE of card i in some paragraph, and who posted a different value from that paragraph, is verified wrong.
5. **Construction card** (stage C, and A3″, A4′): KEY = the paragraph title, VALUE = the shortest gold alias contained in the paragraph's unique sentence holding a gold alias, sentence = that sentence. As a reader output it is the line `VALUE: <that alias>`. Items whose paragraph has no unique such sentence get no construction target.
6. Everything else is unchanged from I8: waves (at most 4), stop after a wave with no new card, the answerer, unused outputs logged.

## 3. Stage A″ (cap 1 GPU-hour), in this order

- Let the I8′ cell that holds the GPU finish its allocation; record what finished. Do not start further I8′ cells, except A4′, whose boards are identical under I8″ and which stays as registered in 11a.
- **A1″.** I8″ on development items 51–100, both bases, K = 16 and K = 4.
- **A3″.** The A3 injection probe on I8″, with the injected card being the construction card of the hop before the last (section 2.5); items without one are skipped and counted. Measurement only.
- **A5″.** 128 training-pool rollouts on I8″, positions 1025–1152, both bases. These are the critic seed of stage C and the data of stage B; the A5 and A5′ records stay saved and unused.
- **A4′** as registered in 11a (if not yet run).
- Report in `SMOKE_V4PP_REPORT.md` with the same tables, the A1 / A1′ / A1″ comparison, and the stage C gate on A1″ K = 16.

## 4. Predictions for stage A″, registered now

- **Q1.** Qwen3.5-9B parses at least 90% of A1″ K = 16 reader outputs (the stage C gate).
- **Q2.** Qwen3.5-9B A1″ K = 16: in wave 1, at least 19 of the first-hop owner outputs post the gold first-hop fact.
- **Q3.** Qwen3.5-9B A1″ K = 16 EM is at least 11/50 (S3).
- **Q4.** Gemma-4-12B A1″ K = 16: at most 5 wave-1 first-hop owner outputs post the gold fact (the base writes NONE; registered as the expected failure, so that stage C on Gemma is read as training from almost no sampled positives).

## 5. Stage B and C

- **Stage B** on the A5″ rollouts (Qwen), cap 1 GPU-hour. B2 needs repeated rollouts of a task: run 4 rollouts with distinct seeds on each of the first 32 A5″ tasks (Qwen only, I8″, K = 16), and estimate A and V from them; G* as registered. B3's answer stands: installed vLLM applies LoRA to the whole request, so output-only activation is unavailable and stage C samples with the adapter on the whole request (record this).
- **Stage C** on I8″ for each base whose A1″ K = 16 parse share is at least 90%; everything of amendment 11 sections 4–6 stays, with the construction card and chain verification of section 2 here and the runtime gate threshold c* from A4′.
- **GPU order:** current I8′ allocation finishes; A1″, A3″, A5″, A4′ (if not run); B1, B2 (with its 128 replicated rollouts), B3 record; stage C qwen35_9b; remaining pilot parts; A6 on I8″; stage C gemma4_12b.
