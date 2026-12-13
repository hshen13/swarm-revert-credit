# Amendment 11a — two interface errors of I8, fixed as I8′; stage A′ before stage B and C

Registered before any I8′ run. Amendment 11 stays registered and unchanged; its stage A report (SMOKE_V4_REPORT.md) stays as reported, with S1, S3, S4 failed on Qwen3.5-9B and every prediction failed or undefined on Gemma-4-12B. This amendment replaces the I8 interface by I8′ for everything that has not run yet.

## 1. What stage A showed (read-only readout of the saved A1–A3 records, main line, 2026-11-29)

1. **The board numbers collide with the sentence numbers.** The board shows each card as `[r] KEY → VALUE: "…"` with the reader number in brackets, and the share shows sentences as `[n] …`. Of the 296 Qwen A1/K16 cards rejected as `sentence_missing`, 280 give as S a bracket number shown on the board (A3/K16: 397 of 402). Of those 296, 266 have a VALUE that occurs in no sentence of the reader's own share whose paragraph holds the KEY: the reader copied a board line, number included, instead of reporting a fact of its own share.
2. **The check accepts cards that state no relation.** The prompt defines VALUE as "the new entity", but the check never compares VALUE with KEY. Of 147 posted Qwen A1/K16 cards, 70 have VALUE equal to KEY (A1/K4 22 of 62, A3/K16 31 of 74, A2/K16 51 of 157), for example `KEY: Game Boy Color | VALUE: Game Boy Color`. In one read task the answerer returned such a card's value as its answer.
3. **The role itself is the main failure, and it is what training is for.** When the card of hop h−1 is on the board, the reader whose share holds hop h wrote the right value in 3 of 34 Qwen A1/K16 outputs and posted it in 0. Once the last-hop card is on the board the answerer is right (5 of 5); without it, 4 of 45. Fixing 1 and 2 removes noise; it does not change this.

## 2. I8′ (changes only these points of amendment 11 section 2)

1. **Card.** One line `KEY: <span> | VALUE: <span>`, at most 32 tokens, or `NONE`. No sentence number. Reader prompt: the I8 reader prompt with the sentence about S deleted and the format line changed to `Write only one line: KEY: <span> | VALUE: <span>`.
2. **Share.** Paragraph title, then the paragraph text, with no sentence numbers.
3. **Check, by the machine, no model call.** A card is posted when (a) it parses; (b) normalised VALUE differs from normalised KEY; (c) the machine finds a sentence: the first sentence of the reader's share, in share order, that contains the normalised VALUE and lies in a paragraph whose title or text contains the normalised KEY; (d) the normalised (KEY, VALUE) is not on the board; (e) this reader has not posted the same normalised VALUE before. Record the failed condition. Keep the two recorded facts of amendment 11 (KEY in the question; KEY equal to a board VALUE, and whose).
4. **Board.** Each posted card is shown as `- KEY → VALUE: "<located sentence, verbatim>"`, in posting order, with no reader number and no other text of the reader. The record keeps the reader, wave and located sentence.
5. Everything else of I8 is unchanged: shares, waves (at most 4), stop after a wave with no new card, the answerer (≤ 16 tokens, prompts unchanged), unused outputs of a cancelled wave logged and marked.

The interface assumption of thm:relay holds for I8′: everything later depends on a reader's output only through (KEY, VALUE, located sentence), a deterministic function of the output and the reader's share.

## 3. Stage A′ (cap 1.5 GPU-hours), in this order

- **A1′.** I8′ on development items 51–100, both bases, K = 16 and K = 4, same seeds rule as A1.
- **A3′.** The A3 injection probe on I8′, same key sources (the fallback of Q22, as run), measurement only.
- **A2′.** The A2 slot comparison on I8′, Qwen3.5-9B and Gemma-4-12B as in A2.
- **A5′.** 128 training-pool rollouts on I8′, positions 1025–1152 as in A5, both bases. These replace A5 as the seed of the critic and as the data of stage B. A5 records stay saved and are not used.
- **A4′ (replaces A4; measurement only, uses the gold answer like A3).** For each development item 51–100 whose last-hop paragraph has exactly one sentence containing a gold answer alias, build the construction card of that hop: KEY = the paragraph title, VALUE = the shortest gold alias found in that sentence, sentence = that sentence. The final answerer (prompt `final`) answers the question on three boards: B∅ (empty), B+ (the construction card alone), B± (the construction card, then one wrong card). The wrong card is the first posted card of that item's A1′ K = 16 rollout whose VALUE holds no gold alias of any hop; if there is none, the item is skipped from B±. Report EM on each board, the paired differences Δ⁺ = EM(B+) − EM(B∅) and Δ⁻ = EM(B+) − EM(B±) with bootstrap intervals, and c* = Δ⁻ / (Δ⁺ + Δ⁻). Both bases. This gives the runtime gate threshold of stage C section 5.8 for both bases.

Report all of stage A′ in `SMOKE_V4P_REPORT.md` with the same tables as SMOKE_V4_REPORT.md (plus the A4′ table), and the A1 versus A1′ change in parse share, posted share and EM.

## 4. Predictions for stage A′, registered now (a failed prediction is reported as failed)

- **P1 (the stage C gate).** Qwen3.5-9B parses at least 90% of A1′ K = 16 reader outputs as a card or NONE.
- **P2 (S1 restated).** Of the last-hop owner's A1′ K = 16 outputs that contain the last-hop fact, at least 0.80 are posted, Qwen3.5-9B.
- **P3 (S3 restated).** Qwen3.5-9B A1′ K = 16 EM is at least 11/50.
- **P4.** For Qwen3.5-9B, Δ⁺ > 0 and c* < 0.5 (a wrong card costs the answerer less than the right card gains).

## 5. Stage B and stage C

- Stage B runs after stage A′, on the A5′ rollouts.
- Stage C runs on I8′. The gate of amendment 11 section 4 (≥ 90% of reader outputs parse) is evaluated on A1′ K = 16 for each base; the registered 90% is not changed. The construction card of section 5 is the A4′ construction card in I8′ format (`KEY: <paragraph title> | VALUE: <answer span>`); the sentence feature of the critic is the located sentence; everything else of sections 4–6 of amendment 11 is unchanged, including the predictions C1–C4.
- GPU order from now: the running A5 finishes; then A1′, A3′, A2′, A5′, A4′; then B1, B2, B3; then stage C qwen35_9b if its gate passes; then the remaining pilot parts; then A6 (on I8′); then stage C gemma4_12b if its gate passes.
