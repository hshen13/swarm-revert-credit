# ChatGPT 6 Pro review of the swarm paper (2026-12-06/07)

Chat: https://chatgpt.com/c/6b15f4e5-d75c-83ea-a280-08dcd9792671 (full text there; this file keeps the points and my check of each).
PDF reviewed: RevertCredit_draft_20261206.pdf. Prompt: chatgpt_prompt_20261206.txt.

## Scores
Soundness 2, Excitement 3, Overall 2 (resubmit next cycle), Reproducibility 2, Confidence 4.

## Main points, with my check

| # | Point | Check | Action |
|---|---|---|---|
| 1 | 17 of the 20 extra last-hop boards (8→25 after wave 1; 3→6 later) already have the hop after the blind wave 1, so the relay does not explain most of the EM gain | TRUE. A24 table: a′ P(L1) 8/50, S u8 25/50; fill 3/42 → 6/25 | A25 E2 (wave-1-only answering), predictions G1–G4; reframe the claim from "repairs the relay" to "readers write the exact span the router and answerer use; wave 1 carries most of the gain" once E2 is in |
| 2 | Score and credit are confounded; need group credit with the same synchronized score | TRUE, never trained | A25 E4 factorial (F-GS, F-RU, F-GU), X1–X3 |
| 3 | 50 questions, one seed; intervals vs CCPO/SHARP include 0 | TRUE | A25 E1 (H300 held-out), E4 S-s2 seed |
| 4 | Prop. 1: duplicate suppression / multiple wakes / MORE make the residual board differ from a rerun; counterexample with duplicate priority | Valid in principle; the code's handling unknown | A25 E0 audit + E3 rescore-vs-rerun; restate the condition (intervention-invariant remainder) in Prop. 1 |
| 5 | Prop. 2: the self-inclusive group mean scales the expected gradient by (1 − 1/G) — "expected gradient unchanged" is wrong as written; the limit needs a nondegeneracy condition | TRUE | Text: say leave-one-out, or state the (1 − 1/G) factor; add the condition |
| 6 | Prop. 3: the step "up to its effect on how the answerer reads the other cards. Then Q_σ1 = Q_∅1" is not justified | TRUE (that sentence is a hedge that breaks the equality) | Text: make it an assumption, state it |
| 7 | Table 1 caption "after 8 updates of 8 optimizer steps" false for SHARP/AT-GRPO (u4) | TRUE (footnoted only) | Text: add the evaluated update / steps as a column or in the row |
| 8 | "eight published methods at equal optimizer steps": six at 64 steps, two at 32, two none | TRUE | Text: say it exactly |
| 9 | V1 (SHARP ≥ 7 of 8, run 6 of 6) scored "yes"; n/a rule would give 64/80 | Fair | Text: mark V1 n/a, tally 64/80 |
| 10 | 83-board distraction: 0.77 → 0.88 is +0.11 vs Table 5 D-a +0.10 | Check the source (rounding or different board sets) | Check before editing |
| 11 | Figure 1 is a placeholder box | TRUE (waiting for the author's framework figure) | Ask the user |
| 12 | Novelty: Wolpert & Tumer JAIR 2002 effect-set clamping; Atlas leave-one-out scoring; Prompt Choreography (TACL 2026, single-GPU LoRA workflows); Stronger-MAS; Octopus; Zeng et al. 2026 | To verify myself before citing | Related work after verification |
| 13 | "Only supervision is the gold answer" understates: the synchronized score gives graded likelihood credit | Fair | Text |
| 14 | Long thinking timed on 20 questions in another session | Known | A25 E1 times all references on the same items |
| 15 | Bibliography: all 32 entries confirmed | — | none |

## Sealed follow-up
Amendment 25 registered on 174.27 at 2026-12-07T00:09:30Z (`/workspace/arr_swarm/amend/AMENDMENT_25_review_checks.md`, read-only, sha256 beside it); answer A70.
