# Amendment 15 — undetermined outputs carry no credit; triggered readers are told their trigger

Applies to qwen35_9b stage D (amendments 13 and 14). Everything not named here is unchanged.

## 1. Why

**Result of D1.** On the 50 development items, OA scored 22/50 in 1.100 s per task, and O scored 21/50 in 1.026 s. The one-agent default scored 23/50 in 8.22 s. Both arms meet the time target and miss the EM target. With the last hop on the board the answerer is right in 18/23 (OA), so EM is limited by P(L), the share of tasks whose last hop reaches the board (23/50).

**Where the relay breaks.** All counts below are on the 50 development items. Gold hops are used for measurement only.

- At wave 1, the first-hop holder writes NONE in 12/50 tasks for the base model (D0 a), 4/50 for the amendment-12 O adapter (D0 b), 21/50 for D1 O at update 4 and 20/50 for OA. The first-hop value is on the board after wave 1 in 23, 29, 18 and 18 tasks respectively.
- Of the tasks still missing the last hop after wave 1 (O: 32), 18 never wake the last-hop holder because the previous hop is not on the board. When the holder is woken (14), it writes the last-hop value in only 3. In the D1 OA injection probe, with the penultimate card injected, the last hop is posted in 15/36.

**Cause 1: the critic fill pushes every undetermined reader toward silence.** The none role of amendment 13 is accurate. At D1 O update 4 there were 356 NONE-target observations, and 11 of them fell on readers holding a MuSiQue supporting paragraph. The push comes from the undetermined outputs. For updates 1–4 their credit is the prediction of critic_0, which was fitted before update 1. Its weights are +0.76 posted, +0.55 question-key match, +1.80 board-key matches, −1.12 wave, −0.70 per completion token, and −0.0003 per share character. At wave 1 it gives NONE c ≈ 0.50 and a value c ≈ 0.18–0.29, whatever the reader holds. Undetermined readers holding a supporting paragraph got NONE 0.495 (27 outputs) against a value 0.288 (39 outputs) at update 4. Their NONE share rose from 7/71 at update 1 to 27/66 at update 4.

Derivation. Write L for the labelled outputs and U for the undetermined ones. The critic estimates E_L[c | x]. At wave 1, the labels in L come from the none role (NONE → 1, value → 0; at update 4, 266 NONE labels and 65 value labels) and from bridge credit (value → 1; between 5 and 16 per update). The runtime features x do not carry the role, so E_L[c | NONE] − E_L[c | value] > 0 is the none role's optimum. Applied to U, it gives every undetermined reader a positive advantage for silence, including on-chain readers, whose posting is what the relay needs. U has no labels by definition, so these labels give no unbiased value for U. Its weight must be zero.

**Cause 2: the woken reader is not told why it was woken.** The runtime wakes reader r at wave w because a value posted at wave w−1 appears in r's share. The reader is not told which value that was, so it has to find the relevant card among all cards on the board. Because the triggering value is in its own share by construction, repeating it passes the value-only location check. Its key is the reader's own paragraph title, so it is also not a `duplicate_pair`. In D0 (b), 4 of the 11 wrong outputs of woken last-hop holders repeated a board value, and 3 gave an earlier hop's answer. A repeated value adds nothing the answerer has not seen, so its marginal value is exactly 0.

## 2. Changes

**C1 (credit).** Undetermined outputs carry no credit. The critic does not fill them, and they enter no role's actions or baseline. Labels that amendment 13 already fixes inside the undetermined role keep their value (an unlocated value at wave ≥ 2 has c = 0). The critic is still refitted at updates 4 and 8 on all fixed labels (A44). It is used only for the gated evaluation.

**R1 (runtime).** In value-only mode, a reader output whose normalized VALUE equals the value of a card on the board *before this wave* (any reader, including wave-0 cards) gets status `duplicate_value` and is not posted. Same-wave coincidences keep the current rules.

**C2 (credit).** A `duplicate_value` output has c = 0 as a fixed label in every role. This rule takes precedence over the role rules. No constructed last-role target is written at an observation whose board before that wave already holds a final-answer alias.

**R2 (runtime).** The trigger set of reader r at wave w is the set of values of cards posted at wave w−1 by other readers that appear in r's share. It uses the same `contains` test as the frontier rule. At wave 1, the cards of the initial board count as wave 0. When the trigger set is non-empty, the reader instruction is:

```
Your evidence mentions the board value(s): <v1>; <v2>. Report the fact your evidence gives about them that is needed to answer the question. Do not repeat a board value. VALUE is the new entity as it appears in the evidence. Write only one line: VALUE: <span>
If you have nothing new to add, write only NONE.
```

Values are listed in posting order, separated by "; ". The prompt of every untriggered reader stays byte-identical to I8‴. The frontier rule itself is unchanged: an injected wave-0 card changes the wave-1 prompt but still wakes nobody at wave 2 (A44).

I8‴ with R1 and R2 is called I8⁗.

## 3. Runs, order, cap

1. **D0′, inference only.** Items 51–100. Both readouts get an ungated evaluation and the injection probe.
   - (a′) Base model under I8⁗.
   - (b′) The D1 OA update-4 adapter under I8⁗, with readers and answerer served as in OA.
2. **D2, arm P.** The amendment-13 roles of O with C1 and C2, and the answerer trained as in OA (amendment 14 §2, A47). I8⁗ is used in training rollouts and in evaluations.
   - Starts from the base model (update 0).
   - U = 8 updates, 8 optimizer steps each. Seeds, tasks, estimator, learning rate and injections are those of D1 OA.
   - Evaluations at updates 4 and 8: ungated (primary), gated as registered, and the injection probe.
3. **Order.** The next GPU hold after the job that holds the lock now. Do not stop a running job. Run D0′, then D2. The varcomp chain and the pilot follow-ups come after.
4. **Cap.** 4 GPU-hours for D0′ and D2 together.

**CPU tests before the GPU.**
- Undetermined outputs produce no action and enter no baseline.
- `duplicate_value` is assigned only for values on the board before the wave, and same-wave coincidences are unchanged.
- The trigger set equals the frontier test restricted to that reader, and includes wave-0 cards at wave 1.
- Untriggered prompts are byte-identical to I8‴.
- No last-role target is written when an alias is already on the prior board.
- On the saved D1 OA update-4 rollouts, report the actions that C1 removes and the outputs that R1 would mark.

## 4. Predictions

Gold hops are used for measurement only.

- **F-1 (C1).** At P update 4, the first-hop holder writes NONE at wave 1 in at most 12/50 development tasks. D1 OA was 20/50; the base model was 12/50.
- **F-2 (R1, R2, C2).** In the P update-4 injection probe, the last hop is posted in at least 0.55 of the 36 tasks. D1 OA was 15/36.
- **F-3 (runtime alone).** D0′ (b′) fills the relay in a larger share of the tasks missing the last hop after wave 1 than D1 OA did (4/31).
- **F-4.** P at update 8 scores above D1 OA update 4 (22/50) in EM, with the paired 95% CI reported, and takes at most 1.64 s per task on average.
- **Project targets**, reported as met or not met: EM at least 0.69, and mean task seconds at most 1.64.

## 5. Report

Add a section "Amendment 15" to `TRAIN_A13_REPORT.md` covering:
- D0′ and D2 rows in the D1 table format, including the relay breakdown (first-hop holder at wave 1, holder woken, holder right, relay fill).
- Per update: role masses, the undetermined outputs dropped, the `duplicate_value` count, triggered readers and their outputs, and the answerer statistics of A47.
- F-1 to F-4 as passed or failed.

When D2 finishes, record "Amendment 15 qwen35_9b P update 8 recorded" in STATE.

## 6. Unchanged

- Gemma stage D and all other bases.
- Development items, one-agent references and the evaluation scoring.
- The hard rules. After the first frame no gold information enters the runtime or the credit. Gold hops are used for measurement only.
