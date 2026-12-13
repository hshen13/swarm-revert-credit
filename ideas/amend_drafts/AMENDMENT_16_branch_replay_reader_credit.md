# Amendment 16 — reader credit by branch replay

Applies to qwen35_9b stage D (amendments 13, 14 and 15). Everything not named here is unchanged.

## 1. Why

**Result of arm P.** At update 8, P scored 24/50 EM in 1.025 s per task. D0′ (b′), the D1 OA update-4 adapter run under I8⁗ with no further training, scored 25/50. The last hop reached the final board in 27/50 tasks (P u4: 22/50). The relay supplied almost none of them:

- The first-hop holder wrote NONE at wave 1 in 18/50 tasks at update 4 and 30/50 at update 8. The first-hop fact was on the board after wave 1 in 5/50 tasks at update 8.
- Relay fill was 3/26. In the injection probe, the injected penultimate card raised last-hop posts by 0.278 at update 4 and by 0.083 at update 8.
- The last hop reached the board directly at wave 1 in 24/50 tasks. The policy learned to post the last hop without the chain and stopped using the board.

**Where the training signal went.** All counts below come from the saved P training rollouts, 64 per update. "Supporting" means the reader holds a MuSiQue supporting paragraph; this is used for measurement only.

- At wave 1, the NONE share of non-supporting readers rose from 0.34 at update 1 to 0.78 at update 8. For supporting readers it rose from 0.11 to 0.30.
- NONE targets of the none role on non-supporting readers grew from 50 to 336 per update.
- On supporting readers at wave 1, the positive labels for posting were the last-role c = 1 labels (9 to 32 per update) and bridge c = 1 (1 to 9 per update). Between 28 and 65 posted values per update were undetermined and carried no credit under C1.

**Derivation.** All readers share one adapter. The gradient on an on-chain reader that does not hold the answer comes only from its labelled outputs. A bridge label requires the whole chain to finish in the same rollout, so it is rare whenever relay fill is low. Off-chain NONE targets are plentiful. The posting probability on unlabelled on-chain readers then follows the labelled majority, which is silence.

C1 removed the biased critic fill, but it left these readers with no signal. The none role's targets now set their behaviour through the shared parameters. This holds for any fixed role rule, because the role of an on-chain reader that does not hold the answer is defined by the chain finishing.

The quantity the reader gradient needs is the value of the reader's own output against the opposite choice, with the other readers' outputs at the same wave held fixed. On one GPU this can be measured directly. Re-run the rest of the episode from that wave with the output swapped, and compare the two returns.

**Estimator.** For one reader output, let p be the policy probability of the first token of `VALUE` at the first output position. Let R(card) be the return with this reader's card posted, and R(empty) the return with no card from this reader. The objective is J = p · E[R | VALUE start] + (1 − p) · R(empty), because an output that does not start with `VALUE` posts nothing.

The following per-token advantages give an unbiased estimate of ∇J. With R measured on both branches, no critic and no role are needed.

- For an output starting with `VALUE`, posted or not:
  - the first token gets (1 − p) · (R(o) − R(empty));
  - the remaining tokens get R(o) − R(empty).
- For any other output o, every token gets p · (R(empty) − R(v′)). Here v′ is a sample from the same prompt with the first token fixed to the `VALUE` start token.

Check of unbiasedness. Write Q̄_V for E[R | VALUE start] and Q_∅ for R(empty).

- Outputs starting with `VALUE` contribute (1 − p)(Q̄_V − Q_∅)∇p + p · E[∇log π(rest | VALUE) R].
- The other outputs contribute p(Q̄_V − Q_∅)∇p.
- The sum is ∇J.

## 2. Changes

**B1 (branches).** Take every reader output o at wave w in a training rollout.

- **If o posted a card**, the alternative branch is the same rollout without that card from wave w on.
- **If o posted no card** (NONE or any rejected check), draw v′ from the same prompt with the first token fixed to the `VALUE` start token. Sample the rest at the rollout temperature and pass it through the runtime checks of I8⁗.
  - If the runtime would not post v′, the two branches are the same. Then the advantage is 0 and no replay runs.
  - Otherwise the alternative branch is the rollout with v′'s card added at wave w.

**B2 (replay).**
- **What stays fixed.** The other readers' outputs at wave w stay as sampled. Their checks are re-run against the changed board of that wave.
- **What re-runs.** Waves w + 1 onward and every answerer call re-run under I8⁗, with the same adapter as the rollout. A request that exists in both branches uses the seed of the factual request: same reader and wave, or same answerer call index and sample index.
- **Batching.** Replays of different outputs run concurrently on the engine.

**B3 (return).** R of a branch is the mean A47 reward of the kept answerer samples at the call where sample 0 ends the episode. If the episode ends without an answer, R is 0. The factual branch uses the samples already drawn.

**B4 (reader loss).** Reader tokens get the advantages of §1. This replaces the reader roles, constructed targets, critic fill and role baselines of amendments 13 and 15.

- p is computed once per output from the adapter that sampled the rollout. It uses the same distribution as the loss's log π and is detached.
- Reader advantages are divided by the sum of positive first-token-or-output advantages over all reader outputs of the update. This keeps the positive-mass normalization used for every role so far, with readers as one role.
- The answerer is trained exactly as in P (A47).
- The whole-step clipping, learning rate, 8 optimizer steps per update, seeds, tasks and injections are those of P.
- Injected wave-0 cards are not reader outputs and get no advantage.

**B5 (no critic).** No critic is fitted, and arm B has no gated evaluation.

## 3. Runs, order, cap

1. **D3, arm B.**
   - Starts from the base model (update 0), U = 8, runtime I8⁗.
   - Evaluations at updates 4 and 8: ungated, plus the injection probe.
   - Report the relay breakdown in the format of the Amendment 15 table.
2. **Order.** Arm B takes the next GPU hold after the job that holds the lock now. Do not stop a running job. No further variance link starts before arm B; the variance chain resumes after it.
3. **Cap.** 4 GPU-hours for arm B, replays included. At the cap, stop and report the last finished evaluation.

**CPU tests before the GPU.**
- On a synthetic two-level policy (gate and value) with known returns, the Monte-Carlo mean of the §1 estimator matches the exact gradient within its standard error.
- In the saved P rollouts, every posted output starts with the `VALUE` start token, and no other output was posted. Report the token id.
- With identical branches, no replay is issued and the advantage is 0.
- A request present in both branches reuses the factual seed.
- On 8 saved P update-8 rollouts, report how many outputs per rollout would need a replay.

**First GPU step.** Replay the unchanged factual branch of 8 saved P update-8 rollouts with the stored seeds. Report how often the board and the answer match the record. This is reported only and gates nothing.

## 4. Predictions

Gold hops are used for measurement only.

- **G-1.** At B update 4, the first-hop holder writes NONE at wave 1 in at most 12/50 development tasks (P u4: 18/50).
- **G-2.** At B update 8, relay fill is at least 0.25 of the tasks missing the last hop after wave 1 (P u8: 3/26).
- **G-3.** At B update 8, the last hop is on the final board in at least 32/50 tasks (P u8: 27/50).
- **G-4.** B at update 8 scores above 25/50 EM (D0′ b′) and takes at most 1.64 s per task. Report the paired 95% CIs against D0′ (b′) and against P u8.
- **Project targets**, reported as met or not met: EM at least 0.69, and mean task seconds at most 1.64.

## 5. Report

Add a section "Amendment 16" to `TRAIN_A13_REPORT.md` covering:

- B rows in the D1 table format, with the relay breakdown and the injection probe.
- Per update:
  - outputs with a replay and replay GPU seconds;
  - mean first-token advantage at wave 1 for supporting and other readers (measurement only);
  - NONE share at wave 1 for supporting and other readers;
  - the answerer statistics of A47.
- G-1 to G-4 as passed or failed.

When arm B finishes, record "Amendment 16 qwen35_9b B update 8 recorded" in STATE.

## 6. Unchanged

- The runtime I8⁗, development items, one-agent references and evaluation scoring.
- The answerer training of A47.
- Gemma stage D and all other bases.
- The hard rules. After the first frame, no gold information enters the runtime or the credit. The only training signal is the task reward. Gold hops are used for measurement only.
