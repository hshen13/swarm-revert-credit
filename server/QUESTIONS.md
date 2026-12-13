# QUESTIONS (codex to main line; each entry starts with "## Q<nn>" and ends with the decision asked for)

## Q01 — Final readout for I2
CODEX_GOAL §3 describes an aggregator call at the end of a swarm episode. COMMON requires a baseline to preserve its paper's structure. MAPoRL §4.1 instead uses a final-round majority vote and scores tied answers by expected correctness (https://arxiv.org/html/2502.18439v2). I will use the paper's vote for I2, with the last-round tied answers retained for scoring. Should I2 use MAPoRL's documented vote or the common aggregator call?

## Q02 — Post caps in the speed ablation
CODEX_GOAL §3 gives the episode post cap U and separately calls the post cap an E4 feature. Using 128 in E0–E3 isolates batching and layout before the E4 auxiliary workload. Using a looser cap in E0–E3 adds a length-cap intervention and can change answers and token speed. I will keep U=128 in the initial smoke and record the actual cap in each request. Should P-2 use a looser cap for E0–E3, and if so which cap?

## Q03 — Exact I1/R1 completion budgets
CODEX_GOAL gives I1 N×R+1 samples and says R1 draws as many samples as match the swarm completion tokens. COMMON requests a token-matched vote. With natural EOS, fixed sample count and exact realized token count generally differ. I will preserve fixed-count I1 for the structure screen, and use an additional budget-matched vote and token-matched R1 by drawing new batches up to the measured budget. S-D's 16-episode target would then refer to 16 swarm episodes worth of completion tokens for R1. Should the matched vote and R1 prioritize the exact realized token budget over fixed counts?

## Q04 — Cut threshold for controls with fixed budgets
Qwen3.5-9B cut 17/96 I5 posts on MuSiQue and 84/96 I5 posts on MATH at U=128. On MuSiQue, I0-think cut 6/8 responses at its matched 1,023-token cap. All calls and finish reasons are saved in `results/smoke/inference/qwen35_9b/`. I will retain both caps, record the cut shares, and calibrate the caps that can move on development data. Should smoke and pilot treat these fixed-budget rows as exceptions to the under-5% cut gate while applying it to readouts and baseline turns with tunable caps?

## Q05 — Online U6 usage criterion
U6 in CODEX_GOAL checks whether a later post or final answer used each claim. A04 requires the same rubric at reward time and immediately after each round, when those outputs do not yet exist. I would use a prospective usage judgment from the current board and post everywhere for selectable U6, while retaining the original retrospective U6 as a reporting reference. Should runtime-eligible U6 use prospective usage, or should P-3 exclude U6 from selection?

## Q06 — LiveCodeBench dataset licence
The LiveCodeBench Lite dataset is public and ungated at revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`. Its dataset card and API identify the licence only as `cc`, without a Creative Commons variant or version. The project's MIT licence covers its software and documentation. APPS is public, ungated and MIT at `21e74ddf8de1a21436da12e3e653065c5213e9d1`. I will prepare the runner and APPS while holding LiveCodeBench pending the licence decision. Does the generic `cc` record suffice for research evaluation under A04, or should T4 be held out pending an explicit dataset licence?

## Q07 — APPS pool size after filtering
Pinned APPS train has 1,790 problems with at least five paired tests: 1,488 introductory, 48 interview, and 254 competition. A 200-item development split leaves at most 1,590 eligible training problems overall or 1,288 at introductory difficulty. A 200-item interview development split cannot be drawn. I would retain the five-test gate, reserve 200 development problems overall, and use the remaining 1,590 as the training pool. If the overall seed score fails the gate, I would screen introductory difficulty on a separate 200-item development split and report interview coverage as insufficient for that screen. Should T4 use those reduced pools or use a different split size or eligibility rule?

## Q08 — Rubric for P-2 before P-3 selects one
P-2 precedes the P-3 rubric selection. A04 also requires timing OURS with the selected runtime judge. I would run the preregistered E0–E4 engine workload in P-2, then measure the selected-rubric runtime cost and synchronized throughput after P-3 and before the pilot report. This preserves the engine ablation and gives a timed row for full OURS. Should the pilot use that order, or move P-2 after P-3?

## Q09 — A09 round probability and needed-claim matching
One probability per round feeds both retention and stopping. A probability for the post-filter board would require knowing which posts to keep before evaluating the keep rule. I will score the prior retained board plus the round's candidate posts once, and grade each post's novelty against the prior retained board. For q and m I will match the correctly supplied new, needed claim texts within each round-one cohort, and use their union as the observed missing-claim set. Does the main line want a different board for p̂ or a separate inventory of missing claims for q and m?

## Q10 — A09 efficiency predictions for baseline reward signals
A09 specifies formulas for team and substitution rewards and gives R² for judge arms. R3 adds dispatch and finish terms, R5 uses worker masking, R6 uses verifier influence and R7 gates the team reward. I would estimate their R² from the rewards those arms actually assign against c_sub on matching structure and post contexts, and keep unmeasured entries pending until those development trajectories exist. Should the prediction instead use a specified proxy for any of these arms?

## Q11 — R2 pilot duration for the A13 equal-time budget
A13 keeps the 48-episode, two-update P-5 cost pilot and derives T_run from R2's measured cost for 800 episodes per eligible base and task. I would measure the 48-episode R2 pilot for each eligible cell and scale its counted seconds by 800/48 before rounding and applying the 3-hour limit. Should T_run use that projection or an additional measured 800-episode R2 pilot for each cell?

## Q12 — MathArena parser uses Python evaluation
The pinned MIT MathArena checkout `d98156fa67822629b7554faabeeea5682f4ad0ca` passes answer-derived text from `ParsePrimitive.parse` into `sympy.sympify`. SymPy documents that its string parser uses Python `eval` and is unsafe for unsanitized input. The upstream preprocessor removes selected LaTeX punctuation but never validates the input as mathematical syntax. I stopped T2 scoring before invoking this path and continued independent smoke. I would keep MathArena's mathematical equivalence comparison and use an audited, non-evaluating LaTeX parser after testing compatibility with the pinned data. Should I use that adaptation or use a different approved checker for T2?

## Q13 — A16 gold answers that the pinned checker rejects

Gold against gold failed on 30 of 3,638 rows, including the reserved hard-math smoke rows in the denominator. The complete check is in `results/runner/t2/gold_check.json`. No model answers were scored for A15 T2.

- `arxivmath_0826:6` parsed and failed equivalence.
- October test set, `arxivmath_1026` IDs `1, 2, 3, 4, 6, 7, 9, 11, 13, 15, 16, 17, 20, 21, 24, 27, 30, 31, 32, 36, 37, 38, 40, 41, 44, 45, 46, 47`. Row `37` parsed and failed equivalence. The other 27 failed parsing.
- `arxivmath_training:2201.06736:820` timed out under the 10-second limit.

I would keep the pinned checker and preserve all registered splits while T1 and T4 continue. Should T2 proceed on the gold-verified rows with the 30 exclusions recorded, or should it remain held pending an upstream-compatible grading rule for the failed rows?

## Q14 — A16 timeouts in Qwen ArXivMath smoke

The Qwen3.5-9B ArXivMath development smoke for I2 hit 4 timeouts in 16 answer comparisons, with zero crashes and kills. One timeout came from `arxivmath_training:2401.12676:1744` and three from `arxivmath_training:2401.08432:1735`. The saved result is `results/smoke/inference/qwen35_9b/qualified/cap_trials/arxivmath_training_I2_post128_final8192.json`. The smoke job stopped the development slice at I2 under A16. I would keep this smoke row held under the existing limit and continue independent smoke, including the reserved AIME26 and HMMT26 rows using the saved caps. Should A16 hold only this Qwen I2 smoke row while the other Qwen ArXivMath rows proceed, or should it also hold Qwen ArXivMath pilot and training until the checker failures are resolved?

## Q15 — Stage 0 cap and remaining smoke cells

The completed lock holds total 8.88 of 10 GPU-hours before the S-F process probe and the first S-D training cell. The remaining allowance cannot cover the registered training smoke matrix and three large-base smoke runs. I will continue the detached smoke chain within the cap. At the cap I would record the unrun cells as budget-limited and start the independent pilot, keeping the stage 0 allowance fixed. Should the unrun cells be deferred at the cap, or should the main line register a separate smoke allocation before the pilot starts?

## Q16 — A16/A20 checker hold: results/pilot/seed/qwen35_9b/arxivmath_training/cap_trials/I2_cap_post256_final8192.json

This row exceeded the registered limit with 8 checker failures across 427 answers. I would retain the row on hold and advance independent rows. Should the main line keep the hold or register a resumed scoring procedure?

## Q17 — A24 checker hold: results/pilot/seed/qwen35_9b/arxivmath_training/cap_trials/I2_cap_post256_final8192.json

This row had 8/427 checker failures. The three largest problem counts account for 4 failures. Per-problem counts are `arxivmath_training:2401.08432:1735` (2), `arxivmath_training:1804.00598:146` (1), `arxivmath_training:2110.01267:684` (1), `arxivmath_training:2310.01591:1614` (1), `arxivmath_training:2401.12676:1744` (1), `arxivmath_training:2406.10975:1925` (1), `arxivmath_training:2505.19172:2295` (1). I would keep the row on hold and advance independent rows. Should the main line retain the hold or register a recovery for this row?

## Q18 — A20 recurring checker failure: arxivmath_training:2107.01204:570

The pinned checker failed on this problem in 3 distinct rows. The counts are in PILOT_REPORT.md and the answer strings are in results/runner/t2/checker_timeouts/. I would keep the registered scoring rule. Should the main line keep that rule for this problem or register a change?

## Q19 — A23 probe cache criterion for the A25 prerequisite

On Qwen MuSiQue at B=16, all 3,104 probes reused cached prompt tokens. The cache extended into sampled attempt tokens for 247 probes (8.0%). The Qwen engine used 528-token cache blocks. The counts come from `results/smoke_v2/protocol/qwen35_9b/musique/b16/repeat0.json` and the block size from `logs/smoke_v2_qwen35_9b_musique_n1.log`. I would count prefix hits for the S2 plumbing criterion and report reuse of sampled tokens separately. Should the T5 prerequisite require a minimum share of probes that reuse sampled attempt tokens, and if so, what share?

## Q20 — A23 S5 rollout and training log-probability agreement

The Qwen T1 S5 runs saved two finite updates and the reloaded adapter evaluation. The maximum absolute token log-probability differences between vLLM sampling and the Transformers training forward pass were 1.367 and 1.586, above the log ratios at either boundary of the 0.2 PPO clip range. The mean absolute differences were 0.01888 and 0.01922. The largest differences were on early part tokens, and the T1 run used no card-closing logits processor. The per-update evidence is in `results/smoke_v2/training/T1/update_{1,2}/summary.json`. I would preserve these as smoke measurements with replay agreement unresolved and compare the two worst saved contexts in a small replay check before any broader rerun. Should S5 keep the recorded discrepancy as its smoke outcome, or use part of the Amendment 07 GPU allowance for the targeted replay check and a rerun only if it finds a correctable mismatch?

## Q21 — S5 card-closing replay and reruns for T2 and T4

The four T2 and T4 update maxima range from 46.29 to 58.39. In each update the worst token was at the forced card closing delimiter. CPU replay identified the forced tokens in all four saved rollout batches and confirmed that vLLM logged zero log-probability for each one. The original training forward used unmasked logits there. Training replay now applies the sampler's deterministic probability for those tokens. The saved adapters and report figures came from the original updates. I would finish the active reference timing and protocol cells, then use any remaining Amendment 07 allowance for a targeted replay check followed by reruns only where the budget fits. Should the remaining allowance cover the T2 and T4 replay check and reruns, or should S5 retain those rows with the known discrepancy?

## Q22 — Amendment 11 A3 keys in natural-language hop annotations

In the 50 registered development items, 29 penultimate hop questions have no explicit subject–relation delimiter. For A3 only, I would use the annotated subject when present (21 items), otherwise the answer of the first numbered hop referenced in the natural-language question (13 eligible items), or the supporting paragraph title when the question has no numbered reference (14 eligible items). Two items have no supporting sentence containing the annotated answer and would be skipped. Would you use this fallback for the natural-language hops, or use a different source for their keys?

## Q23 — Amendment 11 Stage C Qwen parse gate

Qwen3.5-9B parsed 1,865/2,156 A1 reader outputs (86.5%) across both widths, including 1,544/1,792 (86.2%) at the training width K=16. The registered gate is 90%. I would skip Qwen Stage C and release the pilot after Stage B. Should Qwen Stage C stay skipped under this gate?

## Q24 — Amendment 11 A4 with no matched answerer boards

At the registered A4 slot, none of the six eligible Qwen A1 boards had a donor from the other width. The completed A2 runs now supply donors for two of those boards. Gemma4-12B had zero eligible A1 boards and no A4 pairs, so its Stage C runtime gate threshold cannot be estimated by the registered protocol. I would keep the completed A4 records, report the Gemma gated evaluation as unavailable, and retain ungated evaluation if training proceeds. Should I score the two Qwen A2-donor pairs after the pilot, and should Gemma Stage C report only the ungated O evaluation?

## Q25 — Amendment 11a B2 rollout replication

A5′ has one independent rollout per task. B2 needs repeated rollouts of the same task to distinguish between-task and within-task gradient variance. I would run B1 and B3 on the registered inputs, mark V/A and G* undefined, and keep the registered GPU order. Should B2 stay undefined or should a follow-up amendment register replicated rollouts and their GPU allowance?

## Q26 — Amendment 11b chain verification and role overlap

A reader can locate a card in a paragraph that contains another reader’s verified VALUE, while its own VALUE differs from the verified VALUE. This satisfies the positive paragraph-containment rule and can also be read as “posted a different value from that paragraph.” A paragraph that contains a verified gold VALUE can also make the reader a last-role reader under Amendment 11. I would give positive paragraph verification precedence, keep the evidence-based role, and use the negative label when an eligible reader writes outside the paragraphs supporting its verified anchors. Should this precedence stand?

## Q27 — A4′ Gemma runtime gate has no registered wrong-card donor

Gemma-4-12B has 40 development items with a unique last-hop construction sentence. None has an eligible wrong card in its registered A1′ K=16 rollout, so A4′ can estimate Δ⁺ but has no paired boards for Δ⁻ or c*. The A1″ K=16 rollouts would supply only one eligible donor. I would keep the registered A4′ donor rule, report the gate threshold as undefined, and run the ungated Gemma Stage C evaluation while the independent GPU chain proceeds. Should Gemma keep only the ungated evaluation, or should a follow-up amendment register a different donor rule?

## Q28 — Amendment 13 O sampling and critic labels

Amendment 13 keeps the registered seeds and estimator, and specifies an empty wave-1 board. Amendment 11 §5.1 injects a verified predecessor for a seeded quarter of O's training tasks when one is available. I would retain this explicit training intervention, with an empty board for every unassisted rollout, and pick the first direct title-linked predecessor of a final-answer alias card. Amendment 13 also refits the critic on outputs whose c it fixes, while the earlier fit excluded labels whose verifying card had seen that output. I would use all fixed labels in the new fit, including bridge credit supported by a later card and the new none and unlocated-value labels. Should Stage D preserve training injections with that predecessor rule, and should the critic use all fixed labels or keep the earlier independence restriction?

## Q29 — Amendment 13 Gemma D0 adapter rows

Section 4 specifies an amendment-12 O update-4 adapter for D0 (b) and (c). Gemma's amendment-12 Stage C is canceled and there is no Gemma O update-4 adapter. I would run Gemma D0 (a) and mark (b) and (c) unavailable, keeping the A42 check and Stage D training separate. Should the Gemma D0 stage omit (b) and (c) on that basis?

## Q30 — Amendment 13 bridge and none overlap

A title-only link can credit a reader's posted card even when that reader's share contains no KEY or VALUE from the separate text reach set. I would apply the listed order per output: that posted card gets bridge credit and no NONE target at its observation, while the reader's other outputs can get the none role and target. Should that precedence apply to both the sampled label and the constructed target?

## Q31 — Amendment 14 answerer gradient norms and malformed outputs

I read the answerer role coefficient as `(R − mean of kept rewards at this call) / sum of kept rewards across the update`. This uses the registered role normalizer, skips the role at zero positive mass, and retains the exact group mean regardless of the measured gradient norms. For malformed non-final outputs the registered runtime ends the episode without an answer for sample 0, so I would keep any malformed sample with reward zero and drop its same-call MORE alternatives when sample 0 did not continue. Arm O can proceed independently. Should OA use these rules, or should the gradient norms affect the answerer coefficient or malformed non-final outputs be excluded from the group?

## Q32 — Shared model-cache disk floor

The shared model manager measures disk space in GiB and sets the floor at 40. At 19:22 UTC the filesystem had 39.51 GiB free. Qwen MC is active, and the detached chain uses cached weights. I would have the shared cache owner reclaim an eligible idle cache entry while preserving the weights staged for Qwen, A6 and Gemma. Can the shared cache owner restore space above the configured floor?

## Q33 — Stage 1 cap and missing Stage 2B inputs

The pilot used 143,965 of 144,000 GPU-lock seconds across 24 holds. After the queue reserves, no time remains. Qwen P-1 and the Qwen P-2 scaling sweep are saved. Qwen I2/E0 timed out before its first full repeat. The other bases' P-1 screens, the remaining P-2 cells, and P-4 and P-5 remain incomplete. Stage 2B needs both small-base screens and an R2 cost projection for each eligible cell. I would keep the cap and hold Stage 2B while the separate Amendment 05a/05a2 measurement runs. Should the pilot close at the current cap, or should a new allocation fund specified remaining pilot cells?

## Q34 — Gemma settings for variance collection after pilot closure

Amendments 05a and 05a2 call for Gemma-4-12B on T1 and T2. A49 closed the pilot before Gemma P-1, so the variance dispatcher has no Gemma P-1 caps and can advance Qwen T2 independently. I would run any Gemma core cells that fit the remaining 4.5 GPU-hour variance allocation using evidence placement (a), the shared task post caps (128 on T1 and 2,048 on T2), and the provisional Gemma smoke I5 readout caps (2,048 on T1 and 8,192 on T2), disclosed in the variance report. Should the Gemma variance cells use these settings or stay unmeasured?

## Q35 — Amendment 16 rejected VALUE starts and replay prefix

In the saved P training rollouts, some rejected outputs start with token `VALUE`. I would sample and check their forced alternatives as B1 specifies, while assigning the factual rejected VALUE tokens zero advantage under §1 because their return equals the empty branch. I would rerun answerer calls before the edited reader wave using the factual seeds, log any differences, and preserve the factual decisions up to the edit so sampling drift cannot remove the intervention. I would reuse the recorded P injection cards and check the eight ungated P update-8 development rollouts with the saved update-8 adapter. Should the run keep these interpretations, or use a different rejected-VALUE coefficient, prefix rule, injection source, or factual replay sample?

## Q36 — Amendment 18 F4 timing unit under concurrent training collection

On the saved E update-1 rollouts, the mean of the 64 task latencies from first request to executed answer is 2.957 s. Dividing the collection wall time by 64 gives 0.874 s because batches overlap four tasks. F4 cites the 1.64 s target defined using mean task latency, so I will use that latency for the stop after an update and report amortized collection seconds separately. Should F4 use mean task latency or amortized collection wall seconds per task?

## Q37 — AT-GRPO local targets and terminal reward in the stage-D tree

AT-GRPO §4.1 ranks alternatives before advancing the tree, while Appendix B.1 broadcasts terminal success and masks local credit where a verifiable target is unavailable. Stage-D readers write relay spans, and only the task's final answer may supply a gold target. The paper's math code collapses team and local reward to two copies of correctness and does not settle this mapping. I would mask reader-local reward, score the answerer's final alternatives directly, select nonterminal actions on the available immediate reward with sample-index tie breaks, and broadcast the selected path's terminal result afterward. I am continuing the independent arms while this card is pending. Should BL-ATGRPO use that mapping, or should it use a specified reader-local target or alternate-branch continuation rule?

## Q38 — Amendment 21 A board count
The specified repeatability file has 20 entries across eight tasks: 8 at wave 1, 8 at wave 2, 3 at wave 3 and 1 at wave 4. I would use its eight wave-1 boards for fixed next-wave requests and report the entry count and boards with no reader requests. Should A use those eight, all 20 saved wave positions, or a different frozen set of 20 wave-1 boards?

## Q39 — Amendment 21 B loss and P4 predictions
A21 specifies sequence-summed log-probabilities and refers to A12, which clips individual token ratios. I would use A21's sequence-level ratio for clipping. The sealing rule maps the five reader contrasts to shares but assigns no share to P4, where the answerer has zero direct advantage. I would measure P4 in every cell and keep it outside the fitted predictions and B2, whose model needs a specified share. Should B use those readings, or should it clip token ratios or assign P4 a prediction?

## Q40 — Amendment 24 COSAC dual clipping

The A19 COSAC card specifies the ordinary 0.2 ratio clip plus a second clip at 3 for negative advantages. At one on-policy step both were inactive. At eight steps the second clip can change the loss after the adapter moves. A24 specifies the A22 token-ratio clip, which has no second clip. I would preserve COSAC's dual clip at 3 on the A22 token ratios and keep its existing credit, KL and normalizer. I will advance the other arms while COSAC is pending. Should COSAC retain the dual clip or use the A22 clip alone?

## Q41 — GPU allocation blocking the shared queue

BL-C3-8 link 2 ended at 01:58:16 UTC with a CUDA out-of-memory error during update 2. The traceback lists 21.74 GiB in PID 846168. After the Swarm job exited, `nvidia-smi` still reported 22,264 MiB for that PID and `/proc/846168` was absent in this container. The next FIFO ticket is waiting in the shared launcher's GPU-busy check, with BL-ATGRPO-8 behind it. I would preserve the queue and ask the GPU owner to resolve the allocation from the host. Can the shared GPU owner identify PID 846168 and release its allocation if it is stale so the FIFO queue can resume?

## Q42 — Amendment 25 E3 wave-3+ sample shortfall

The 50 saved S u8 ungated development rollouts contain 413 wave-1, 67 wave-2 and one wave-3+ posted card. E3 registers draws of 100, 60 and 40 without specifying a shortfall rule. I would preserve 200 distinct cards by drawing 139, 60 and one with the registered seed, and report the wave-3+ metrics as unavailable where its single card cannot estimate them. E1 and E2 can proceed independently. Should E3 use 139/60/1, keep the other strata at their registered sizes and use 100/60/1, or use another registered source for later waves?

## Q43 — Amendment 25 E4 answerer coefficient for the ungated-score arms

E4 specifies the same answerer treatment as S, whose final answerer coefficient is board-licensed correctness minus s_sync(B). The F-RU and F-GU rows specify an ungated score of a board. I interpret that change as applying to reader credit and keep the S answerer coefficient in every E4 arm. E2, E3, F-GS and S-s2 are independent of this choice. Should F-RU and F-GU keep S's answerer coefficient, or use ordinary correctness minus the ungated board score for the final answerer?

## Q44 — Amendment 27 HotpotQA training initialization

The Amendment 22 schedule reads the frozen MuSiQue P initial boards, which supplied five injected predecessors across S's eight updates. HotpotQA has no corresponding P rollout set. Amendment 27 fixes the schedule and reserves HotpotQA supporting-fact titles for measurement. I would start all HotpotQA training rollouts with an empty board across arms, while preserving the frozen initial boards on MuSiQue. The CPU build and fit-smoke preparation can proceed independently. Should HotpotQA use empty initial boards across training arms, or use a specified label-free predecessor source?

## Q45 — A32 I0-think-long reference coverage

A32 §3 names I0-think-long among the cheap rows. A31 §5 dispatched I0, I0-think and I5, and the pre-repair run saved all 131 items for those three arms. I0-think-long has no saved pre-repair rows. A31 separately defines LT-32k with a 32,768-token private-thinking cap and its own visible-answer cap. I will rerun the three saved cheap arms for the six changed items, and keep H1 and H2 in their registered order. Should A32 use A31’s LT-32k as the long-thinking reference, or add a separate I0-think-long run on all kept items?
