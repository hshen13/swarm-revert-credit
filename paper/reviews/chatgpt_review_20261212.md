# ChatGPT 6 Pro review, 2026-12-12 (chat https://chatgpt.com/c/6b1d6a9e-4c68-83ea-b0ef-bc33e21ae2c6)

Worked for 11m 7s
ChatGPT said:
1. Summary of what the paper claims

The paper trains a swarm of sixteen readers and one answerer sharing Qwen3.5-9B, one LoRA adapter, and one GPU. Its proposed revert credit scores each card by subtracting the answerer’s gold-answer probability after deleting that card and its recorded wake descendants, while restricting rewarded answers to aliases appearing as exact card values. It attributes weak training under existing methods to noisy or zero centered outcome credit and interference between the answerer’s tolerance for sentences and the router’s need for exact spans. It reports MuSiQue improvements from 17 to 25 correct answers on 50 development questions and from 92 to 124 on 300 held-out questions, increased exact-span production on HotpotQA, and approximately fourfold lower latency than default single-agent reasoning. Its mathematical and prospective-prediction claims are stronger than the evidence establishes.

I reviewed all 18 pages, including the proofs and prediction tables. Page references below use the PDF’s printed numbering.

Reviewed submission:
RevertCredit_draft_20261212.pdf

2. Scores on the ARR scale
Dimension Score Justification
Soundness 2 / 5 — Poor Several main claims are insufficiently supported: fair superiority over existing methods, necessity of wake-cone deletion, practical unbiasedness, the learning-dynamics explanation, and accuracy equivalence to default reasoning.
Excitement 2.5 / 5 The particular combination could be useful, but its incremental contribution over established counterfactual and likelihood-based credit is not isolated. The demonstrated task improvement is predominantly first-wave extraction.
Overall assessment 2 / 5 — Resubmit next cycle Substantial revisions are required before acceptance. This is the ARR meaning of 2, not a generic “weak reject” or “borderline” score.
Reproducibility 2 / 5 Missing prompts, question IDs, seed values, implementation versions, decoding settings, checkpoint identities, and prediction records combine with contradictory training-protocol descriptions.
Confidence 4 / 5 I checked the full manuscript, arithmetic, proofs, and primary reference sources. Confidence is limited by the absence of code, raw predictions, and run logs.

These interpretations follow the current ARR review form. In particular, 3 means Findings and 4 means Conference; neither is appropriate for the present version.
ACL Rolling Review

Area-chair recommendation: do not accept to the main conference in its current form. The deficiencies concern identification of the contribution and support for central claims, rather than merely presentation or an insufficient number of benchmarks.

3. Claim-by-evidence audit

Repeated claims are grouped where appropriate, with all relevant locations identified. Unless otherwise specified, Table 1 reports one training run per method, evaluated on 50 development and 300 held-out MuSiQue questions; Table 10 supplies three rollout seeds for revert credit, CCPO, and SHARP.

3.1 Abstract
Location and claim Evidence offered Verdict
p. 1, lines 2–6: agents share one GPU, decode in waves, reuse a prompt cache, and exchange cards. Runtime description in §2, pp. 2–3; one A800 80 GB stated on p. 5. No cache-on/off or serial/batched ablation. Supported as an implementation description; the individual sources of efficiency are not isolated.
p. 1, lines 7–10: published credit rules leave the swarm close to untrained accuracy. Table 1: development EM .26–.40 versus .34 untrained. On 300 held-out questions, several baselines reach .363–.383 versus .307 untrained. Four methods do not complete eight updates. Overstated. Supported for a short, particular training recipe on the development set, not as a general characterization of those methods.
p. 1, lines 11–13: centered team outcomes carry almost no signal once rollouts agree. Table 9: 7–14 of 16 task groups have identical binary outcomes for the applicable baselines. Proposition 2 provides a restricted SNR calculation. Partly supported. Identical outcomes give exactly zero sampled centered credit. The broader claim about expected gradient signal and actual neural optimization is not measured.
p. 1, lines 14–17: final-answer reward accepts unusable cards, causing the shared policy to drift toward relay-breaking sentences. Proposition 3; Table 1’s exact/sentence counts; Table 2’s score ablation. Partly supported. The behavior is observed, but the proposed shared-policy causal mechanism is not isolated from reward shaping, token weighting, or contextual policy differences.
p. 1, lines 17–18: “Both arise because the credit is computed apart from the runtime.” Interpretive argument in §3. Overstated. This is not an experimentally established common cause. Several compared methods already use runtime counterfactuals; the paper changes the score as well as the credit estimator.
p. 1, lines 19–23: remove each card and every card the wake records show it caused, then apply the acceptance rule when rescoring. Equations 5–6 and Algorithm 1. Partly supported. The intended algorithm is specified, but the cone definition conflicts with the multiple-trigger exception on p. 5, and wake ancestry is not the complete causal dependency graph.
p. 1, lines 24–25: credit is unbiased when nothing outside the consequences depends on the card. Proposition 1 and Appendix A, p. 11. Supported under the stated idealization, with frozen score/answerer and a reader-only score-function gradient. It does not establish unbiasedness of the implemented training update.
p. 1, lines 25–26: credit carries no outcome noise. Deterministic teacher forcing, §4.2; Equation 3 retains variance over the rest of the board. Supported only conditionally: no additional sampled terminal-answer noise given the recorded board. The credit and gradient remain random.
p. 1, line 26: it rewards cards the router uses. Exact-alias gate in Equation 5. Partly supported. The gate constrains the board-level answer event; a non-routing sentence can still receive positive marginal credit by changing the probability of an alias already present.
p. 1, lines 27–28: predictions were sealed before each training run. Tables 4–7 and Appendix E; local read-only files and timestamps are described. Partly supported. The ledger exists in the paper, but independent chronology is unverifiable; several predictions were calibrated after earlier runs.
p. 1, lines 29–31: readers produce exact spans more often than under every compared rule. Table 1: 9/20 woken holders versus at most 2/15–20; held-out MuSiQue roughly 29% versus 4%–19%; HotpotQA Table 11: 105/314 versus at most 23/232 on bridge questions. Supported for the reported point estimates and conditional populations. Confidence intervals and question-clustered comparisons are missing.
p. 1, line 32: both wake records and acceptance rule are necessary. Table 2: four reader-credit/score combinations on 300 questions, one run per arm. Overstated. There is no card-only deletion control, so the necessity of wake records is not tested. Single components also improve some metrics.
p. 1, lines 33–34: most gains arrive in the first wave. Development: wave-one improvement 12→20, full improvement 17→25. Held-out: wave-one 80→114, full 92→124. Supported. Indeed, the first-wave gain equals or exceeds the full-runtime gain.
p. 1, lines 34–37: matches default reasoning in a quarter of the time. p. 7: .413 versus .447 EM, difference approximately −.033, interval [−.09, +.03]; 1.36 versus 5.43 seconds. Overstated. The latency ratio is approximately correct; nonsignificance does not establish equal accuracy or noninferiority.
3.2 Introduction
Location and claim Evidence offered Verdict
p. 1, lines 39–46: parallel agents promise earlier answers and are easiest to run on one GPU when they share a model and cache. §2 architecture and reported wall times. Partly supported. Feasibility is demonstrated; “easiest” and the contribution of each systems choice are not tested.
p. 1, lines 47–53: matched-budget single agents can match multi-agent systems; debate can add little over voting. Tran and Kiela; Choi et al. Both references are real and broadly support the statements. Supported as qualified background, not a universal result. See reference audit below.
p. 1, lines 54–63: taxonomy of team, per-agent, critic, judge, and counterfactual credit. Cited method papers; Appendix B mappings. Mostly supported, but these are heterogeneous methods, not all instances of the same unbiased estimator or optimization objective.
p. 1, lines 64–72: sixteen readers and one answerer share a model/adapter and relay exact spans through routing. §2, pp. 2–3. Supported as the defined runtime.
p. 1, lines 73–80: untrained 17/50, default reasoning 23/50, six named baselines 13–20/50, relay fill at most 15%. Table 1: 17, 23; MAGRPO 17, CCPO 19, SHARP 20, MaxRL 16, Dr. MAS 13, MAPPO 14; largest fill 5/34 = 14.7%. Supported numerically, subject to training-horizon qualifications.
p. 1, lines 76–77; p. 2, line 120: methods compared “at equal optimizer steps.” §5 and Table 1 caption, contrasted with early stops and Fig. 2’s task schedule. Not supported as a universal statement. Four methods receive fewer updates, and two use a different question/rollout arrangement.
pp. 1–2, lines 81–85: four rollouts and 7–14 constant-outcome tasks per update. Table 9. Supported for the applicable group-based runs, not MAPPO and AT-GRPO, which use 64 tasks with one rollout according to Fig. 2.
p. 2, lines 85–89: gradient direction is unchanged, SNR tends to zero, and Adam converts this into short steps. Propositions 1–2, Adam citations, and Fig. 2. Partly supported theoretically; overstated empirically. The compared objectives differ, and no actual gradient SNR or Adam update is measured.
p. 2, lines 90–97: the answerer accepts sentences, the router requires exact spans, and the more frequent consumer determines the shared adapter’s behavior. Proposition 3; untrained woken holders: 2 exact and 6 sentence outputs among 18. Partly supported. The frequency observation does not establish the proposition’s required value inequality or neural gradient coupling.
p. 2, lines 98–106: runtime records identify everything a card caused and provide its counterfactual board. Wake graph, cone deletion, Appendix B audit. Overstated. The paper measures substantial effects outside the logged wake cone.
p. 2, lines 107–111: synchronized scoring rewards what the runtime uses, and “a sentence card earns nothing at any hop.” Equation 5 and its qualification on p. 4. Not supported. Equation 6 can assign nonzero, including positive, credit to a sentence that changes existing-alias probabilities.
p. 2, lines 111–115: no sampling noise; conditional unbiasedness; one prefill per posted card and no extra rollouts. §4.2:
𝑛
+
1
n+1 board scores for
𝑛
n cards, using the rollout adapter without gradient. Supported at the algorithmic level, with one shared factual score plus one deletion score per card. Alias branching and actual prefill work are insufficiently documented.
p. 2, lines 116–120: all seven registered predictions held, including exactly 25 answers. Table 4, T1–T7. Supported for the initial seven, but “all seven predictions registered for it” obscures later revert-specific failures.
p. 2, lines 121–123: 17→25/50 against 13–20 for ten methods, “two of which stopped early.” Table 1. Counts supported; early-stop count incorrect or misleading. Four methods did not reach eight updates.
p. 2, lines 124–127: 9/20 exact outputs versus at most two among 15–20; relay fill 24%. Table 1, including 6/25 fill. Supported numerically. The denominators are policy-dependent, so this is not a comparison on identical reader opportunities.
p. 2, lines 128–131: wave-one 20 versus 12; held-out .31→.41; .03–.15 over baselines. Table 7 G1–G3; Table 1: .307→.413, differences .030–.1467. Supported after rounding. Accuracy superiority over several leading methods remains statistically unresolved.
p. 2, lines 132–134: nine-billion-parameter model matches default thinking at one-quarter time; long thinking is more accurate. Model specification; p. 7 timing; p. 8: 63 versus 42 correct on the first 100 held-out questions. Mixed: model size and long-thinking accuracy supported; “matches” overstated. Long-thinking timing uses only 20 questions.
p. 2, lines 135–139: replacing both components leaves untrained accuracy, and only their combination teaches woken readers exact spans. Table 2: EM .320 versus .307 untrained; exact shares .30, .04, .15, .10 across the four arms. Overstated. The full combination is best in this run, but group+
𝑠
s
y
n
c
s
sync
​

already improves exact-span production. Neither equivalence to untrained accuracy nor necessity is established.
p. 2, lines 139–142: untrained mathematics swarm .44 versus direct-answer .35 on 94 questions. Table 3: 41/94=.436 versus 33/94=.351, difference interval [−.021, +.191]. Supported as reported point estimates. This is the short four-agent runtime, not trained revert credit or the sixteen-agent long runtime.
3.3 Contributions and conclusion
Location and claim Evidence offered Verdict
Contribution 1, p. 2, lines 144–148: explains why RL stalls on a concurrent single-GPU swarm. Propositions 2–3; Tables 1, 2, 9; Fig. 2. Overstated. Two plausible failure mechanisms in this implementation are described, but their sufficiency and generality are not established.
Contribution 2, p. 2, lines 149–154: proposes runtime deletion/rescoring, unbiased under closed reads, free of outcome noise, paying only usable cards. Equations 5–7; Proposition 1; Appendix A. Partly supported. The narrow algorithm is specified; its theoretical guarantees are conditional; the “only” assertion is false as written.
Contribution 3, p. 2, lines 155–159: ten methods and single-agent GRPO reimplemented on the same swarm at equal steps; theory tested with sealed predictions. Appendix B; Tables 1, 4–10. Partly supported. Implementations are described, but faithful reproduction, equal training exposure, and independently verifiable sealing are not established.
Conclusion, p. 8, lines 653–656: a one-GPU swarm is cheap to run and hard to train because external credit vanishes or rewards unusable cards. Runtime timing and common-recipe training results. Partly supported. This is a setting-specific empirical observation promoted to a general causal conclusion.
Conclusion, p. 8, lines 656–659: revert credit taught exact spans more often than ten rules, “as predicted.” Table 1; held-out diagnostics; prediction ledger. Supported for observed span rates; partly supported for prediction validation. This does not imply established accuracy superiority or validation of the proposed learning law.
3.4 Numerical matches and discrepancies

Most headline arithmetic is correct. The following should not be flagged as errors:

17
/
50
=
.34
17/50=.34,
25
/
50
=
.50
25/50=.50,
23
/
50
=
.46
23/50=.46.
6
/
25
=
.24
6/25=.24;
5
/
34
=
.147
5/34=.147, reasonably rounded to 15%.
92
/
300
=
.3067
92/300=.3067,
124
/
300
=
.4133
124/300=.4133, and their difference is .1067, reported as .107.
The held-out advantage over the ten baselines ranges from
9
/
300
=
.030
9/300=.030 to
44
/
300
=
.1467
44/300=.1467.
Mathematics:
41
/
94
=
.4362
41/94=.4362 and
33
/
94
=
.3511
33/94=.3511, rounded to .44 and .35 in the introduction.
Tables 4–5 total 64 successes among 80 scored predictions: 49/59 plus 15/21.
Table 7 totals 19/28.
Three-seed revert–CCPO difference is 46/900=.0511. Subtracting the separately rounded displayed means, .416−.364=.052, does not make the reported .051 erroneous.

Discrepancies requiring correction or explanation:

Early stops — p. 2 versus Table 1. “Two” conflicts with four incomplete methods: SHARP six updates, AT-GRPO six, COSAC three, C3 one before OOM.
Task/rollout schedule — §5 versus Fig. 2. “Every method follows the same fixed schedule of 16 training questions per update” conflicts with 64 distinct tasks × one rollout for MAPPO and AT-GRPO.
SHARP checkpoint — Tables 1 and 10. Table 1 specifies six updates; Table 10 says every SHARP seed is evaluated after four, while repeating the same seed-one scores. Identical scores at different checkpoints are possible, but the manuscript must identify them.
83-board audit — p. 15, lines 1036–1039. Neither .773 nor .875 can be a binary accuracy over 83 single-answer boards rounded to three decimals. The denominator or an unstated averaging procedure needs correction.
Mathematics question flow — p. 16. “133 … yield a question” is followed by pre-deduplication counts of 23 training + 108 held-out = 131. Two candidates disappear without explanation.
Prediction eligibility — Table 5 W2 and Appendix E. COSAC’s prediction is scored as a failure although the explanation says its range assumed six updates and the run stopped after three. That conflicts with the stated rule that predictions requiring unrun updates are “n/a.”

The timing ratio is not a proven arithmetic error: 1.36/5.43=.25046, while Table 7 reports .249. Unrounded times could reconcile this. Provide unrounded timing records; the substantive problem is the accuracy-equivalence claim.

4. Soundness of the experiments — R1 and R3
4.1 The baseline study tests adaptations under one recipe

Appendix B describes meaningful changes to the original methods:

Method Adaptation in the submission Why it matters
MAGRPO Four aligned trajectories replace the original recursive joint tree, p. 12. Changes sampling and interaction structure.
CCPO Per-reader margins with a solo answerer on an empty board as reference, p. 12. The topology-specific counterfactual needs explicit justification and validation.
SHARP Card checks provide the process term; masking follows this router, p. 13. Changes a component of the method’s reward construction.
Dr. MAS Initial content-rejection penalties caused collapse; later runs penalize format failures only, p. 14. Demonstrates how adaptation choices can determine baseline outcomes.
AT-GRPO Training selects a path; evaluation does not, p. 14. The relationship between training credit, selected paths, and evaluation behavior is underspecified.
LEAD-RL Uses the frozen 9B base as a rubric judge, p. 14. Judge capability and calibration become part of the adapted baseline.

These changes are not automatically illegitimate. A common-runtime study necessarily adapts methods. But “tested on toy cases on the CPU”—p. 12, lines 967–969—does not establish faithful behavior, and the paper provides no original-setting reproduction or comparable implementation-validation results.

The source methods also differ materially. CCPO is explicitly an optimizer-agnostic credit construction; SHARP combines global, marginal, and process rewards under a shared policy. Collapsing them into one uniform loss and schedule is a particular experimental choice, not proof that their published configurations fail.
arxiv.org
+1

The common learning rate, no-KL objective, token-summed loss, and eight optimizer steps per batch are not demonstrably fair tuning. The paper’s own Table 8 undermines the argument for fixing that recipe:

AT-GRPO scores .38 with one optimizer step per update, versus .28 in Table 1.
LEAD-RL also scores .38 versus .28.

These are not controlled proof that additional steps caused degradation, but they show that the selected common schedule is consequential and is not uniformly favorable.

4.2 Equal steps and equal compute answer different questions

The protocol stops after eight updates or four GPU-hours, whichever occurs first. It therefore mixes:

performance at a fixed optimization horizon;
performance within a fixed compute budget;
behavior of incomplete or memory-failing implementations.

A four-hour comparison is valid as an engineering comparison, provided costs are fully counted. It cannot simultaneously be described as an equal-64-step comparison.

C3’s OOM after one update and COSAC’s three-update result should not support a claim that their credit mechanisms intrinsically stall. They establish what these implementations achieved under this memory and time constraint.

The three-seed comparison does not remove this problem: revert reaches eight updates, CCPO seed three reaches six, and SHARP is reported at four. Report both accuracy versus optimizer steps and accuracy versus GPU-hours, with checkpoint identities and total cost.

4.3 Revert credit has richer feedback, not additional hidden annotations

The gold aliases are already used by EM. The manuscript explicitly acknowledges their use, so this is not evidence of undisclosed label leakage.

Nevertheless, revert credit receives more informative feedback than a sampled binary outcome:

teacher-forced probabilities of known correct strings;
an exact-gold-alias presence gate;
individualized per-card differences;
one additional reverted-board score per card;
a changed answerer objective under Equation 7.

Thus Table 1 changes the objective, feedback density, and credit estimator together. It cannot isolate an advantage due solely to variance reduction or wake records.

Table 2 is a useful partial control, but its interpretation needs correction:

“Ungated” remains a deterministic gold-answer probability. It is not a binary outcome reward.
Every arm trains the answerer with Equation 7. The factorial experiment varies reader credit and reader score while retaining synchronized answerer training.
Group versus revert does not isolate cones. It changes shared team credit into individualized deletion credit. A card-only deletion baseline is missing.
“Only together” is too strong. Group+
𝑠
s
y
n
c
s
sync
​

produces a .15 woken exact share, compared with approximately .04 untrained.
“The gains add” is not demonstrated. The observed EM interaction is
.420
−
.400
−
.370
+
.320
=
−
.030.
.420−.400−.370+.320=−.030.
The two individual gains sum to .13, while the combined gain is .10. This may be consistent with additivity within uncertainty, but the paper does not report that uncertainty.

Report scoring calls, prefill tokens, generated tokens, peak memory, and complete GPU-hours. “One extra prefill per card” should also specify how multiple aliases are scored and whether their branches share computation.

4.4 The dominant result is first-wave extraction

The central arithmetic is:

Evaluation First-wave gain from training Full-runtime gain Additional answers from later waves: untrained / trained
MuSiQue development, 50 20−12 = 8 25−17 = 8 5 / 5
MuSiQue held-out, 300 114−80 = 34 124−92 = 32 12 / 10

This does not show that later-wave collaboration causes the accuracy improvement. Improved span extraction is established more clearly than improved end-to-end relay reasoning.

The relevant missing control is training a one-wave system with the same synchronized score, not merely reading out a multi-wave-trained model after wave one. A second essential control is deleting only the card versus deleting its wake cone.

Also, relay fill and woken-holder accuracy condition on populations changed by the policy. Revert credit changes which questions still need a relay and which readers wake. On HotpotQA, 314 woken outputs arise from 235 bridge questions, so outputs cannot be treated as independent observations. Report unconditional per-question outcomes and resample at the question level.

4.5 Statistical interpretation

The paired bootstrap over questions is an appropriate starting point. Its limitations are:

Fifty questions provide coarse resolution. The main development improvement over untrained is +.16 with interval [.02, .30].
Against CCPO and SHARP, the development intervals cross zero.
The same 50 questions support numerous comparisons, predictions, probes, and interpretation choices.
Bootstrap replication counts, exact resampling procedure, raw paired outputs, and an explicit confirmatory-comparison policy are missing.
Exact-span and relay differences—the mechanism claims carrying the paper—lack comparable uncertainty estimates.

The 300-question evaluation is more informative. It supports improvement over the untrained swarm, but it does not resolve all leading baseline comparisons.

The three-seed interval is particularly easy to over-read. Appendix B says it averages each question across seeds and then resamples questions. This estimates uncertainty over questions conditional on those three models; it does not fully represent training-seed uncertainty. Moreover, the seeds change rollout sampling only, retaining the same training-question schedule.

The manuscript also says “Every checkpoint is also evaluated on 300 held-out questions” on p. 5. Clarify whether these evaluations affected checkpoint choice, method changes, or later predictions. Being excluded from gradient training does not by itself make a set an untouched final test.

4.6 Gold hops, task coverage, and mathematics

The paper consistently says gold hop annotations are used for analysis only. The non-hop-card deletion experiment is an oracle diagnostic, not a deployed runtime. I find no basis in the submission for alleging hop-label training leakage.

The actual scope is:

one base model;
MuSiQue as the main training task;
HotpotQA as a second trained task for five methods;
research mathematics with untrained runtimes only.

HotpotQA does not confirm accuracy superiority: revert is .500, MAGRPO .503, SHARP .520, and MaxRL .500; default single-agent thinking is .577. Revert’s improvement over untrained is +.047 with interval [−.003, .097]. It confirms the span-format behavior more clearly than a task-accuracy advantage.

The mathematics section should not support the RL contribution. Table 3’s .436 versus .351 difference is statistically unresolved, 69/94 values were already known before the source manuscripts, and only 25 are classified as new. The sixteen-agent long-runtime comparison is confined to 14 training-side questions; its held-out cells are blank.

The heading “On research mathematics a direct answer mostly recalls”—p. 8, line 585—is not established by known/new stratification. A value’s prior publication does not show that the model recalled it. The unusually poor default-thinking result—0/14 and 6/94—also requires a parser, truncation, and checker audit.

4.7 Timing

Fresh engines per checkpoint and same-session held-out timing address a real concern identified by the authors. However, the paper does not adequately specify:

engine/software versions and precision;
warmup and cache state;
timed question counts and repetitions for each comparison;
inclusion of initialization, serialization, routing, and prefill;
decoding settings and output limits;
latency distributions rather than a single mean.

Development single-agent references were timed in another session despite observed engine-age effects up to 2.5×. Long-thinking accuracy uses 100 questions, but its timing uses 20. Those distinctions must accompany the corresponding speed claims.

The defensible statement is:

On the reported held-out evaluation, the trained swarm was approximately four times faster, with 3.3 percentage points lower observed EM and an inconclusive paired accuracy difference.

To retain “matches,” define an acceptable noninferiority margin before evaluating and show that the confidence interval excludes a larger deficit. The present interval permits about a nine-point deficit.

4.8 Are the sealed predictions genuine tests?

The PDF does not establish that they are independently verifiable prospective tests. It also does not establish that they were fabricated afterward.

A local read-only file and timestamp can document an internal workflow, but they are not an immutable external record. The submission lacks the files, hashes, full dates, run-start records, and chronological logs needed to audit the claim.

Further qualifications:

T1–T7 all pass, but the later revert-specific R1–R8 set passes only four of eight.
Some predictions were formed after earlier runs or before only a final readout.
The log-odds slope was fitted on completed runs.
Many predictions concern correlated measurements of the same models and questions.
Broad judgment intervals have no stated null calibration.
Several controlled predictions in Table 6 fail.

The correct description is a reported sequential prediction ledger whose chronology cannot be independently checked from the submission, not decisive confirmation of the theory.

5. Theory — R2
5.1 Proposition 1: unbiasedness under closed reads

Locations: pp. 3–4, Proposition 1; proof p. 11.

The conditional-baseline proof is correct. With

𝑔
𝑖
=
∇
𝜃
log
⁡
𝜋
𝜃
(
𝑎
𝑖
∣
𝑜
𝑖
)
,
𝑏
𝑖
=
𝑠
(
𝐵
∖
𝐶
(
𝑖
)
)
,
g
i
​

=∇
θ
​

logπ
θ
​

(a
i
​

∣o
i
​

),b
i
​

=s(B∖C(i)),

conditional independence gives

𝐸
[
𝑏
𝑖
𝑔
𝑖
∣
𝐻
]
=
𝐸
[
𝑏
𝑖
∣
𝐻
]
𝐸
[
𝑔
𝑖
∣
𝐻
]
=
0.
E[b
i
​

g
i
​

∣H]=E[b
i
​

∣H]E[g
i
​

∣H]=0.

The appendix explicitly holds the answerer fixed, and the proposition says “through the readers.” It would therefore be unfair to reject the theorem merely because the deployed model shares parameters.

However, the theorem is largely an application of the standard action-independent-baseline identity. Its substantive assumption is exactly the property needed to make the proposed deletion baseline valid.

It does not prove unbiasedness of the complete training procedure:

The deployed score depends on the shared adapter.
Earlier answerer decisions to request another wave affect subsequent states, but receive zero credit—p. 5, lines 384–385.
Repeated clipped PPO updates are not the original on-policy score-function estimator; the paper acknowledges this on p. 4.

The cone also needs a consistent definition. On p. 3, lines 205–207, it includes descendants reached through a wake link. On p. 5, lines 366–368:

“A card written by a reader that two cards woke stays in both reverted boards, since either card alone would have woken that reader.”

That exception changes the object from ordinary reachability. Specify recursive removal when all a reader’s triggers disappear, including an ancestor whose cone contains both triggers. Retaining a reader also does not imply its output would remain unchanged after one trigger or readable card disappears.

Practical violations are substantial:

22.7% of readers not woken by the removed card change their next-wave output.
13% of cards have a suppressed duplicate that a true rerun would readmit.
On duplicate cases, sign agreement is only about 50%.
Changes to the answerer’s stopping decision are acknowledged but not separately quantified.
The favorable audit uses 88 cards with nonzero rerun credit, reporting 92% sign agreement and Spearman .84.

The relevant bias is

𝐸
[
𝐴
𝑖
𝑔
𝑖
]
−
𝐸
[
𝑠
(
𝐵
)
𝑔
𝑖
]
=
−
𝐸
[
𝑏
𝑖
𝑔
𝑖
]
.
E[A
i
​

g
i
​

]−E[s(B)g
i
​

]=−E[b
i
​

g
i
​

].

Sign agreement and rank correlation do not bound this quantity. Excluding zero-effect reruns also omits cases where approximate credit spuriously rewards a truly irrelevant card.

Therefore “Closed reads hold approximately”—p. 15—is not established. The paper has demonstrated an approximation with measurable violations, not measured approximate unbiasedness.

5.2 Proposition 2: signal-to-noise bound

Locations: p. 4, Equations 2–3; proof p. 11.

The algebra is correct under the stated binary-class, fixed-state, independence assumptions. For

𝑋
=
𝐴
(
1
[
𝑎
=
𝑐
]
−
𝑝
)
,
X=A(1[a=c]−p),

the expected gradient is
𝑝
(
1
−
𝑝
)
Δ
p(1−p)Δ. Under reversion, the stated moments give

Var
⁡
(
𝑋
)
=
𝑝
(
1
−
𝑝
)
2
[
(
1
−
𝑝
)
Δ
2
+
𝜏
2
]
,
Var(X)=p(1−p)
2
[(1−p)Δ
2
+τ
2
],

which yields Equation 3.

The problems are in applicability and interpretation:

The experimental objectives are different. Binary EM and the gated probability score are not automatically estimators of the same return. Thus “same expected gradient, different noise” does not characterize the main comparison.
The baseline independence is restrictive. An included group mean depends on the sample’s own outcome; it can be related to leave-one-out centering under independent rollouts, but that requires care. Paired counterfactual methods can also share randomness with the factual outcome and are not all covered by the same bound.
The result is for a scalar binary decision. It is not a theorem about shared neural parameters, variable-length token losses, clipping, or eight AdamW steps.
The asymptotic claim needs qualification. The ratio uses an upper bound on outcome-credit SNR, not an exact general sample-complexity expression. The stated
1
/
(
1
−
𝑝
)
1/(1−p) scaling also needs positive fixed
𝜏
2
τ
2
; when
𝜏
2
=
0
τ
2
=0 and
𝜎
∅
2
>
0
σ
∅
2
​

>0, the displayed ratio instead grows as
1
/
(
1
−
𝑝
)
2
1/(1−p)
2
.
The predicted quantities are not measured. There are no fixed-state estimates of
𝑝
,
Δ
,
𝜎
𝑐
2
,
𝜎
∅
2
,
𝜏
2
p,Δ,σ
c
2
​

,σ
∅
2
​

,τ
2
, or actual gradient means and variances.

The sentence on p. 4, lines 300–304,

“Adam scales each coordinate’s step by the running ratio of the gradient’s mean to its spread … so at equal steps the low-noise rule moves the policy further along the same expected direction,”

is too strong. Adam uses a second-moment estimate; expectations of ratios are not ratios of expectations, and coordinatewise preconditioning can change the vector direction. At most, this is a stationary single-coordinate heuristic.

Table 9 verifies the arithmetic fact that constant-outcome groups receive zero centered credit. Figure 2 does not measure SNR and cannot validate the quantitative explanation.

5.3 Proposition 3: aliasing

Locations: p. 4, Equation 4; proof p. 11.

The softmax-gradient identity is correct for the toy model: a common logit vector, fixed role weights and action values, and
𝑄
𝜎
2
=
𝑄
∅
2
Q
σ
2
​

=Q
∅
2
​

.

Its connection to the actual model is not established:

Sharing parameters does not imply identical logits in different observations.
Readers see different evidence, boards, and wake values, which can reveal contextual roles.
The role weights, conditional action values, and cross-role gradient coupling are not measured.
The verbal two-choice description implicitly needs additional inferior actions to generate the proposed preference between equally useful outputs.

The explanation that the first bracket becomes negative when sentences are more frequent and nearly as useful is not a sufficient condition. For example,

𝜋
𝑒
=
.30
,
𝜋
𝜎
=
.69
,
𝜋
∅
=
.01
,
𝑄
𝑒
1
=
1
,

𝑄
𝜎
1
=
.99
,

𝑄
∅
1
=
0
π
e
​

=.30,π
σ
​

=.69,π
∅
​

=.01,Q
e
1
​

=1, Q
σ
1
​

=.99, Q
∅
1
​

=0

gives
𝑉
1
=
.9831
V
1
=.9831, and the bracket is

.30
(
1
−
.9831
)
−
.69
(
.99
−
.9831
)
=
+
.000309.
.30(1−.9831)−.69(.99−.9831)=+.000309.

The exact inequality printed in the proposition is valid; the qualitative paraphrase and 6-versus-2 output counts do not establish it.

The claimed repair is also overstated. Consider a board already containing the exact alias Paris. A sentence card that wakes nobody increases the probability of ANSWER: Paris from .6 to .9. Equation 6 gives that sentence +.3 credit.

This directly contradicts:

“a sentence card earns nothing at any hop” — p. 2, lines 109–111.

The manuscript itself supplies the missing condition on p. 4:

“If it also leaves the answerer’s probability of the aliases already on the board unchanged…”

That assumption must not disappear from the abstract and contribution statements.

There is a related overclaim about off-board answers. When no accepted alias is on the board, Equation 7 gives zero credit to every answer; it does not penalize correct off-board guesses. The observed 6/39→0/19 compares different conditional task sets. It does not establish that the same answerer has learned to “stop guessing.”

5.4 Equation 1 and the cumulative log-odds law

Equation 1 is the law of total probability:

E
M
=
𝑃
(
𝐿
)
𝑞
𝐿
+
[
1
−
𝑃
(
𝐿
)
]
𝑞
¬
𝐿
.
EM=P(L)q
L
​

+[1−P(L)]q
¬L
​

.

It is correct bookkeeping, not a learning-dynamics theorem. Predictive content requires independently forecasting its components.

Appendix E, p. 17, defines a normalized within-rollout credit statistic, sums it into
𝐶
𝑘
C
k
​

, and predicts log-odds change as
0.64
𝐶
𝑘
0.64C
k
​

, explicitly:

“with the slope fitted on the runs already finished.”

This is a calibrated empirical predictor. No proof connects it to the actual shared-network AdamW dynamics.

The paper contains evidence against a general law:

Group-shared credit has
𝑅
𝑤
=
0
R
w
​

=0 by definition, yet group+
𝑠
s
y
n
c
s
sync
​

increases exact share by .102.
Table 6 reports held-out linear-fit
𝑅
2
=
−
.27
R
2
=−.27 and a class-level
𝑅
2
=
−
1.32
R
2
=−1.32.
Random-sign credit produces a +.17 exact-minus-sentence drift.
Shuffled-credit and one-versus-eight-step predictions fail.
LEAD-RL’s fitted slope is −.50, despite the positive prediction.

The statement that the law “held” because the mean residual was −.17 within ±.25 is not persuasive. Signed residuals can cancel, and small changes make weak criteria easy to satisfy. Report prospective prediction error, calibration, and comparisons with zero-change or persistence baselines.

Theory assessment: the propositions are mostly correct narrow identities; the claimed explanatory theory of the implemented training process is not validated.

6. References and novelty — R4
6.1 Bibliography audit

I found a source for all 44 entries. I did not find grounds to describe any entire reference as fabricated or nonexistent.

“Confirmed” below means the work and cited author/title/year/publication combination could be matched, allowing ordinary capitalization and punctuation differences. Titles are abbreviated for readability. Version qualifications follow the table.

# Printed entry Publication and audit
1 Bai & Eisner, Prompt Choreography Confirmed: TACL 14:253–270, 2026.
ACL Anthology

2 Balles & Hennig, Dissecting Adam Confirmed: ICML 2018.
arxiv.org

3 Balunović et al., MathArena Confirmed: arXiv, 2025. Duplicate arXiv information in the bibliography is cosmetic.
arxiv.org

4 Ben-Gal & Tong, Marginal-Contribution Policy Gradients… Confirmed, with name-metadata variation: arXiv, 2026. Abstract lists Stela Tong; HTML lists Yunjin Tong.
arxiv.org
+1

5 Bian et al., TokenDance Confirmed: arXiv, 2026.
arxiv.org

6 Chen et al. 2026a, Verifiable Information Rewards Confirmed: arXiv, 2026.
arxiv.org

7 Chen et al. 2026b, The Trace Is the State Confirmed: current arXiv version, 2026; earlier versions had a different title.
arxiv.org

8 Choi et al., Debate or Vote Confirmed: NeurIPS 38, 2025. Proceedings use Xiaojin Zhu, rather than the bibliography’s Jerry Zhu; normalize to the cited record.
proceedings.neurips.cc

9 Deshmukh et al., COSAC Confirmed: 2026; current author-posted record identifies NeurIPS 2026.
arxiv.org

10 Feng et al., Dr. MAS Confirmed: NeurIPS 2026.
arxiv.org

11 Foerster et al., Counterfactual Multi-Agent Policy Gradients Confirmed: AAAI 2018; arXiv first posted in 2017.
arxiv.org

12 Han & Zhang, Blackboard Architecture Confirmed: arXiv, 2025.
arxiv.org

13 Hu et al., LoRA Confirmed: ICLR 2022; preprint 2021.
arxiv.org

14 Izacard et al., Atlas Confirmed: JMLR 24(251):1–43, 2023.
jmlr.org

15 Kingma & Ba, Adam Confirmed: ICLR 2015.
arxiv.org

16 Kwon et al., PagedAttention Confirmed: SOSP 2023. Minor omitted middle initial in Joseph E. Gonzalez.
arxiv.org

17 Li et al. 2026a, PrefixFlow Confirmed: 2026 preprint. Citing the preprint remains valid despite later publication metadata.
arxiv.org

18 Li et al. 2026b, SHARP Confirmed: arXiv, 2026.
arxiv.org

19 Li et al. 2026c, CCPO Confirmed: arXiv, 2026.
arxiv.org

20 Lin et al., MAS-Gate Confirmed: authors, title, and 2026 arXiv record.
arxiv.org

21 Liu et al. 2026, LLM Collaboration… Confirmed: AAAI 2026, pp. 32150–32158. The conference record has the four cited authors; a later arXiv record includes Tianle Chen. Pin the version used.
ojs.aaai.org
+1

22 Liu et al. 2025a, Understanding R1-Zero-Like Training Confirmed: arXiv, 2025.
arxiv.org

23 Liu et al. 2025b, Prefix Grouper Confirmed: arXiv, 2025.
arxiv.org

24 Mei et al., Global Convergence Rates of Softmax Policy Gradient Confirmed: ICML 2020.
arxiv.org

25 Meng et al., Calibrated Counterfactual Replay Confirmed: arXiv, 2026.
arxiv.org

26 OpenAI, openai/math Confirmed repository/resource: current catalogue reports 736 manuscripts in 376 families. The manuscript’s exact pinned snapshot was not independently materialized in this review.
openai/math · GitHub

27 Qwen Team, Qwen3.5-9B Confirmed model resource: official model card.
Hugging Face

28 Schulman et al., Proximal Policy Optimization Algorithms Confirmed: arXiv, 2017.
arxiv.org

29 Sha et al., Octopus Current author report confirmed; exact arXiv version needs pinning. The current project matches the cited three authors/title, while an indexed earlier record differs.
shatianming5.github.io
+1

30 Shao et al., DeepSeekMath Confirmed: arXiv, 2024.
arxiv.org

31 Tajwar et al., Maximum Likelihood Reinforcement Learning Confirmed: ICML 2026. It is a general RL method, not inherently a multi-agent method.
arxiv.org

32 Tran & Kiela, Single-Agent LLMs Outperform Multi-Agent Systems… Confirmed: arXiv, 2026.
arxiv.org

33 Trivedi et al., MuSiQue Confirmed: TACL 10:539–554, 2022.
ACL Anthology

34 Wang et al., Tree Training Confirmed: first posted 2025; subsequently revised.
arxiv.org

35 Wolpert & Tumer, Optimal Payoff Functions for Members of Collectives Confirmed: Advances in Complex Systems 4(2–3):265–279, 2001.
jmvidal.cse.sc.edu

36 Wolpert & Tumer, Collective Intelligence, Data Routing and Braess’ Paradox Confirmed: JAIR 16:359–387, 2002.
jair.org

37 Wu et al., From Delegation to Coordination Confirmed: arXiv, 2026.
arxiv.org

38 Yang et al. 2026, Wrong but Useful Confirmed: arXiv, 2026.
arxiv.org

39 Yang et al. 2018, HotpotQA Confirmed: EMNLP 2018, pp. 2369–2380.
ACL Anthology

40 Ye et al., KVCOMM Confirmed: NeurIPS 38, 2025.
proceedings.neurips.cc

41 Yu et al. 2022, Surprising Effectiveness of PPO… Confirmed: NeurIPS 2022 Datasets and Benchmarks. That track designation is not an error.
arxiv.org

42 Yu et al. 2025, DAPO Confirmed: arXiv, 2025.
arxiv.org

43 Zeng et al., Workflow, Scale, and Policy-Sharing Tradeoffs Confirmed: arXiv, 2026.
arxiv.org

44 Zhao et al., Stronger-MAS Confirmed: ICLR 2026; preprint first posted in 2025.
arxiv.org

What remains unconfirmed: no whole work, but the exact version underlying the Octopus citation and comparison is unresolved. The Ben-Gal/Tong and MAGRPO records also demonstrate why implementation citations need explicit versions. These are metadata/version issues, not evidence of invented scholarship.

6.2 Contribution-by-contribution novelty
Contribution 1: explaining stalled training — partly done

The three closest papers are:

DAPO: An Open-Source LLM Reinforcement Learning System at Scale — arXiv, 2025. Identical-reward groups producing zero relative advantage and the need to address such groups are already established.
Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs — arXiv, 2026. Already studies contribution signals that preserve expected gradients while changing variance, with direct gradient-noise measurements.
When Does Multi-Agent RL Improve LLM Workflows? Workflow, Scale, and Policy-Sharing Tradeoffs — arXiv, 2026. Already studies shared policies, role specialization, workflow structure, and single-agent controls.
arxiv.org
+2

The specific exact-span-versus-sentence conflict induced by this router may be a distinct diagnostic example. The defensible contribution is diagnosing this implementation, rather than discovering a general explanation for multi-agent RL failure.

Contribution 2: revert credit — partly done; exact combination not found

The closest three methodological precedents are:

Prior work What is already done What differs
Collective Intelligence, Data Routing and Braess’ Paradox — Wolpert & Tumer, JAIR, 2002 Difference utility obtained by clamping an agent’s effect set on a recorded trajectory; explicitly distinguishes this from rerunning dynamics. Revert uses logged LLM wake descendants as an approximate effect set and adds an answer-alias gate.
Atlas: Few-shot Learning with Retrieval Augmented Language Models — Izacard et al., JMLR, 2023 §2.2.4 uses leave-one-out gold-output likelihood to score retrieved documents without generating a new answer. Atlas trains a retriever; revert trains generated messages and deletes descendants.
The Trace Is the State: Exact Credit Assignment for LLM Agent Teams — Chen et al., arXiv, 2026 Counterfactual message substitution and downstream continuation for training LLM teams. C3 reruns downstream behavior; revert freezes retained outputs and trades causal fidelity for cost.

These are direct conceptual and computational precedents.
jair.org
+2

Several additional subclaims are already done:

COMA supplies the classical action-marginalizing counterfactual baseline.
CCPO and SHARP already use agent-removal or marginal-contribution signals for LLM-team training.
MAS-Gate already combines reference-answer likelihood changes with graph-based downstream information.
arxiv.org
+3

I did not find the precise combination of a logged wake-cone deletion, this exact-alias gate, and shared-adapter reader training in an earlier paper. That is the plausible narrow novelty. The missing card-only and matched-score controls prevent the paper from showing that this combination matters.

A relevant omitted paper is Agents that Matter: How Subtle Choices Shape Agent Attribution in Multi-Agent Systems — Lu, Huang, Lin, and Lee, arXiv, 2026. It formalizes how the intervention protocol and target metric determine attribution, directly relevant to the difference between deleting recorded messages and executing a genuine counterfactual. It studies attribution and prompt optimization rather than this shared-adapter RL update.
arxiv.org

Contribution 3: common baseline implementation and sealed tests — not found in this exact form

I did not find another paper reproducing this exact comparator set in this exact swarm. The closest empirical precedents are Dr. MAS—NeurIPS 2026; Zeng et al.’s workflow/policy-sharing study—arXiv 2026; and Ben-Gal and Tong’s contribution-gradient study—arXiv 2026, linked above. They already provide systematic training comparisons, and the latter includes prospective training tests.
arxiv.org
+2

The new empirical artifact could be a contribution. Its value depends on faithful implementations and auditable protocols, both currently incomplete. Sealing predictions is not by itself a new learning method.

Shared-model training on one GPU — partly done

The closest works are:

Octopus: One Brain, Many Branches—Learning Multi-Agent Collaboration through Shared KV Memory — technical report, 2026. A shared backbone runs and learns across branches over shared memory. The project page does not establish that its entire training run used one GPU.
LOCAL: Enabling Learning On-device Contiguously for Agent LLMs — Liu et al., arXiv, 2026. An omitted systems precedent: a multi-agent runtime combining inference, adaptation, and cache management on one 24 GB GPU with 7B-class models. It studies scheduling and serving/learning coexistence rather than this cooperative credit objective.
Ben-Gal and Tong, above — arXiv, 2026. Explicitly reports multi-agent learning jobs on one A40 48 GB, but with separate adapters rather than this single shared adapter.
shatianming5.github.io
+2

The older Coevolving with the Other You: Fine-Tuning LLM with Sequential Cooperative Multi-Agent Reinforcement Learning—Ma et al., NeurIPS 2024—also precedes the broad multi-agent LLM-training theme, although its pioneer and observer are separate policies.
papers.nips.cc

The paper should claim its specific architecture and measured tradeoff, not novelty of shared-model agents, one-GPU learning, or counterfactual credit individually.

7. Clarity and writing

Figure 1 is missing. On p. 3 it is a blank rectangle containing “Figure 1 (framework figure)”. Its caption describes a diagram that is not present.

“Cone” has incompatible definitions. The reachability definition on p. 3 and multiple-trigger exception on p. 5 require a worked example and precise recursive algorithm.

“Acceptance rule” conflates different operations. The paper moves among admitting a value from a reader’s evidence, suppressing duplicates, waking another reader by substring match, and admitting a gold alias into the score. These are distinct rules.

The key predictive statistic is defined too late. “Within-rollout credit” drives the interpretation on p. 7, but
𝑅
𝑤
R
w
​

, its normalization, and
𝐶
𝑘
C
k
​

are not defined until Appendix E on p. 17.

Controlled-test tables lack sufficient units and populations. Table 6 reports movements such as +1.08 and +2.05 without making the scale immediately clear. These cannot be raw probability-share changes. State the quantity, unit, number of probe cells, and sampling procedure.

Figure 2 supports a narrower statement than the surrounding prose. It plots wave-one holder behavior on changing training batches. It does not plot woken-holder behavior, fixed-probe learning, or gradient SNR. The discussion highlights updates 3–7 while the final point drops sharply; a fixed probe is needed to interpret that change.

Table 1 combines incompatible sample scopes. Its rows mix complete and incomplete training; long-thinking accuracy uses the first 100 held-out questions; timing uses 20 questions for long thinking and different session arrangements elsewhere. The footnotes carry too much essential information.

Table 3 and §5 describe different mathematics runtimes. The populated short-swarm result uses four agents and three rounds; the elaborate sixteen-agent setup has unfilled held-out cells. Identify the evaluated runtime before describing budgets for unevaluated configurations.

The prediction tables precede their derivation by several pages. Tables 4–7 interrupt Appendix B, while the explanation is in Appendix E. Organize the ledger and its definitions together.

Several sentences are slogan-like or padded. Style cannot establish machine authorship, but the following read as promotional repetition:

“Both arise because the credit is computed apart from the runtime.” Abstract, p. 1.
“Revert credit lets the runtime compute it.” Abstract, repeated in the introduction.
“The wake records and the acceptance rule each do one part.” p. 7 heading.
“A swarm of agents on one GPU is cheap to run and hard to train.” p. 8 conclusion.

Replace them with the concrete operation and the measured scope. More seriously, “The analysis predicted the training outcomes before the runs”—p. 6 heading—should distinguish initial predictions, later calibration, and failed controlled tests.

8. Ranked action list

GPU estimates below are extrapolations from the paper’s reported costs—approximately .84 hours for one eight-update revert run, 3.1 hours for one CCPO run, and 3.2–3.3 hours for four SHARP updates. They are per experiment, not a claim that the entire revision fits within 48 GPU-hours.

(a) Must fix for acceptance
Rank and location Problem and concrete fix Classification and 48-hour feasibility Outcome that would change my score
1. Abstract, introduction, §§3–4 Correct “sentence earns nothing,” “pays only,” and practical unbiasedness. State the frozen-score, reader-only theorem; distinguish approximate deletion and clipped training. Define multi-trigger cones consistently. Text only. Necessary for soundness, but wording changes alone do not lift Overall above 2.
2. §5, Tables 1/8/10, Fig. 2 Reconcile task schedules and checkpoints; compare revert, CCPO, and SHARP at genuinely equal 64-step horizons with three seeds, while separately reporting fixed-compute curves. Include justified learning-rate/epoch choices. Needs new experiments. Yes, approximately 35–45 GPU-hours from scratch for the core comparison; less if valid checkpoints can be resumed. Repeating all ten methods may exceed 48 hours. A stable advantage against completed, reasonably tuned alternatives would support Overall 3. If the advantage disappears, retain an efficiency/recipe claim rather than broad algorithmic superiority.
3. Table 2; central method contribution Hold
𝑠
s
y
n
c
s
sync
​

, answerer update, task schedule, and optimization fixed. Compare group credit, card-only deletion, and wake-cone deletion across three seeds. Needs new experiments. Yes, roughly 8–15 GPU-hours. A reliable cone-specific gain in unconditional task performance would support the claimed runtime contribution. Equal results would substantially narrow novelty.
4. §6 first-wave results Train a one-wave synchronized-score system under matched compute. Compare it with the full trained runtime; distinguish extraction improvements from relay improvements. Needs new experiments. Yes, probably under 8 GPU-hours. A reproducible full-runtime advantage would support collaborative-reasoning claims. Matching one-wave performance would require reframing the paper around parallel extraction.
5. Proposition 1 and p. 15 audit Sample 200–500 interventions before inspecting their effects, including zero-effect, duplicate, multi-trigger, and stop-changing cases. Compare deletion credit with actual NONE reruns; report magnitude error and aggregate gradient direction/error. Needs new experiments. Yes, an audit and a few short variants should fit within roughly 5–10 GPU-hours. Small gradient error with preserved gains would support a useful approximation. Current sign correlation is insufficient; large systematic error defeats approximate-unbiasedness claims.
6. Proposition 2 and Fig. 2 Compare sampled and deterministic credit for the same reward on fixed states. Estimate class effects, credit/gradient variance, and actual update behavior. Needs new experiments. Yes, approximately 2–6 GPU-hours, depending on gradient logging. Evidence of similar gradient means and the predicted variance advantage would substantiate the mechanism. A reward-shaping effect alone requires a different explanation.
7. “Sealed predictions,” Tables 4–7 Provide existing immutable records, dates, hashes, run-start metadata, and all predictions, or explicitly downgrade the claims to an unaudited sequential analysis. Correct eligibility inconsistencies. Text only, including release of existing artifacts. Restores interpretability; does not independently establish predictive validity.
8. Entire experimental specification Supply prompts, question IDs, schedules, seed integers, decoding settings, LoRA targets/precision, code/version hashes, exact checkpoints, and raw per-question predictions. Correct the four accounting discrepancies. Text only, using existing records. Could raise Reproducibility to 3–4 and remove major uncertainty about what was compared.
(b) Should fix
Rank and location Problem and concrete fix Classification and 48-hour feasibility Outcome that would change my score
9. Tables 1/2/10/11 Reanalyse question-clustered relay/exact-span outcomes; separate question uncertainty from seed variation; identify confirmatory versus exploratory comparisons. Text only for reanalysis of existing outputs. Stable effects under appropriate uncertainty strengthen the mechanism claims; wider intervals should narrow them.
10. HotpotQA, Appendix C Repeat revert and the strongest alternative at equal horizons with multiple seeds. Evaluate final accuracy and unconditional relay success. Needs new experiments. Yes, approximately 20–30 GPU-hours for a focused comparison. A second-task benefit beyond formatting would materially improve the main-conference case.
11. p. 7 efficiency headline Replace “matches” with the observed accuracy/latency tradeoff. If equivalence is retained, predefine a noninferiority margin and evaluate enough untouched questions. Text only for the correction. A retained equivalence claim needs new experiments, likely under 10 GPU-hours for a focused inference study at reported speeds. A confidence interval excluding a meaningful deficit would justify “matches”; otherwise it should remain a tradeoff claim.
12. Timing protocol Randomize method order, repeat fresh-engine timing on identical questions, disclose warmup/cache state, and report median/tail latency plus token counts. Needs new experiments. Yes, likely under 4 GPU-hours. Stable speedup would substantiate efficiency independently of session artifacts.
13. Proposition 3 and off-board answers Evaluate trained and untrained answerers on identical boards; measure positive credit to non-routing sentences and cross-role gradient coupling. A role-indicator or separate-adapter diagnostic would test the aliasing hypothesis. Needs new experiments. Yes, a focused study should fit within roughly 5–15 GPU-hours. Demonstrated interference and its removal would strengthen the causal explanation; absent effects would weaken it.
14. Appendix E learning law Freeze the predictor before fresh seeds/task schedules; report predictive error against persistence and simple alternative predictors. Needs new experiments. Yes, approximately 4–10 GPU-hours. Reliable prospective prediction beyond trivial baselines would earn theoretical/explanatory credit.
15. Mathematics, Appendix D Audit parsing/truncation/checker behavior and candidate flow. If retaining the long-runtime claim, evaluate a predefined held-out subset with matched long-thinking and voting controls. Text only for existing-output audit. Full long-runtime evaluation needs new experiments: the 94-question swarm-plus-voting comparison alone extrapolates to about 82 GPU-hours, so no, it does not fit 48. A predefined 25-question subset with swarm, voting, and long single-agent thinking could plausibly fit about 27 hours. Corrected robust mathematics results would support runtime generality, but would still not validate revert-credit training.
(c) Minor and presentation fixes
Rank and location Problem and concrete fix Classification
16. Figure 1, p. 3 Replace the placeholder with the actual runtime/deletion diagram, including a multiple-trigger example. Text only—no new experiments.
17. Tables and appendices Put predictions beside their definitions; label every denominator, unit, evaluation population, and checkpoint. Separate accuracy-sample size from timing-sample size. Text only.
18. References and terminology Pin versions for Octopus, MAGRPO, and other substantially revised preprints; normalize author names; change “ten published multi-agent RL methods” to an accurate description of the adapted comparator set. Text only.
19. §3 notation and prose Define SNR explicitly, qualify the asymptotic statement, distinguish deterministic conditional scoring from noise-free gradients, and remove repeated runtime slogans. Text only.

For a main-conference recommendation, I would need the completed comparisons to show that the narrow new component—recorded descendant deletion with the gated score—adds a reproducible benefit beyond simpler likelihood-based, card-only, and one-wave controls. Correcting the prose and arithmetic is necessary, but the present evidence does not yet establish that contribution.

ChatGPT can make mistakes. Check important info.
Latest response

6 Pro