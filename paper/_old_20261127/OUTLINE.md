# OUTLINE: swarm RL + rubric paper (ARR long paper, 8 pages + Limitations)

Written 2026-11-26. Sources: `SWARM_RL_RUBRIC_DESIGN_v0.md` (with revision log A01-A05, sections 11 and 12),
`STORY.md` (story line and what may be called new), `lit/G, H, J, K`, `ARR_PIPELINE.md`, `PAPER_WORKFLOW_LESSONS.md`,
`EACL5/STYLE_GUIDE.md`. Title and method name are the author's: `TITLE TO BE DECIDED`, `\ours` = OURS.

## 0. Status of the files

| File | State |
|---|---|
| `main.tex` | ACL review setup, inputs, float placeholders with draft captions, guarded inputs for sections not written |
| `design.tex` | every design constant as a macro; `[smoke]` marks provisional values |
| `sections/related.tex` | drafted, four paragraphs |
| `sections/method.tex` | drafted, Sections 3.1-3.5 |
| `sections/speed_bound.tex` | drafted, two versions in one file: Section 3.6 (`\boundsmaintrue`) and the appendix derivation |
| `sections/setup.tex` | drafted, six subsections and Table 1 |
| `sections/app_prompts.tex`, `app_rubrics.tex`, `app_stats.tex` | stubs: structure, fixed rules, `% FILL` items |
| abstract, introduction, analysis, conclusion, limitations, ethics, appendices A, C, D, E, H | main author, after results |
| `NEEDED_CITES.md` | keys used, missing keys, uses to verify |

No result number, expected result or claim of improvement is written anywhere. The registered targets of the design
(speed factor, relative gain) are in no `.tex` file.

## 1. Story (STORY.md) and where each link gets its evidence

One sentence: a swarm of small models fits on one GPU when its agents share a board and a prefix; training it needs
a credit signal that is cheap on that GPU; a rubric chosen by information, calibrated to measured contribution and
used both in training and while the swarm runs is that signal; the test is whether the swarm solves problems that one
small model fails on.

| Link | Section | Evidence | Status |
|---|---|---|---|
| Swarms are hard to improve: cost of N agents and rounds, discussion ties voting, credit is unclear, rubric absent at run time | Intro P1, Related P1 | citations | keys in bib |
| A swarm on one GPU: blackboard + shared prefix | Intro P2, 3.1, 3.2, 3.6, App. bounds | bound derivation; Fig. 4; speed ablation | derivation drafted; numbers pending |
| Existing agent RL is costly under a concurrent single-GPU swarm; rubric not shared between training and running | Intro P3, 4.2, 4.3 | Table 3 (cost of each training arm) | pilot P-5 |
| The method | Intro P4, 3.2-3.5 | Fig. 1, equations | drafted |
| Small models, hard problems | Intro P5, 4.1, 4.3 | Table 2 with out-of-reach share; AIME26, HMMT26, LiveCodeBench | main runs |

What the paper presents as its own (STORY.md after the duplication check): (1) rubric chosen by the information its
output carries about measured contribution, with the test that more information gives more RL gain; (2) rubric judge
calibrated to measured contribution before it is the reward; (3) one rubric and one calibration at training time and
at run time; (4) closed-form throughput line for a communicating swarm, against measurement; (5) the measured
comparison on one GPU at equal GPU time with all published baselines, including out-of-reach problems.
Credited to others in the text: prefix sharing for synchronized agents (TokenDance), same-context comparison groups
(AT-GRPO, C3), fork-and-continue credit (C3), team advantage with a board (Avalon-M1), rubric credit in swarm RL
(LEAD-RL), judge against ablation (Agents that Matter), memory-bound decoding (arx250308311).

## 2. Page budget (16 columns = 8 pages; Limitations starts page 9)

Measured on 2026-11-26 with a stub build (no ACL style or Times font is installed locally; Computer Modern, lengths
scaled by 0.90 for Times; treat as plus or minus 10%). Unit: columns.

| Block | Draft now | Target | How to reach the target |
|---|---|---|---|
| Title + abstract | - | 0.75 | |
| 1 Introduction (five paragraphs + contributions) | - | 2.40 | about 22% of body words |
| 2 Related Work | 1.55 | 1.30 | L3 |
| 3.1-3.5 Method | 3.20 | 2.90 | L5 |
| 3.6 Throughput bounds | 0.62 | 0.60 | |
| 4 Experiments (text) | 3.60 | 3.00 | L4 |
| 5 Analysis | - | 1.60 | |
| 6 Conclusion | - | 0.25 | |
| Floats | 3.69 | 3.14 | L1, L2 |
| Total | | 15.94 | |

The drafted text is about 1.7 columns above what eight pages allow once the introduction and the analysis have their
share. Levers, in the order I would pull them:
- **L1** Figure 2 (layout) becomes panel (a) of Figure 1: 0.29.
- **L2** Figure 3 (real episode) at column width, or in Appendix H with a pointer: 0.26 or 0.59.
- **L3** Related work: drop Parrot/Autellix/KVCOMM/DroidSpeak sentence to one clause, drop the debate martingale
  sentence: 0.25.
- **L4** Experiments: move "Rubric selection" and "Cost of a training arm" protocol to Appendices F and G (both are
  mirrored there), shorten Datasets by the HiddenBench and split sentences: 0.60.
- **L5** Method: state "Calibration" in two sentences and "Synchronization" as one enumerated sentence: 0.30.
- **L6** (author's ruling) introduction at 15-20% as in the EACL five: 0.50 more for the analysis.
Never move main-text content into Limitations, References or the appendix to gain space without checking the
pipeline rule (section 6.4): the appendix may hold procedures and derivations, the claims stay in the body.

## 3. Floats (five figures, four tables; none on a float-only page)

| Float | Type, size | Page (anchor) | Supports | Made by | Needs results |
|---|---|---|---|---|---|
| Fig. 1 Overview | figure*, about 5.6 cm | 2 top (start of Sec. 1) | Intro P4, Sec. 3 | author (image route of the pipeline; no numbers, no charts, at most 30 words) | no |
| Fig. 2 Prompt layouts | column | 3 (Sec. 3.1) | 3.1, 3.2 "prefix sharing", App. bounds | schematic; candidate for L1 | no |
| Table 1 Training arms | table* | 5 top (Sec. 4.2) | 4.2 | written (in `setup.tex`) | no |
| Table 3 Cost of each training arm on one GPU | column | 5 (Sec. 4.3 / 5.2) | Intro P3, 5.2 | script from pilot P-5 | yes |
| Fig. 3 One real test episode | figure* (or column, L2) | 6 top | 5.3; demonstration figure of the pipeline (real data, no model names, no scores) | script from a test episode | yes |
| Fig. 4 S(N) against the bound | column | 6 (Sec. 5.1) | Intro P2, 5.1 | script | yes |
| Table 2 Main results with out-of-reach share | table* | 7 top | Intro P5, 5.3 | `make_tables.py` | yes |
| Fig. 5 Accuracy against GPU time | column | 7 (Sec. 5.3) | 5.3 | script | yes |
| Table 4 Rubric information, cost, accuracy after training | column | 8 top (Sec. 5.4) | 5.4, contribution (1) | `make_tables.py` | yes |

Pages 1 and 8 end in text; each page has at most one full-width float and text below it. Captions are drafted in
`main.tex`, 30-50 words, below the float, with no conclusion. Appendix: Table of candidate rubrics (written).

## 4. Section plan

### Abstract (main author; 100-150 words, no digits, no we)
Problem (swarms of small models are costly to run and hard to train) -> what was done (one GPU, shared board and
prefix, rubric reward chosen by information, calibrated, used in training and at run time) -> finding (pending) ->
meaning (pending).

### 1 Introduction: five paragraphs in the order of STORY.md
| P | Must say | Evidence | Source |
|---|---|---|---|
| 1 | Why swarms are hard to improve: N agents times rounds times a growing context is expensive; without training, discussion often ties a budget-matched vote; with training, credit is unclear; the scoring standard is detached from the running swarm | citations: arx260935875, arx260402460, arx250817536 (vote), PARL's reason for freezing sub-agents (arx260202276), Who and When (2505.00212, verified, not yet in bib) | `references.bib` |
| 2 | A swarm on one GPU: a blackboard and a shared prefix, one KV cache for all agents of a round | bound of Sec. 3.6; Fig. 4; speed ablation | `speed_bound.tex`; pilot P-2; main speed runs |
| 3 | RL is where it stalls: each existing agent-RL method has a cost under a concurrent single-GPU swarm (weights per agent, leave-one-out reruns, per-step judge, group sampling), and the rubric exists in training alone | Table 3 | pilot P-5 |
| 4 | The method: `\ours`. One prefix gives cache, comparison group and cheap substitution credit (credited to TokenDance, AT-GRPO, C3); rubric chosen by information and calibrated; same rubric is reward in training and filter and aggregator input at run time. Points to Fig. 1 | Fig. 1; Eqs. | `method.tex` |
| 5 | The aim: frontier models solve hard math and coding problems; a swarm of small models should solve problems one small model fails on, defined as out of reach | Table 2 (out-of-reach share; AIME26, HMMT26, LiveCodeBench) | main runs |
Contributions, three noun phrases (final wording after results): the single-GPU swarm structure with its throughput
line; a swarm-RL credit method that fits one GPU (rubric by information, calibration, synchronization); results of
small-model swarms on hard problems. No digits in the first paragraphs; first sentence without negation or jargon.

### 2 Related Work (drafted; four `\paragraph` heads)
P1 discussion and voting -> we train, use split-evidence tasks, compare with token-matched voting and same-token
thinking. P2 RL for teams: Avalon-M1, single-agent RL result, PARL, SHARP, C3, AT-GRPO, each with our difference.
P3 rubric and judge rewards: MAPPA, LEAD-RL, PCCC-RL, Agents that Matter, CoSIR, then synchronization.
P4 serving: TokenDance, MORTIS, Octopus, memory-bound decoding, each with our difference.

### 3 Method (drafted)
| Sub | Paragraph | Must say | Float |
|---|---|---|---|
| 3 | bridge | what `\ours` is, one sentence | Fig. 1 |
| 3.1 | blackboard | debate prompts differ from token one; one board, prefix p_r, post equation, empty private suffix, aggregator, one adapter, shared-first layout | Fig. 2 |
| 3.2 | one prefix | three known techniques on the same tokens: prefix sharing (TokenDance), comparison group (AT-GRPO, C3), substitution credit (C3) with its estimator and cost KN(R-1) | Fig. 2 |
| 3.3 | rubric reward | frozen judge and rubric output; information I(q) and why it bounds mutual information; selection among reference-free rubrics under a cost cap; calibration map g, refit | Table 4 |
| 3.4 | synchronization | four uses: reward, instruction, board filter with ceil(N/2) kept posts and scores to the aggregator, judge training | Fig. 1c |
| 3.5 | objective | group-relative objective; two-term advantage; loss L + beta L_J | - |
| 3.6 | bounds | compute and bandwidth terms, scaling factor, prefill per round; derivation in the appendix | Fig. 4 |

### 4 Experiments (drafted; six fixed subsections)
4.1 Datasets: split-evidence QA (communication necessary by construction), math (communication optional; hard sets
AIME26, HMMT26), coding (APPS pool, LiveCodeBench test, sandboxed scorer), HiddenBench (transfer), splits, admission
window. 4.2 Bases (why each), ten structures (why each), training arms (Table 1). 4.3 Quality, out of reach, speed,
cost of a training arm, rubric, statistics. 4.4 Resources. 4.5 Swarm and training, rubric selection, fairness (equal
episodes, equal GPU time), engine configurations. 4.6 Ablations.

### 5 Analysis (main author; subsections titled by the finding)
5.1 speed against the bound and what each mechanism buys (Fig. 4). 5.2 what existing RL costs on one GPU (Table 3).
5.3 accuracy at equal GPU time and on out-of-reach problems (Table 2, Fig. 5, Fig. 3). 5.4 rubric: information against
RL gain, calibration, synchronization (Table 4). Each paragraph: finding sentence, at most three numbers, reason.

### 6 Conclusion, Limitations, Ethics (main author)
Limitations, real ones only: one GPU and its memory; bases up to 31B; K small, so measured contribution is noisy
(noise floor reported); judge quality of small bases; tasks with automatic scorers; seeds per base.

### Appendix (order of the pipeline)
A pre-registration and deviations (author). B prompts (stub). C data (author). D models and compute (author).
E full results and ablation table (author; the list of factors is in a comment of `app_stats.tex`).
F rubrics, judge, calibration (stub) and derivation of the bounds (drafted). G statistics (stub). H examples (author).

## 5. NEEDS_RESULTS

Markers in the drafted files (`\pending{}`: 5 in `setup.tex`, 18 in the stubs; provisional macros in `design.tex`):
1. `setup.tex` 4.1: evidence placement (every round, or round one alone). Pilot P-1.
2. `setup.tex` 4.1: split sizes of the coding task; `[smoke]` sizes of every split.
3. `setup.tex` 4.4: GPU hours per stage, engine version.
4. `setup.tex` 4.5: the selected rubric. Pilot P-3.
5. `setup.tex` 4.6: pointer to the appendix table of ablation factors.
6. `design.tex`: post cap per task, sample count m per base and task, calibration-set size.
7. Conditional text: the verifier-influence row (run only if the budget allows); "the best swarm baseline" of the
   reduced set; whether Gemma-4-31B is trained; MuSiQue or the HotpotQA fallback; E5 sentence in the bounds appendix.
8. All `% FILL` items of the three stubs.

Sentences of the sections still to be written that wait for numbers:
- Abstract: the finding and the meaning sentences.
- Intro P2: measured scaling against the bound. P3: cost of each published credit rule. P5: out-of-reach share.
- 5.1: end-to-end token speed of `\ours` at E4 against each baseline structure at E2 and at E0; largest N with
  S(N) >= 0.8 N per board length; share of the bound reached; speed with each mechanism removed.
- 5.2: GPU-time shares, posts with a learning signal per GPU-hour, peak memory, memory for per-agent weights.
- 5.3: test accuracy per base and task; relative gain over the best baseline with interval and Holm; equal episodes
  against equal GPU time; time to reach the best baseline; out-of-reach share; AIME26, HMMT26, LiveCodeBench;
  HiddenBench transfer; trained single agent under Vote; the two thinking rows.
- 5.4: information of each rubric with both judges; rank agreement between information and RL gain on four rubrics;
  R^2 before and after calibration; agreement of substitution and removal; noise floor; synchronization ablation;
  doubly robust variant; agreement of the judge role with the frozen judge.

## 6. Derivation check (Section 3.6 and the appendix)

`lit/G_swarm_single_gpu_quickscreen.md` has no section "throughput" (searched for the formulas and the word; only
serving numbers appear). The formulas were taken from the brief and the design and derived from first principles.

| Step | Result | Status | Assumption or caveat |
|---|---|---|---|
| Compute bound | T <= F / (2P + 4 l d L) | derived | P = weights that enter a matrix product per token (an untied input embedding is a lookup; for the mixture-of-experts base, the routed weights). d = attention width = heads x head dimension, which differs from the hidden width in Gemma models. F is a peak rate, so the bound is loose |
| Bandwidth bound | T <= bB / (W + b kappa L) | derived | every weight is read once per step for the whole batch; each sequence reads its own states; activations and writes ignored. For the mixture-of-experts base the weights read per step grow with b between the routed and the full size: which W to plot is open |
| kappa | 2 l d_kv nu | derived | d_kv = key-value heads x head dimension (grouped-query attention makes it smaller than d) |
| Scaling factor | S(N) = N(W + kappa L)/(W + N kappa L), limit 1 + W/(kappa L) | derived | it is a ratio of bounds, valid when swarm and single agent reach the same fraction of their bounds; the text says so. It is a model line, the measured S(N) can exceed or miss it |
| eta threshold | S(N) >= eta N iff N <= 1/eta + (1-eta)W/(eta kappa L) | derived | |
| Batching limit | T_B -> B/(kappa L); b* = FW / (B(2P + 4 l d L) - F kappa L) | derived | valid for a positive denominator |
| Memory | W + b kappa L <= M; with a shared prefix W + kappa L_s + b kappa L_p <= M | derived | **A1** relies on the engine storing shared blocks once (prefix caching by block hash); not checked in the engine code |
| Prefill, cache off | N R (h+s) + R(R-1) N^2 U / 2 | derived | posts at the cap |
| Prefill, private-first with cache | N(h+s) + (R-1) N (N-1) U | derived | assumes an agent's own post stays cached; otherwise N^2 U per round |
| Prefill, shared-first | h + (R-1) k U + R N s; judge role adds N(s_J + U) per round | derived | k = N or ceil(N/2); **A3** judge prompt = [prefix; judge suffix; post] |
| Prefill time | >= 2PQ/F | derived | from the compute bound |

Not derivable here, flagged:
- **A2**: whether a standard engine reads shared key-value blocks once per sequence in each decoding step. I believe
  it does (paged attention gathers per sequence), which would mean the layout does not change the bandwidth bound
  and its time gain is prefill plus memory. The sentence is kept in a comment of `speed_bound.tex`, not in the text.
- Whether N identical-prefix requests that arrive in one scheduling step each prefill the prefix (a warm-up call may
  be needed for "one prefill"). Engine behaviour, to check in the smoke logs (cached prompt tokens per request).
- Values of F and B for the A800, and P, l, d, W, kappa per base: measured, not assumed (`app_stats.tex` G.7.3).
- Method side: the lower-bound property of I(q) holds in expectation (cross-entropy of any predictor is at least
  the conditional entropy); the estimator uses empirical entropy and cross-validated cross-entropy. The leave-one-out
  identity and the cost factor K N (R-1) (leading term; substitution adds K) were checked by hand.

## 7. Design issues and open decisions for the main author

1. **D1, advantage.** The design gives r = c^ + lambda Y with normalization inside the round. Y is constant in that
   group, so the lambda Y term cancels and "c^ + lambda Y" equals "c^ alone". `method.tex` Eq. (adv) uses a two-level
   form: c^ standardized in the round plus lambda times Y standardized over the G episodes of the problem. The code
   has to match the paper; the literal alternative is in a comment under the equation.
2. **D2, cost of measured contribution.** Per measured post: 2K continuations plus K resamples. With rho_cf = 5%,
   K = 4, N = 4, R = 3 this is about 1.8 times the episode's own generation, charged to `\ours` at equal GPU time.
   The substitution-credit arm (C3-style, every post measured) costs about 36 times. Expected, but it sets how few
   episodes that arm sees at equal GPU time.
3. **D3, QA single-agent arms.** The text says they receive all paragraphs in one prompt (reading of CODEX_GOAL).
   If so, Vote is a full-information baseline against a swarm with split evidence. Confirm.
4. **D4, filter and contribution.** Not specified: whether the board filter runs in the rubric-information study
   (no rubric is selected yet), how it applies inside continuation branches, whether later-round agents see scores,
   and where the aggregator gets the scores (on the board, or in its own prompt, which breaks its cached prefix).
5. **D5, aggregator.** Trained or not, and with which reward. Text: outcome term alone.
6. **D6, rubrics q_5 and q_6.** q_5 ranks the posts of a round against each other (zero-sum inside the comparison
   group). q_6 has an item "used in later rounds", which does not exist when the board is filtered right after a
   round, yet q_6 is open to selection.
7. **D7, judges.** Self-judge with or without the adapter; when the base is Qwen3.8-27B the two judge tiers
   coincide; the form and weight (beta) of the judge-training target.
8. **D8, unspecified constants.** Clip range, optimizer, update interval default, ridge strength, regression
   features, answer cap, interval level (95% assumed, `\CILevel`), outcome Y for QA (EM assumed).
9. **D9, votes.** "Vote draws NR+1 samples, the generation calls of a blackboard episode": with the judge role an
   episode has 2NR+1 calls. Keep NR+1 (design A02) or restate.
10. **D10, post cap.** A01 fixes 128 for all engine configurations, A03 sets it per task. The text follows A03.
11. **D11, best baseline.** It is a maximum over arms; `app_stats.tex` proposes to select it inside each bootstrap
    resample.
12. **D12, names.** The paper writes rubrics as q_0..q_6 (U is the post cap) and gives arms descriptive names;
    "Rubric gate" and "Substitution credit" are my labels for R7 and R8.
13. **D13, structure rules.** STORY.md has five introduction paragraphs (pipeline: four); related work has four
    paragraph heads (pipeline: two or three titled subsections); intro share 22-27% or the 15-20% ruling (L6).
14. **D14, bases.** The list of five is marked unconfirmed in the design. Citations are family reports.
15. **D15, registered thresholds.** Kept out of all text. If Appendix A states them, the wording is the author's.
16. **D16, from lit/K.** TeamGym (2610.37571) is a candidate for the transfer task; MASPRM (2510.24803) is the
    nearest work to synchronization and is not cited yet (no bib entry).

## 8. Checks run on 2026-11-26

- `acl.sty`, `acl_natbib.bst`: copied from `arr_kit/`, sha256 equal to `arr_kit/SHA256SUMS`.
- House lint: `EACL5/tools/ai_lint.py` through a wrapper (it reads only fixed file names and skips floats), plus the
  patterns of `ai_scan.py` and `neg_scan.py`, on all drafted files and all captions. HARD = 0. No contrast
  construction, dash, hedge, year, "recent" or "checkpoint". Kept on purpose: "key-value" (term), "doubly robust"
  (term), "yes/no" (rubric format). Captions: 39-50 words each.
- Compile: no ACL toolchain locally (MiKTeX lacks natbib, caption, lineno, times, inconsolata, booktabs, dsfont; nothing
  was installed). A stub build with article class and stand-ins for those packages compiles `main.tex` body and all
  sections with zero errors and zero undefined references; one 7 pt overfull in Table 1 under Computer Modern,
  expected to vanish in Times. The real build, `check_paper.py`, `check_style.py` and `check_numbers.py` have to run
  on the server.
- Citations: 37 keys used, 36 in `references.bib`; `arx260615621` missing; four `\needcite{}` markers.
