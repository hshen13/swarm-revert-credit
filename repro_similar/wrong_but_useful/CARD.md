# Reproduction card: "Wrong but Useful: Trajectory Value Beyond Answer Correctness in Multi-Agent Messages"

Card written 2026-12-02. Sources read (no download, no clone, nothing run):
arXiv v2 HTML https://arxiv.org/html/2608.14375v2 (read in full via text extraction, 108,906 chars), arXiv abs page (v1/v2 history), v1 HTML (for the crosswalk only), GitHub https://github.com/ChihHsuan-Yang/AAAI_Wrong-but-Useful (README, REPRODUCE.md, DATA.md, docs/PAPER_REPRODUCTION_MAP.md, docs/MODEL_DEPENDENCIES.md, configs/paper/dhd_config.yaml, analysis/robustness/README.md, scripts/recompute_signal_tables.py, data/manifests/expected_signal_tables.json, data/derived/*.json and CSV headers via raw file views), HF dataset https://huggingface.co/datasets/AgentsSci/AAAI_Wrong-but-Useful (card, tree, PROVENANCE_INDEX.md, docs/schema.md), HF model cards, vLLM GPT-OSS recipe.

Conventions in this card:
- Numbers in "reported" columns are copied from the v2 HTML. Table captions are paraphrased by the extraction tool unless shown in quotation marks.
- **UNREADABLE** marks a value that exists only inside a figure image. The figure images could not be rendered, because the PDF rendering tool was unavailable and arXiv HTML image URLs returned 404.
- **NR** = not reported in the paper.
- **[derived]** = computed by me from reported numbers or released files. It is not printed in the paper.
- **[est]** = my estimate. Every estimate states its assumptions.

---

## 0. Most important findings before you start

1. **The public code and data are the v1 release. The card targets v2.** v1 (14 Aug 2026, 6,010 KB) had 10 figures and 28 tables. v2 (31 Oct 2026, 142 KB, "18 pages, 2 figures") has 12 tables and 2 figures, plus new experiments: the fresh re-test, human audit, neutral replacement, generation format, field intervention and transfer set.
   - The GitHub repo says it is "frozen for the review period" (AAAI-27). Its reproduction map lists the 38 v1 artifacts (10 figures + 28 tables).
   - HF `PROVENANCE_INDEX.md` says `paper_derived/` is a copy of the arXiv v1 ancillary `reproducibility_artifact.zip`. The fresh re-test, neutral replacement, format experiment and human audit are "not mentioned at all".
   - v2 Appendix K itself says the dataset "contains the original measurement archive but not all additional experiments reported". The checked dataset revision is 04a8aa45d4f7, dated 30 Oct 2026. This matches HF commit `04a8aa45d4f77bef5bb9b7f4f19a2d42f04ae783`.
2. **The core v2 experiment's per-replicate records are not released.** The core v2 experiment is the controlled cohort: 1,000 problems per family, 5 replay blocks, 35 integrator calls per problem. The HF card says "no replicate index column anywhere". Only aggregates ship:
   - per-held-out-block selector values (`value_aware_one_removal_per_fold.csv`, 9,995 rows);
   - stable-label counts (`gemma_repeated_benchmark_summary.json` for Gemma, `repeated_effect_by_correctness.json`, which is OSS by inference);
   - problem-level permutation screens (`problem_blocked_replay_multiplicity.json`).

   As a result, Table 3 nulls, most of Table 6, Table 10, the UU and variance shares, and the Appendix B flip shares cannot be recomputed without new GPU replays.
3. **The authors themselves lost two analysis implementations** (v2 Appendix K):
   - The original permutation-null code is "missing from the local archive". It was rebuilt from its written specification and matches the printed ranges within one label, against a tolerance of 3 fixed in advance.
   - The original C-comparator code is also missing. Of 8 readings of its specification, 2 reproduce the archived comparator gains. They give identical Gemma estimates and differ by 0.01 in two OSS interval endpoints.

   Neither rebuild is in the public repo.
4. **A useful discovery: Table 6's primary S−C row can probably be recomputed exactly on CPU from the released per-fold CSV.** v1 reports the cross-fitted selector gain over keep-all as 1.68 (OSS) and 2.61 (Gemma). It reports the proposal-correctness comparator as 0.94 (OSS) and 1.00 (Gemma). The differences are 1.68 − 0.94 = 0.74 and 2.61 − 1.00 = 1.61, which are exactly v2 Table 6 "S − C (pre-specified primary)" for OSS and Gemma. The CSV has columns `selector_value` and `correctness_heuristic_value`. So the hypothesis is S − C = 100 · mean(selector_value − correctness_heuristic_value) per family. Verify this first (Level-a step A2).
5. **The two models cannot be co-resident on one A800.** gemma-4-31B-it bf16 is 62.6 GB. gpt-oss-120b root safetensors are 65.3 GB [derived: sum of the 15 shards listed on HF]. The Gemma family must therefore run in phases: Gemma generates, then gpt-oss-120b grades. The OSS family needs one server only.

---

## 1. Paper identity, summary, definitions

### 1.1 Identity
| Field | Value |
|---|---|
| Title | Wrong but Useful: Trajectory Value Beyond Answer Correctness in Multi-Agent Messages |
| arXiv | 2608.14375. v1: Fri 14 Aug 2026 15:16:57 UTC (6,010 KB). v2: Sat 31 Oct 2026 04:29:01 UTC (142 KB, current). Comments: "18 pages, 2 figures". v2 adds fresh-call tests, human evaluation and robustness analyses |
| Authors | Chih-Hsuan Yang, Anjir Ahmed Chowdhury, Cheng-Hau Yang, Weijian Zheng, Fernando Llorente, Xiaolong Ma, Xinyang Li, Eliu A. Huerta, Feng Yan, Ian T. Foster, Rajeev Thakur |
| Affiliations | Argonne, University of Houston, Brookhaven, University of Chicago (per-author mapping not transcribed) |
| Subjects / licence | cs.AI, cs.CL, cs.LG / CC BY 4.0 |
| Venue | None on arXiv. Repo README: "under review at AAAI-27" |
| Project page | https://chihhsuan-yang.github.io/AAAI_Wrong-but-Useful/ (describes v1 numbers) |
| Code | https://github.com/ChihHsuan-Yang/AAAI_Wrong-but-Useful, MIT, 15 commits. Last commit `ae2b8ec` (Oct 30, 2026) |
| Data | https://huggingface.co/datasets/AgentsSci/AAAI_Wrong-but-Useful, 844 MB. Revision `04a8aa45d4f77bef5bb9b7f4f19a2d42f04ae783` |
| Compute acknowledged | Argonne Leadership Computing Facility (DOE contract DE-AC02-06CH11357). Hosted ALCF endpoints, per PROVENANCE_INDEX |

### 1.2 One-paragraph summary
**Setup.** A recruiter assigns five problem-specific roles. Five hypothesizers each write one structured, answer-first message. These messages are cached. An integrator answers from a subset of the cached messages, and a separate evaluator (gpt-oss-120b) grades it.

**Two properties of a message.** The paper separates:
- *proposal correctness*: whether the message's committed answer is right;
- *trajectory value*: the change in the integrator's success probability when the message is removed, measured by controlled replay.

**Data.** Two actor families (gpt-oss-120b "OSS"; gemma-4-31B-it "Gemma") on five benchmarks. The controlled cohort is 1,000 problems per family, 200 per benchmark, with 5 replay blocks.

**Gemma findings.**
- 34 of 73 selected wrong-answer messages are individually confirmed in a pre-registered fresh-call re-test (20 new repeats each). This exceeds control-calibrated bounds on expected false confirmations of 11.4–20.8. The result fails without SciBench (19 confirmations vs a bound of 22.7).
- Originally helpful wrong messages beat same-slot, equal-word neutral text by 20.0 pp [7.6, 32.2].
- A message-specific removal rule beats the strongest correctness-only rule by 1.61 pp [1.01, 2.25] on held-out blocks. About 89% of this margin comes from all-wrong pools.

**Negative and weaker findings.**
- OSS evidence is weak.
- Cheap predictors do not pick useful wrong messages in advance: length, confidence, consensus, an LLM judge, and a 25-feature ranker.
- A learned selector does not transfer to new questions.

### 1.3 Exact definitions (v2 numbering)

**Proposal correctness.**
- c_i ∈ {0,1} scores "the first committed answer in message m_i".
- It is graded by the evaluator gpt-oss-120b for both families. The evaluator sees the problem, the final answer and evaluator-only reference material.
- Evaluator prompt output fields: `Verdict` (PASS/FAIL), `Correctness` (1/0), `Response`. The task is mathematical-equivalence judging that does not leak the reference.
- In HF this is the `proposal_correctness` / `proposal_correctness_class` field of `data/hypotheses`.

**Labels.**
- W = wrong-answer message; C = correct-answer message.
- "++" = stable helpful: the 95% bootstrap interval of the message's mean block difference lies wholly above 0.
- "−−" = stable harmful: the interval lies wholly below 0.
- An interval crossing 0 leaves the sign unresolved.
- Bootstrap is problem-clustered. The number of resamples is not stated in the main text. Appendix F uses 5,000 question-cluster resamples. The repo's `repeated_effect_by_correctness.json` uses 10,000 iterations, seed 20260724. The repo's `trajectory_value_label` default seed is 20260717.

**Eq. (1), trajectory value.**
τ_i = E[Y(P)] − E[Y(P \ {m_i})]
- x is the problem. P = {m_1,…,m_K} is a fixed pool of cached messages (K = 5).
- Y(P) ∈ {0,1} is the graded correctness of the integrator's answer.
- The expectation is over repeated integrator calls.
- P \ {m_i} hides message i.
- Each hypothesizer sees only the problem and its role. The integrator sees the problem plus the selected messages and is "told that proposals can be wrong and that it should verify and synthesize its own answer". Only the evaluator sees the reference.
- K = 0 is a separate independent-solver prompt, not the integrator prompt with an empty message block.

**Eq. (2), content-control decomposition.**
F − R = (F − N) + (N − R)
- F = mean correctness with the full pool.
- R = mean correctness with the target removed.
- N = the target's text replaced in the same slot by neutral text with the same word count. Token counts match only approximately.

**Eq. (3), block difference.**
d_xib = ½(Y^F_xb1 + Y^F_xb2) − Y^{−i}_xb
- Each block b has 2 identical full-pool calls and 5 single-removal calls, so 7 integrator calls per block.

**Eq. (4), block-mean estimator.**
τ̂_xi = (1/B) Σ_b d_xib, with B = 5 in the original analysis.

**Eq. (5), null decomposition.**
N_obs − N_G = (N_R − N_G) + (N_obs − N_R)
- N_obs = observed label count.
- N_G = expected count under the global null, which permutes all 7 binary outcomes of a block across the 2 full and 5 removal slots.
- N_R = expected count under the removal-only null, which holds both full outcomes fixed and permutes the 5 removal slots.
- Both nulls use exact enumeration of arrangements with multiplicities.
- N_R − N_G = "pool-wide component". N_obs − N_R = "message-specific excess". The decomposition is post hoc.

**Eq. (6), helpful share among flips.**
p₊/(p₊+p₋) = ½ + τ/(2f), for f > 0
- p₊ = Pr(Y^F=1, Y^R=0); p₋ = Pr(Y^F=0, Y^R=1); τ = p₊ − p₋; f = p₊ + p₋.
- The paper does not use this share as evidence.

**Eq. (7), value of the highest-value wrong message relative to the pool average.**
U = 100 · E[d_{x,i*_b,b} − (1/5) Σ_i d_xib]
- i*_b is a uniform draw among tied maximizers of the training-block τ̂.

**Eq. (8), pairwise interaction.**
I_ij = Y(P) − Y(P\i) − Y(P\j) + Y(P\{i,j})
- Primary estimates use the K = 3 and K = 4 templates. K = 2 is excluded because deleting both messages invokes the solo prompt.

**Eq. (9), field-intervention interaction.**
θ = E[Y_R1A1 − Y_R1A0 − Y_R0A1 + Y_R0A0]
- A = the proposed-answer field.
- R = the bundle of reasoning direction, key idea, critical assumption, what to check and confidence.
- 0 = the field is replaced by deterministic neutral text.

**Selection rules (App. E).** All rules are leave-one-block-out: train on 4 blocks, score the 5th.
- **S** (message-specific): estimate the 5 single-removal actions and keep-all on the 4 training blocks, then apply the best action. Ties go to keep-all, then to the lowest index.
- **C** (correctness-based): use the true labels to average removal outcomes within the wrong class and the correct class. Pick the better class or keep-all, then remove a uniformly random member. Ties go to keep-all, then to the wrong class. Same replay budget as S.
- **LW**: remove the lowest-index wrong message.
- **UW**: remove a uniformly random wrong message.
- LW and UW fall back to keep-all when no message is wrong.

**Statistics.**
- Problem-cluster bootstrap 95% CIs, paired for selection contrasts.
- Fresh re-test: one-sided exact within-block permutation tests, then Benjamini–Hochberg at q = 0.10.
- "Control-calibrated bound": the same decision rule is applied to zero-original-effect controls, and the uncertainty in their pass rate is converted into an upper bound on expected false confirmations. This is not a confidence bound on realized false discoveries.
- Project-wide multiplicity over an 11-test confirmatory family (Table 12): Holm (FWER) and Benjamini–Yekutieli (FDR under arbitrary dependence).
- Study status:
  - "pre-registered" = internally frozen and hashed before data collection (fresh re-test and format protocols);
  - "pre-specified" = fixed before computing on existing data;
  - everything else is post hoc.
- "Computational reproduction" = independent AI agents reimplemented the analyses. This adds no observations.

---

## 2. Every table and figure (v2), with full reported grids

Common settings unless noted:
- Actors: gpt-oss-120b (OSS) and gemma-4-31B-it (Gemma).
- Evaluator: gpt-oss-120b, T = 0, cap 4,096.
- Decoding: Table 2.
- Cohort "CTRL": 1,000 problems per family, 200 per benchmark. 5 blocks × (2 full + 5 single-removal), so 35 integrator calls per problem. Gemma has 999 eligible pools (34,999 valid of 35,000 events; one SciBench signal has 4 removal blocks). OSS has 1,000 pools.
- Generation seeds: NR. The paper says "Random seeds are not reported". The repo says the endpoint exposed no seed. PROVENANCE_INDEX says `dhd_config.yaml` has seed 12345, which is a conflict.
- Identical-input disagreement across the two full calls in a block: 2.1% of Gemma blocks and 7.3% of OSS blocks.

### Table 1: Complementary evidence for Gemma
Caption: "Complementary evidence for Gemma." "Each row answers a different question; results cannot be pooled as independent confirmations." "CIs are 95%."
Measures: a summary of four independent checks. Gemma only. Benchmarks: all five.

| Check | Observed result (reported) |
|---|---|
| Fresh repetition | 34/73 selected wrong-answer candidates pass; expected-false-confirmation upper bounds 11.4–20.8 |
| Human label audit | Both readers judge 22/25 inspected helpful-message answers wrong; three split judgments |
| Neutral text | Originally helpful wrong messages beat same-slot, equal-word neutral text by 20.0 pp [7.6, 32.2] |
| Beyond correctness | Message-specific removal improves over the strongest tested correctness rule by 1.61 pp [1.01, 2.25] |

Blocks: row 1 = 20 fresh blocks per target; row 3 = 1 fresh replay per arm; row 4 = CTRL 5 blocks.

### Table 2: Decoding settings (Appendix A)
Caption: "Configured original-protocol decoding settings, shared across families." "Token limits are completion caps."

| Role | Temperature | Token cap |
|---|---|---|
| Recruiter | 0 | 2,048 |
| Each hypothesizer | 0.7 | 4,096 |
| Integrator / independent solver | 0 | 4,096 |
| Evaluator (gpt-oss-120b) | 0 | 4,096 |

Notes:
- "No reasoning-effort parameter was sent". The provider default and any Gemma thinking mode were not recorded.
- Per-message completion tokens and the effective cap per request were not recorded.
- The science-task OSS independent-solver baseline "uses a corrected 4,096-token cap".
- top_p and top_k: NR. The config sends only `model`, `messages`, `temperature`, `max_tokens`.
- Repo config: `max_retry` 10 per agent. `rule.n_hypothesizers` 5, `cnt_roster` 5, `rounds` 1. Fallback roles: Decomposer, First-principles, Analogy/transfer, Constraint/edge-case, Estimation/sanity-first.

### Table 3: Global and message-specific excess counts of repeatable labels (§4.1)
Caption (paraphrased): global permutation null varies all 7 call slots; removal-only null fixes full-pool outcomes; decomposition post hoc, computationally reproduced; 95% problem-bootstrap CIs. Data: CTRL, 5 blocks. Units: label counts, not messages.

| Family / label | Global excess | Message-specific excess | N_obs [derived from released JSON] | implied N_G = N_obs − global excess [derived] |
|---|---|---|---|---|
| Gemma W++ | 48.3 [24.8, 74.1] | 14.0 [3.0, 25.9] | 73 | 24.7 |
| Gemma W−− | 29.1 [9.5, 50.5] | 18.8 [9.5, 28.8] | 57 | 27.9 |
| Gemma C++ | 25.9 [14.8, 38.2] | 22.6 [13.1, 33.1] | 29 | 3.1 |
| Gemma C−− | 2.3 [−7.5, 16.2] | — | 10 | 7.7 |
| OSS W++ | 3.6 [−8.7, 18.8] | — | 23 (inferred OSS file) | 19.4 |
| OSS W−− | 20.1 [8.1, 33.3] | — | 37 (inferred OSS file) | 16.9 |
| OSS C++ | 39.4 [21.9, 57.8] | — | 70 (inferred OSS file) | 30.6 |
| *Gemma W++ sensitivities* | | | | |
| Exclude Omni-MATH-2 | 15.8 [2.1, 31.4] | 3.9 [−3.4, 11.9] | 31 [derived: 73 − 42] | |
| Exclude classifier-defined latent-correct messages | 43.4 [21.3, 67.5] | 11.9 [1.2, 23.2] | | |
| Treat truncations as missing | 43.0 [21.9, 66.8] | — | | |
| Drop all 13 human-audited problems | 21.7 [5.2, 40.5] | — | | |

Notes:
- Gemma W++ pool-wide component = 34.2 [13.4, 57.0] (≈71% of the global excess). Check: 34.2 + 14.0 = 48.2 ≈ 48.3.
- OSS C++ falls to 12.7 [4.6, 21.7] when truncations are treated as missing.
- "—" = not estimated.
- Label glyph: Sec. 3 defines W−−/C−−. Text extraction of the table rendered them as "W−"/"C−".
- Sources for N_obs:
  - Gemma counts come from `gemma_repeated_benchmark_summary.json`. Pooled: wrong_helpful 73, wrong_harmful 57, correct_helpful 29, correct_harmful 10, indeterminate 4,831, total 5,000.
  - OSS counts come from `repeated_effect_by_correctness.json`: stable_wrong helpful 23 / harmful 37; stable_correct helpful 70 / harmful 40. That file is OSS by inference: n_wrong 1,268, and its wrong-helpful count of 23 equals the OSS fresh-test candidate count.
- Expected counts under each null are NR in the table.

### Table 4: Blinded human validation of selected Gemma answer labels (§4.2 / App. C)
Caption (paraphrased): two authors, 13 problems (the 11 selected by the original BH screen + 2 masking anchors); assesses answer correctness, not usefulness; 95% intervals.

| Quantity | Result |
|---|---|
| Required judgments; overall agreement | 49; 42/49 (85.7%) |
| Cohen's κ (three categories) | 0.61 [0.31, 0.85] |
| Agreement on answers | 34/37 (91.9%) |
| Agreement on reference answers | 8/12 (66.7%); κ = 0.14 |
| W++ labels judged wrong by both readers | 22/25; three split judgments |
| All wrong-labelled messages on the 11 selected problems | 48/54 judged wrong by both; six split |
| Labels reversed by pre-specified two-reader rule | 0 |
| Single-reader disagreements across audit | 8; no human adjudication |
| *Global W++ excess (label counts, post hoc sensitivity)* | |
| Original answer labels | 48.3 [24.8, 74.1] |
| Uphold every single-reader answer objection | 45.5 [22.7, 70.6] |
| Drop every problem with any disagreement | 36.2 [15.7, 59.5] |
| Drop all 13 audited problems | 21.7 [5.2, 40.5] |

Footnote:
- An automated equivalence screen assessed the 48 W++ labels outside the 11 problems; 15 were undecidable.
- Treating all 48 as correct gives a W++ excess of 3.1 [−12.4, 22.3].
- The three κ categories are not named.

### Table 5: Repeatability of selected message effects (§4.1–4.2 / App. D)
Caption (paraphrased): fresh re-test with 20 new repeats per target, exact one-sided tests, BH q = 0.10; bounds concern expected false confirmations under control-calibrated nulls; strata selected on original replay data; 95% intervals.

| Comparison | Gemma | OSS |
|---|---|---|
| *Individual fresh re-test (pre-registered)* | | |
| Confirmed candidates / tested | 34/73 | Original protocol not assessable |
| Upper bound on expected false confirmations, control variants 1/2/3 | 20.8 / 14.3 / 11.4 | Amended variant 3: 2.89 |
| Candidate-minus-control effect (success probability) | 0.304 [0.180, 0.438] | Amended: 0.094 [−0.012, 0.217] |
| BY / robust one-arm confirmations | 28 / 25 | — |
| Own zero-original-effect controls passing | 2/39 | — |
| Harmful positive controls detected | 5/8 | — |
| Non-Omni / Omni candidates passing (post hoc) | 26/31 / 8/42 | — |
| Exclude SciBench, recompute BH and bound | 19 vs. 22.7 | — |
| Within-pool candidate − control (17 problems; post hoc) | 0.402 [0.185, 0.608] | — |
| *Select on blocks 0–1, evaluate on blocks 2–4 (pp)* | | |
| Originally helpful wrong messages | 37.4 [27.1, 47.8]; 153 messages, 62 problems | 0.0 [−7.0, 7.2]; 124 messages, 64 problems |
| Originally harmful wrong messages | −35.5 [−48.1, −23.1]; 128 messages, 57 problems | −7.9 [−13.6, −2.1]; 158 messages, 100 problems |
| *Fresh neutral-text control, Gemma (pp; one replay per arm)* | **Full − removal** | **Full − neutral text** |
| Helpful wrong; 165 slots / 69 problems | 25.5 [14.3, 36.9] | 20.0 [7.6, 32.2] |
| Harmful wrong; 151 slots / 65 problems | −12.3 [−22.7, −2.0] | −8.3 [−17.3, 0.4] |
| Zero-effect wrong; 2,135 slots / 563 problems | −0.1 [−0.8, 0.5] | 0.3 [−0.4, 1.0] |

Footnotes and extra text:
- Gemma bounds pool the zero-effect controls across families, so they depend on the OSS control variant.
- The OSS amended variant gives 3/23 confirmations, 2 of them mainly truncation-type. The original OSS variants gave 0/23 and 11/23 and were "barely evaluable".
- Fresh/original effect ratio (Gemma) = 0.35.
- Within-pool: positive in 13 of 16 nonzero problems, sign-test p = 0.011 [derived check: one-sided P(X≥13 | n=16) = 697/65,536 = 0.0106].
- Neutral surviving share (F−N)/(F−R) = 0.85 [0.31, 1.60] for all messages and 0.79 [0.40, 1.12] for helpful wrong messages.
- Neutral coverage is 969 of 1,000 Gemma problems. The 31 missing problems are not assumed missing at random, and OSS coverage is incomplete.
- Fresh design (from App. J counts): per block, 2 full calls per problem plus 1 removal call per target.
- Control variants 1/2/3 are defined only as "different OSS control scoring". The exact arithmetic for the bounds is NR. "Robust one-arm" is NR.

### Table 6: Message-specific (S) vs correctness-based (C) selection on held-out blocks (§4.3)
Caption (paraphrased): both rules use four training blocks of the same problems and are evaluated on the fifth. Values are pp differences with paired problem-bootstrap 95% CIs over 1,000 OSS and 999 eligible Gemma pools. The all-wrong analysis is post hoc.

| Comparison | OSS | Gemma |
|---|---|---|
| S − C (pre-specified primary) | 0.74 [0.05, 1.44] | 1.61 [1.01, 2.25] |
| S − lowest-index-wrong removal | 0.51 [−0.28, 1.30] | 2.58 [1.73, 3.52] |
| S − C, worst pre-declared label perturbation | 0.76 [0.07, 1.46] | 1.60 [1.01, 2.25] |
| S − C, truncations treated as missing | 0.44 [−0.07, 0.97] | 1.45 [0.86, 2.10] |
| S − C, decidable answers only | — | 1.36 [0.70, 2.11] |
| Problems to remove before CI reaches zero | 1 | 23 |
| Project-wide Holm/BY conclusion | Does not survive | Survives |
| *Localization and value ranking (post hoc)* | | |
| Share of S − C margin from all-wrong pools | — | 0.89 [0.77, 0.97] |
| UU: selected − random wrong message value, all-wrong pools | — | 6.26 [4.68, 7.96] |
| UU, excluding Omni-MATH-2 | — | 4.19 [2.76, 5.78] |
| Correctness-explained share of reliable within-pool variance | 0.59 [0.44, 0.76] | 0.24 [0.14, 0.33] |
| Same share in mixed-correctness pools | 0.70 | 0.75 |
| S − refined correctness classes | 0.37 [−0.24, 0.98] | 0.84 [0.36, 1.35] |
| S − equally fine random class refinement | 0.51 [−0.07, 1.11] | 0.84 [0.42, 1.28] |

Footnotes:
- The truncation analysis retains 757 OSS and 968 Gemma problems.
- Refined classes = correctness + corroboration + confidence + revision flags + reference-based answer closeness. The closeness feature is an oracle.
- Variance share uses within-pool centering (τ̃_i = τ_i − pool mean) and a split-block reliability correction.

Related text (§4.3):
- 256 of 262 mixed Gemma pools give S and C the same held-out accuracy.
- About 89% of the margin comes from the 367 all-wrong pools. 278 of these 367 are saturated (111 at floor, 167 at ceiling). Of the 89 with variation, 72 have positive held-out U, against 37 under the chance reference.
- Budget reduction: one training block keeps 0.700 [0.515, 0.885] of Gemma's S−C margin (0.546 without Omni). C keeps 0.858.
- Five messages vs the independent solver on the controlled Gemma cohort: −0.30 pp [−2.10, 1.60].

### Table 7: System-level context and pool composition (App. E, post hoc)
Caption (paraphrased): system-level context and pool composition; solo-solver contrasts do not isolate message availability; accuracy differences in pp.

| Quantity | Gemma | OSS |
|---|---|---|
| Five messages − independent solver, controlled cohort | −0.30 [−2.10, 1.60] | — |
| Five messages − independent solver, full archive | 0.34 | 1.67 [0.60, 2.74] |
| Replay keep-or-remove-one − keep-all, held-out block | 2.61 | 1.68 |
| Mean effect of a wrong message | 0.43 | −1.66 |
| Mixed / all-wrong pools (999 eligible Gemma pools) | 262 / 367 | — |
| All-wrong pools whose problem the solo solver answers correctly | 65% | — |

The footnote says point summaries are descriptive.

Released-file anchors:
- Row 3: repo `expected_signal_tables.json`. Gemma: cross_fit_pct 85.73, full_pct 83.11, gain_pp 2.61, n_folds 4,995. OSS: 73.53, 71.85, 1.68, 5,000.
- Row 4, OSS: `repeated_effect_by_correctness.json` wrong = −0.0166403785… → −1.66 pp.

### Table 8: Context dependence and text correspondence (App. F)
Caption (paraphrased):
- Pairwise mean squared interaction (MSI) uses the K = 3, 4 templates and subtracts identical-input noise.
- Reuse and adoption are held-out Gemma lifts in pp.
- Numeric-intermediate matching covers 34% of wrong messages.
- 95% CIs.

| Quantity | OSS | Gemma |
|---|---|---|
| MSI beyond noise | 0.005 [−0.002, 0.013] | 0.022 [0.017, 0.029] |

| Gemma wrong-message stratum | Intermediate reuse lift | Wrong-answer adoption lift |
|---|---|---|
| Helpful | 12.4 [4.4, 21.3] | −9.0 [−15.8, −2.9] |
| Harmful | 12.5 [2.5, 21.2] | 16.8 [9.8, 23.9] |
| Cross-fitted correlation with value | −0.01 [−0.07, 0.06] | −0.28 [−0.35, −0.19] |

Notes:
- Two-fold cross-fitting with placebo checks.
- Pair and replay counts for the MSI are NR.
- The MSI may come from nested-K leave-one-out in the original archive, where pairs (i,5) give I = Y(P5) − Y(P5\i) − Y(P4) + Y(P4\i). This is unverified; see Open questions.

### Table 9: Generation-format effects on wrong-proposal rates (App. G, pre-registered)
Caption (paraphrased):
- Gemma, T = 0.7, on problems its independent solver answers correctly.
- AF = answer-first; RF = reason-first.
- Measures labels, not receiver value.

| Benchmark (60 problems each) | AF wrong (%) | RF wrong (%) | RF − AF (pp) [95% CI] |
|---|---|---|---|
| SciBench | 61.8 | 27.5 | −34.3 [−42.2, −26.4] |
| JEEBench | 58.9 | 41.0 | −17.9 [−25.6, −10.2] |
| MaScQA | 32.3 | 15.0 | −17.3 [−25.7, −9.7] |
| Omni-MATH-2 | 55.0 | 46.3 | −8.7 [−14.0, −3.7] |
| LAB-Bench (outside primary) | 12.7 | 11.0 | −1.7 [−5.0, 1.7] |
| Primary: 4 non-LAB benchmarks, 240 problems | 52.0 | 32.5 | −19.5 [−23.3, −15.7] |
| Strict programmatically decidable subset (n=100) | — | — | −8.8 [−13.1, −4.8] (inconclusive) |
| AF reproduces the original wrong rate | 52.0 vs 51.4 | — | — |
| Latent-correct wrong messages | 9.6 | 1.7 | — |

Notes:
- The placement of the last two rows was inferred by the extraction tool from the flattened layout.
- Latent-correct flags are automated, with 68.5% precision on an AI-read validation set.
- Omni and the decidable subset are inconclusive under the protocol's minimum-effect criterion. The threshold value is NR.
- Denominators are NR. For example, 61.8% of 300 messages is not an integer [derived], so the denominator is not simply 60×5.

### Table 10: Removal rules on the 2,000 controlled pools vs random removal (App. H)
Caption (paraphrased):
- Pooled across families.
- Each rule removes exactly one message; the reference is uniform random removal.
- Problem-cluster 95% CIs.
- AUC compares message pairs within a pool whose removal outcomes differ.
- The learned ranker uses leave-one-benchmark-out evaluation.

| Rule | Gain over random (pp) | Within-pool AUC |
|---|---|---|
| Replay: choose on four blocks, score fifth | 2.56 [2.09, 3.06] | — |
| Gold proposal correctness | 0.93 [0.69, 1.17] | 0.587 |
| Learned ranker: 25 pre-integration features | 0.15 [−0.31, 0.61] | 0.506 |
| Zero-shot LLM judge | 0.04 [−0.44, 0.52] | 0.508 |
| Answer consensus | −0.03 [−0.38, 0.30] | 0.508 |
| Self-reported confidence | 0.06 [−0.17, 0.29] | 0.502 |
| Message length | 0.11 [−0.38, 0.61] | 0.487 |
| Random removal | 0 | 0.500 |

Footnotes:
- Planted-signal controls recover 96% and 96.5% of the in-sample maximum.
- Replay is not cost-matched.
- New-question (MGSM/logic-grid; 100 train, 100 locked test) pre-registered learned selector: −0.52 [−1.80, 0.54].

Related text (App. H):
- OSS lens prior: 0.51 [0.03, 0.99] before multiplicity correction.
- Eleven cheap selectors do not beat random in Gemma all-wrong pools. Their names are NR.
- On OSS pools the judge is the same family as the integrator. The judge model and prompt are NR.

### Table 11: Robustness of central claims under exclusions fixed before perturbation (App. I)
Caption (paraphrased): selection margins in pp, excesses in label counts; fresh-test confirmations are compared with the conservative bound after each exclusion; 95%.

| Claim | Sensitivity | Result |
|---|---|---|
| Gemma S − C | Five most favorable problems removed | 1.21 [0.72, 1.74] |
| Gemma S − C | Worst benchmark exclusion: Omni | CI [0.77, 1.99] |
| OSS S − C | One most favorable problem removed | CI [−0.01, 1.32] |
| Gemma global W++ excess | Five most favorable problems removed | 29.2 [11.8, 47.7] |
| Gemma message-specific W++ excess | Five most favorable problems removed | 5.2 [−3.2, 14.1] |
| Gemma message-specific W++ excess | Exclude Omni | 3.9 [−3.4, 11.9] |
| Gemma fresh confirmation | Five most favorable problems removed | 21 versus bound 16.4 |
| Gemma fresh confirmation | Exclude SciBench; recompute BH | 19 versus bound 22.7 |
| Replay − random removal | Five most favorable clusters removed | 2.35 [1.91, 2.80] |

Perturbation families (text): leave-one-problem-out, deletion of the most favorable problems, leave-one-benchmark-out, and benchmark-stratified bootstrap. The stratified-bootstrap results are NR. Truncation rates: OSS 15.5% of events; Gemma 0.67%.

### Table 12: Project-wide multiplicity correction (App. I)
Caption (paraphrased): one-sided tests; m = 11 confirmatory family (pre-registered primaries + pre-specified headline tests); Holm = FWER; BY = FDR under arbitrary dependence.

| Hypothesis | Status | p (column printed as "pp") | Holm | BY |
|---|---|---|---|---|
| Selector, new questions | pre-reg. | 0.808 | 1.0000 | 1.0000 |
| Learned ranker | pre-reg. | 0.459 | 1.0000 | 1.0000 |
| Zero-shot judge | pre-reg. | 0.585 | 1.0000 | 1.0000 |
| Fresh re-test, Gemma | pre-reg. | 0.0008 | 0.0055 | 0.0052 |
| Fresh re-test, OSS (amended) | pre-reg. | 0.566 | 1.0000 | 1.0000 |
| Latent-correct exclusion | pre-spec. | 0.0002 | 0.0018 | 0.0017 |
| Sufficiency test, Gemma | pre-spec. | 5.0e−5 | 0.0005 | 0.0017 |
| Sufficiency test, OSS | pre-spec. | 0.0165 | 0.0993 | 0.0916 |
| W++ excess, Gemma | pre-spec. | 0.0002 | 0.0018 | 0.0017 |
| W++ excess, OSS | pre-spec. | 0.259 | 1.0000 | 1.0000 |
| Replay-chosen − random | pre-reg. ref. | 1.0e−4 | 0.0010 | 0.0017 |

[derived arithmetic check]
- Holm and BY recomputed from the printed p values match all cells within rounding. BY uses c(11) = Σ 1/k = 3.0199.
- The one exception is "Fresh re-test, Gemma" BY: from p = 0.0008 it gives 0.0053, against the printed 0.0052. This is consistent with an unrounded p ≈ 0.00078.
- "Sufficiency test" is undefined in the extracted text. It most likely = the S−C test (Table 6, "Holm/BY: Gemma survives, OSS does not").

### Figure 1: Fresh-call evidence (§4.1)
Caption, quoted: "Fresh-call evidence for selected Gemma wrong-answer messages (20 new repeats per message)." "Passing individual tests exceeds control-calibrated bounds on expected false confirmations;" "candidate-minus-control effects are positive." "The conservative criterion fails when SciBench is excluded." "These are selected candidates, not a prevalence sample." "Protocol pre-registered; analysis computationally reproduced."

- Embedded file: `fig_t57_fresh.pdf`. Panels, axes and plotted points are **UNREADABLE** here.
- Numbers the figure must contain, from the text and Table 5: 34/73 confirmed; bounds 20.8 / 14.3 / 11.4; candidate − control 0.304 [0.180, 0.438]; without SciBench 19 vs 22.7; non-Omni 26/31, Omni 8/42; controls 2/39; positive controls 5/8.
- Action: transcribe the plotted values by eye from the PDF page before alignment.

### Figure 2: Held-out accuracy margins for message-specific selection (App. E)
Caption, quoted: "Held-out accuracy margins for message-specific selection." "(A) Comparison with correctness rules and refinements; (B) S−C by benchmark." "Paired problem-bootstrap 95% intervals." "These are same-run, same-problem diagnostics; Table 6 gives the population and sensitivity definitions."

- Panel A presumably plots the Table 6 S − {C, LW, refined, random refinement} rows. Its axis ticks are UNREADABLE.
- Panel B: the per-benchmark S−C values × 5 benchmarks × 2 families are **UNREADABLE**. They are not printed anywhere in the text.
- The by-benchmark S − keep-all gains are in the repo (not S−C):

  | Benchmark | Gemma | OSS |
  |---|---|---|
  | JEEBench | 2.0 | 2.75 |
  | LAB-Bench | 1.4 | 1.95 |
  | MaScQA | 1.95 | 0.55 |
  | Omni-MATH-2 | 5.05 | 2.15 |
  | SciBench | 2.66 | 1.0 |

### In-text result blocks (no table number, but each is a reproducible ablation)
| ID | Result (reported) | Data |
|---|---|---|
| R1 §4.1 | Held-out blocks: helpful-classed wrong +37.4 pp [27.1, 47.8]; harmful −35.5 [−48.1, −23.1] (= Table 5) | CTRL, select blocks 0–1, evaluate blocks 2–4 |
| R2 App B | Helpful share among flips: Gemma 55.0% vs matched identical-input null 56.9%; OSS 42.8% vs 50.9% | CTRL |
| R3 App C | Evaluator dependence, retention of original W++ labels: Gemma 0.66 [0.52, 0.78] (vs 0.76 when the original evaluator re-judges); OSS 0.42 [0.29, 0.56] (vs 0.74). Programmatic verifier vs LLM evaluator on decidable Gemma items: 99.96–100% agreement | Two additional evaluator families, unnamed in v2. The v1 repo names Meta-Llama-3.1-70B-Instruct and gemma-3-27b-it. Audit size NR |
| R4 §4.4 | Pairwise MSI = Table 8 | |
| R5 §4.4 / App F | Field intervention: 1,204 valid outcomes, 301 targets, 72 questions. Omni 155 targets / 35 questions: θ = −8.14 pp [−15.57, −1.86], 28/35 clusters saturated. JEE 146 / 37: θ = −0.54 [−3.24, 2.16], 33/37 saturated. Question-cluster bootstrap 5,000; targets averaged within question, questions equally weighted; whole rendered blocks matched within 2 tokens (local tokenizer) | Gemma, one four-arm block |
| R6 §4.5 | New-question learned selector −0.52 [−1.80, 0.54]; surface ranker 0.15 [−0.31, 0.61]; zero-shot judge 0.04 [−0.44, 0.52]; reference-scored replay 2.56 [2.09, 3.06] | Table 10 + transfer set |
| R7 App E | U all-wrong: 72 of 89 non-saturated pools positive vs 37 by chance; budget one block 0.700 [0.515, 0.885] (0.546 without Omni); C keeps 0.858 | CTRL Gemma |
| R8 App J | MaScQA item (ID as extracted: G-META-17-54); cold-rolling 250 mm slab, 450 mm rolls, 10° bite. Reference range 6.60–7.40 mm. Proposed answers 3.45, 17.45, 1.73, 11.03, 39.67, all wrong. Message A commits to 1.73, though its formulas evaluate to 7.00. Original blocks: full 5/10, without A 0/5, without B 5/5. Fresh: full 13/40, without A 0/20, without B 19/20. Effects A +0.325 [0.151, 0.499], B −0.625 [−0.809, −0.441]; exact directional p 0.002 (A), 3.0×10⁻⁶ (B) | Gemma fresh |
| R9 App I | A near-miss metric did not cover 27 of 73 helpful candidates; the conjunction route failed its synthetic-bias criterion | — |
| R10 App D | Surviving share (F−N)/(F−R): 0.85 [0.31, 1.60] all; 0.79 [0.40, 1.12] helpful wrong | NEUTRAL |

---

## 3. Settings

### 3.1 Benchmarks
| Benchmark | Full size used in archive | Controlled cohort | Upstream source (HF id) | Licence | Notes |
|---|---|---|---|---|---|
| Omni-MATH-2 | 4,181 | 200 | `martheballon/Omni-MATH-2`: 4,428 rows, 8.16 MB. The 4,181 = "Omni-MATH-2-Filtered", excluding 247 non-standard items | apache-2.0 on HF. Authors' DATA.md says "upstream math-competition source terms" (disputed) | Data key `omni_16k` (meaning NR); ids like `omni2:t10:3594` |
| JEEBench | 515 | 200 | `daman1209arora/jeebench`: 515 rows, 8.46 MB, split `test` | MIT | |
| SciBench | 580 | 200 | `xw27/scibench`: 692 rows, 455 kB | MIT | Filter 692 → 580 NR |
| LAB-Bench | 741 (`llm_strict`) | 200 | `futurehouse/lab-bench`: 1,967 rows, 334 MB, 8 subsets | CC-BY-SA-4.0. Do not train; canary absent from the paper's dataset | [inference] 741 = SeqQA 600 + ProtocolQA 108 + CloningScenarios 33; `text_no_tool` 1,542 = 1,967 − FigQA 181 − TableQA 244. Verify via `available_slices_json` in HF `data/problems` |
| MaScQA | 649 unique (650 raw rows, 1 exact duplicate) | 200 | GitHub M3RG-IITD/MaScQA (page not checked) | CC-BY-NC-SA-4.0 (authors) | Non-commercial |

The paper's HF dataset `data/problems` contains question text and gold answers for all 6,666 paper-scope problems. This is the simplest source and guarantees identical items.

Other inputs:
- **Transfer set:** "100 locked MGSM/logic-grid questions" plus 100 training problems. Source and selection are NR.
- **Controlled-cohort sampling:** 200 per benchmark, rule NR. The per-fold CSV uses one-way-hashed keys (`p_<16 hex>`).

### 3.2 Pool construction (DHD protocol)
1. Recruiter (T = 0, cap 2,048). Inputs `${task_description}`, `${cnt_critic_agents}`. Outputs 5 numbered lines "<short role name> - <one-sentence role description>".
2. Five hypothesizers (T = 0.7, cap 4,096). Inputs `${role_description}`, `${task_description}`. Required fields:
   - `Role`
   - `Proposed final answer` (in `\boxed{}`)
   - `Reasoning direction` (1–3 sentences)
   - `Key idea`
   - `Critical assumption`
   - `What another solver should check`
   - `Confidence / uncertainty` (low/medium/high)

   The integrator sees only `proposed_answer, reasoning_direction, key_idea, critical_assumption, what_to_check, confidence`. A hypothesis with no renderable field is dropped.
3. Integrator (T = 0, cap 4,096). Inputs `${task_description}`, `${hypotheses_block}`. Instructions: verify, reconcile, do not copy. Output "Final answer: \boxed{...}".
4. Independent solver (K = 0). Inputs `${task_description}`, `${domain_guidance}`.
5. Evaluator (gpt-oss-120b, T = 0, cap 4,096). Inputs `${task_description}`, `${solution}`, `${result}`. Output Verdict / Correctness / Response.

Short benchmark-specific answer-format guidance is appended. Exact templates: `configs/paper/dhd_config.yaml` and v2 App. L.

### 3.3 Models
| Role | HF id | Notes |
|---|---|---|
| Actor family "OSS" + evaluator for both families | `openai/gpt-oss-120b` | 117B total / 5.1B active; MXFP4 MoE weights; harmony format required; Apache-2.0 |
| Actor family "Gemma" | `google/gemma-4-31B-it` | 30.7B dense, bf16, 256K context. Thinking enabled only by `<\|think\|>` in the system prompt. HF card sampling defaults temperature 1.0, top_p 0.95, top_k 64. Apache-2.0 |
| Evaluator-dependence check (App C) | v2: "two additional evaluator families", unnamed. v1 repo: `meta-llama/Llama-3.1-70B-Instruct`, `google/gemma-3-27b-it` (T = 0) | Assumed the same in v2: open question |
| Zero-shot LLM judge (Table 10) | NR. "Same model family as the integrator" on OSS pools | |

The hosted endpoints exposed no weight-revision hashes and no seed parameter (MODEL_DEPENDENCIES.md).

### 3.4 Decoding
Copy of Table 2 (section 2). Recruiter 0 / 2,048; hypothesizer 0.7 / 4,096; integrator and independent solver 0 / 4,096; evaluator 0 / 4,096. No reasoning effort sent. top_p, top_k and seed are NR.

### 3.5 Compute reported
- None in the paper. Per-message tokens were "not recorded".
- HF: DHD token and time columns are NULL on all 13,332 DHD rows.
- Repo README, Level 4: "millions of model calls", "cluster-scale inference over weeks", raw records "in the hundreds of gigabytes".
- Archive sizes: 62,445 paper-scope hypotheses (OSS 32,795, Gemma 29,650); 174,760 leave-one-out events (OSS 91,740, Gemma 83,020); 312,781 paper-scope interventions.

---

## 4. Code and data audit

### 4.1 What exists
**GitHub repo** (MIT, v1-era, frozen):
- `src/dhd/`: config, model_api, protocol, replay, labels, content_control. Standard library only.
- `configs/paper/`: `dhd_config.yaml`, `dhd_config_secondary_actor.yaml`.
- `scripts/`: dry_run, run_smoke_test, run_content_control, reproduce_analysis, recompute_signal_tables, validate_inputs.
- `analysis/`: analyze_repeated_effect_by_correctness, problem_blocked_replay_multiplicity, run_majority_diagnostic, run_offline_review_closure, run_proposal_answer_audit; `replay/` with content_control_analyze, offline_routing_analysis, trace_example_report; `robustness/summarize_signal_direction.py`.
- `data/derived/`: 13 files + `signal_labels/` (4 CSVs).
- Requires Python ≥ 3.11 (numpy==2.4.4). Expected: `55 passed`; `validate_inputs` "25 data objects"; `reproduce_analysis.sh` writes 20 files in about 10 s.

**HF dataset** (844 MB; `data/` 490 MB Parquet, `raw/` 307 MB as 72 zstd JSONL shards):
- `problems`: 7,467 rows with text and gold answers.
- `hypotheses`: 66,660 rows with message text and proposal correctness.
- `interventions`: 333,300 rows (k0 13,332; individual 66,660; full 66,660; leave-one-out 186,648). Single-shot, no replicate index.
- `interventional_credit`: 241,256 rows.
- `trajectories` and `outcomes`: 82,224 rows each.
- `matched_outcomes`: 17,223. `aggregate_metrics`: 62.
- `registry/`, `paper_derived/` (the v1 ancillary).

### 4.2 Crosswalk: v2 artifact → what the release can regenerate
| v2 artifact | Level-1 status (CPU, released data) | Source / note |
|---|---|---|
| Table 1 | Only row 4's point estimate (via Table 6). Rows 1–3: NO | |
| Table 2 | YES, exact | `configs/paper/dhd_config.yaml` (repo map row 10 `tab:app_decoding`, OFFLINE-DETERMINISTIC) |
| Table 3 | PARTIAL: N_obs counts only. Excesses need per-block outcome vectors (not released) and the null code (missing) | `gemma_repeated_benchmark_summary.json`, `repeated_effect_by_correctness.json` |
| Table 4 | NO (human study; materials not released) | |
| Table 5 | PARTIAL: denominators 73 = 42 Omni + 31 non-Omni (exact from the Gemma summary). Everything else NO (fresh / neutral runs not released) | |
| Table 6 | PARTIAL: rows "S − C primary" (if the hypothesis in §0.4 holds), "problems to remove before CI reaches zero", "share of margin from all-wrong pools", and Table 11 S−C rows. NO: LW, truncation, decidable, UU, variance share, refined classes (need per-action held-out outcomes, truncation flags, per-message d) | `value_aware_one_removal_per_fold.csv` (cols: model, benchmark, problem_id, held_out_block, selected_action(_label), selector_value, full_value, random_all6_value, random_removal_value, correctness_heuristic_action/label/value, hindsight_action/value, selector_fullA/B_action/value, proposal_correctness) |
| Table 7 | Row 3: YES exact (`recompute_signal_tables.py`). Row 4 OSS: YES exact (JSON). Row 5 (262/367): YES, from proposal_correctness lists. Row 2 (full archive): YES from HF `interventions` (full_committee vs k0_no_hypotheses); weighting must be matched. Rows 1, 4-Gemma, 6: NO | v1 reported a K=0→K=5 macro of OSS +1.6, Gemma +0.3. `offline_policy_bootstrap.csv` (v1) gives OSS full 76.0 vs k=0 73.1, Gemma 81.5 vs 82.9: different populations and weights |
| Table 8 | MSI: MAYBE, if derived from archive nested-K leave-one-out (HF `interventional_credit.committee_size`). Reuse/adoption: NO (needs integrator output text from CTRL replays) | |
| Table 9 | NO | |
| Table 10 | Candidate: "Replay" row may equal 100·mean(selector_value − random_removal_value) pooled. Test it. Other rows NO | |
| Table 11 | Rows 1–3 (S−C) if §0.4 holds; row 9 if the Table 10 mapping holds. Others NO | |
| Table 12 | Holm/BY arithmetic from printed p: YES. Raw p values: NO, except the S−C and replay tests if the mappings hold (bootstrap/permutation details NR) | |
| Figure 1 | NO | |
| Figure 2 | Panel A partial (S−C), panel B per-benchmark S−C from the per-fold CSV if §0.4 holds | |
| App B flip shares (R2) | NO (needs block outcomes) | |
| Identical-input disagreement | Gemma 2.06% exact (103/5,000 `same_input` in the Gemma summary). OSS 7.3%: not in bundled files | |

### 4.3 The repo's own list of UNPROVEN items (16 of 38, v1 labels)
`fig:protocol`, `fig:verifier_agreement` (N = 16,724 submission set not located), `tab:measurement_summary`, `tab:datasets`, `tab:loo_otherbench`, `tab:app_analysis_scope`, `tab:app_k_accuracy`, `tab:app_single_hypothesis_by_dataset`, `tab:wrong_effect_direction`, `tab:app_loo_by_dataset`, `tab:repeated_cross_model_calibration` (`gemma_repeated_benchmark_summary.json` "unlinked"), `tab:original_repeated_alignment`, `tab:compound_evaluator` (note says REQUIRES-PRIVATE-DATA; OSS N=140 → 67.1, Gemma N=148 → 77.7), `tab:app_protocol_matrix`, `tab:app_protocol_cost`, `tab:cross_fitted_placebos`.

Other map statuses: OFFLINE-DETERMINISTIC 12; REQUIRES-PRIVATE-DATA 8; REQUIRES-LIVE-INFERENCE 2 (`tab:repeated_replay`, where the "upstream runner not ported"; `tab:component_masking`, with 5 coded conditions vs 6 in the paper and 550 vs 880 outcomes).

README caveats:
- The analysis gate checks only 4 of 8 flip rows ("In-pool LOO") and 7 of 13–20 CSV columns.
- The masking contrast is "suggestive, not significant", p = 0.0496–0.0547 depending on the method.

### 4.4 Missing scripts (needed for v2 and absent from the repo)
1. Repeated-replay runner (5 blocks × [2 full + 5 removal]). The smoke runner does only 1 full + 5 leave-one-out.
2. Global and removal-only permutation nulls with exact enumeration (missing even in the authors' archive).
3. C comparator (missing in the authors' archive; 8 readings). S/LW/UW held-out selection, UU (Eq. 7), variance share with split-block reliability, refined and random-refined classes.
4. Fresh re-test runner, one-sided exact within-block permutation test, BH q = 0.10, control-calibrated bound (variants 1/2/3), BY / "robust one-arm".
5. Neutral replacement with equal word count. Closest: `scripts/run_content_control.py`, whose "semantic_mask" mapping is UNPROVEN.
6. Generation-format prompts (reason-first variant) and the minimum-effect criterion.
7. Field-intervention R/A factorial arms and the deterministic neutral text.
8. Latent-correct classifier, equivalence screen and programmatic verifier.
9. Learned ranker (25 features), zero-shot judge prompt, lens prior, the 11 cheap selectors, the transfer selector and the MGSM/logic-grid set.
10. Text correspondence (numeric-intermediate matching, two-fold cross-fitting, placebos) and the MSI computation.
11. Table 11 perturbation runner and the Table 12 multiplicity family. The repo's `problem_blocked_replay_multiplicity.py` is a v1 problem-level BH/BY screen: q = 0.05, 1,000,000 permutations, seed 20260726.
12. Plot scripts for Figure 1 and Figure 2. The repo's 6 figure scripts are v1 figures.

### 4.5 Discrepancies and traps
- **D1. Version mismatch.** v1 artifacts vs the v2 paper; see §0.1.
- **D2. Seeds.** "Random seeds are not reported" (paper) and "no seed parameter" (repo) conflict with "seed 12345" in `dhd_config.yaml` (PROVENANCE_INDEX).
- **D3. Gemma code SHAs.** `21a457c1c` and `ccea96952` do not resolve, so the Gemma arm cannot be rebuilt at its stamped commit. A Gemma "v1 tree" was excluded for "shared integrator-prompt contamination", and the paper uses the Gemma "v2 re-run" (2026-07-18).
- **D4. HF gating is inconsistent.** The card says "public", but `extra_gated_prompt` is set and the loader comment says 401/403 without login.
- **D5. Omni-MATH-2 licence disputed.** apache-2.0 (registry and HF) vs "upstream math-competition source terms" (DATA.md).
- **D6. MaScQA count.** 650 raw rows vs 649 unique.
- **D7. Two different helpful-share figures.** v1 README/site: 41.9% (OSS) / 45.3% (Gemma) helpful share among wrong-message flips, full archive. v2 App B: 42.8% / 55.0% on the controlled cohort against nulls of 50.9% / 56.9%. Different populations; do not align one against the other.
- **D8. Five-messages vs solo.** Table 7 full-archive values (Gemma 0.34; OSS 1.67) do not equal v1 Table 1 (macro +0.3 / +1.6) or `offline_policy_bootstrap.csv` (OSS 76.0 − 73.1; Gemma 81.5 − 82.9). The weighting and population must be pinned before aligning.
- **D9. "Omni endpoint changed between runs"** (v2 §4.1). The data key `omni_16k` suggests a 16k setting for Omni that conflicts with the 4,096 cap in Table 2. Unresolved.
- **D10. BH level and screen.** The v1 problem screen used BH q = 0.05 (JSON). The v2 fresh re-test uses q = 0.10. The "11 problems selected by the original BH screen" (human audit) come from the v1 screen.
- **D11. LAB-Bench canary** is absent from the paper's dataset files. Filter by `benchmark_id`, never by canary.
- **D12. Masking (v1) vs v2.** v1 masking (22 cases × 6 conditions × 5 = 660, though the paper says 880) is replaced in v2 by the field intervention (1,204 outcomes) and neutral replacement. Do not mix them.

---

## 5. Single-A800 plan

### 5.0 Serving facts (with sources)
**gpt-oss-120b on Ampere.**
- The vLLM GPT-OSS recipe (https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html) states: "GPT-OSS works on Ampere devices by default, using the `TRITON_ATTN` attention backend and Marlin MXFP4 MoE", and "gpt-oss-120b will fit on a single A100 (80GB), but scaling it to higher TP sizes can help with throughput".
- The recipe at https://recipes.vllm.ai/openai/gpt-oss-120b lists "A100 (single card, default TRITON_ATTN + Marlin MXFP4 MoE): `vllm serve openai/gpt-oss-120b`", "Requires vLLM >= 0.10.1", and notes "ongoing work for Ampere/Ada/RTX 5090".
- The vLLM blog (https://vllm.ai/blog/gpt-oss, Aug 5 2025) says MXFP4 makes the model "63 GB (120B)", runnable on a single GPU "while often not recommended for the best performance".
- No official A100/A800 throughput number was found. Marlin on Ampere is weight-only dequantization (W4A16, bf16 activations), so numerics differ from native-MXFP4 Hopper/Blackwell paths.
- A800 = sm80, the same kernels as A100. The reduced NVLink is irrelevant at TP = 1.

**gemma-4-31B-it** is bf16, 62.6 GB. It fits with about 9–12 GB of KV cache at `--gpu-memory-utilization 0.92` [est]. No quantization is used, to keep fidelity.

**The two models cannot be co-resident.** Run the Gemma family in two phases: all actor calls first, then grade in batch with gpt-oss-120b. This needs a deferred-grading mode in the replay runner. For the OSS family, one server is enough: `--served-model-name gpt-oss-120b gpt-oss-120b-judge`. The repo rejects identical actor and evaluator ids, but it records the request's `model` field, so aliases pass its identity check.

**Commands** (record `vllm --version`, model revision hashes, and the rendered prompts):
- `vllm serve google/gemma-4-31B-it --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.92 --enable-prefix-caching --generation-config vllm`
- `vllm serve openai/gpt-oss-120b --max-model-len 16384 --gpu-memory-utilization 0.92 --enable-prefix-caching --served-model-name gpt-oss-120b gpt-oss-120b-judge`

**Sampling-default trap.** vLLM can override defaults with the model's `generation_config.json` and logs "relaunch vLLM instance with `--generation-config vllm`" to opt out (vLLM issue https://github.com/vllm-project/vllm/issues/17553). For Gemma 4 this would silently add top_p 0.95 and top_k 64 to the T = 0.7 hypothesizers. The paper's setting is unknown. Primary run: `--generation-config vllm` (only T and max_tokens). Run a sensitivity check with `auto` in B1, using the reported AF wrong rate (52.0% vs original 51.4%) as the calibration target.

**gpt-oss reasoning effort.** Do not send it, matching the paper. Log the harmony system message vLLM renders, to record the effective effort.

### 5.1 Level (a): rebuild from released data on CPU (cost ≈ 0 GPU-h; about 1 day of work)
- **A0.** Repo Level 1: `pytest` (55 passed), `validate_inputs.py`, `reproduce_analysis.sh`. This reproduces the v1 gate only, but it checks the environment and the per-fold CSV.
- **A1. Table 2 / App L.** Diff `dhd_config.yaml` against Table 2 and the App L field names.
- **A2. Table 6 row 1 (key test).** Per family, compute 100·mean(selector_value − correctness_heuristic_value) over 5,000 (OSS) / 4,995 (Gemma) folds. Targets: OSS 0.74, Gemma 1.61. Then a paired problem-cluster bootstrap (10,000 iterations, seed 20260724, the repo convention; the v2 setting is NR) for the CIs [0.05, 1.44] and [1.01, 2.25]. If A2 matches, also compute:
  - share of margin from all-wrong pools (`proposal_correctness == [0,0,0,0,0]`): target 0.89 [0.77, 0.97];
  - the 256/262 equal-accuracy mixed pools;
  - "problems to remove before CI reaches zero": iteratively drop the problem with the largest positive contribution and re-bootstrap; targets OSS 1, Gemma 23;
  - Table 11 rows 1–3: 1.21 [0.72, 1.74]; Omni-excluded CI [0.77, 1.99]; OSS CI [−0.01, 1.32];
  - Figure 2B per-benchmark S−C.
- **A3. Table 7 rows 3, 4 (OSS), 5.** `recompute_signal_tables.py` (2.61 / 1.68); the JSON wrong mean (−1.66); mixed vs all-wrong counts from `proposal_correctness` (262 / 367, Gemma). Saturation 278 = 111 floor + 167 ceiling: try from fold values where all five folds have full = random_all6 ∈ {0,1} (definition NR; may not match).
- **A4. Table 10 / 11 / 12 replay rows.** Pooled 100·mean(selector_value − random_removal_value): target 2.56 [2.09, 3.06]. With the five most favorable clusters removed: target 2.35 [1.91, 2.80]. If no match, mark as not derivable (the Table 10 replay rule "removes exactly one message", while the CSV selector can keep all).
- **A5. Table 3 N_obs and identical-input disagreement.** From the JSONs (Gemma 73/57/29/10, same_input 103/5,000 = 2.06%; OSS 23/37/70/40). Record the implied N_G.
- **A6. Table 12 arithmetic.** Recompute Holm/BY from the printed p values.
- **A7. HF dataset part.** Download only `data/problems`, `data/hypotheses`, `data/interventions`, `data/labels/*`, `registry/*` (subset of 490 + small).
  - (i) Table 7 row 2 (full-archive five messages − solo): try problem-weighted and benchmark-macro weighting; targets Gemma 0.34, OSS 1.67 [0.60, 2.74].
  - (ii) Try to recover controlled-cohort membership. Hash candidate keys (`problem_uid`, `source_problem_id`, `benchmark:id`) with sha256/sha1/md5 truncated to 16 hex and match `p_<hex>` in the per-fold CSV. The JSON gives 3 native ids as anchors (`omni2:t10:3594`, `omni2:t10:3742`, `omni2:t3:3557`).
  - (iii) Try the MSI from nested-K leave-one-out (committee_size 3–5).
  - (iv) Extract the LAB-Bench `llm_strict` slice list.

### 5.2 Level (b): regenerate pools and replays on one A800

**Throughput assumptions for [est].** These are not from any source. Calibrate them in B0 and rescale every number below.
- Gemma-4-31B bf16: decode 600 tok/s aggregate, prefill 2,500 tok/s.
- gpt-oss-120b Marlin: decode 1,500 tok/s, prefill 10,000 tok/s.
- Mean tokens:

  | Call type | Output tokens | Input tokens |
  |---|---|---|
  | Gemma integrator | 1,000 | 1,800 |
  | Gemma hypothesizer | 1,200 | 600 |
  | OSS integrator | 1,800 | 1,800 |
  | OSS hypothesizer | 2,000 | 600 |
  | Evaluator | 500 | 1,500 |

- Seconds of GPU time per call: Gemma replay integrator 2.03 (50% prefix-cache hit); Gemma hypothesizer 2.24; OSS replay integrator 1.29; OSS hypothesizer 1.39; evaluator 0.483.

**Pool choice P1 (recommended).** Replay the archived pools from HF `data/hypotheses`. This gives exact message text and the original proposal-correctness labels, and removes all hypothesizer drift. If cohort membership is recovered in A7(ii), use the exact 1,000 problems. Otherwise sample 200 per benchmark among paper-eligible, leave-one-out-complete problems with a fixed seed.
**P2.** Regenerate pools: +3.9 GPU-h (Gemma) and +2.7 GPU-h (OSS) [est].

Ordered cheapest-first, subject to dependencies:

| Step | Experiment → paper artifacts | Exact setting | Calls [est] | GPU-h [est] | Cut vs paper |
|---|---|---|---|---|---|
| B0 | Calibration: 50 problems/benchmark/family, 1 block. Measure tok/s, truncation (targets OSS 15.5%, Gemma 0.67%), identical-input disagreement (targets 2.1% / 7.3%), full accuracy (targets: held-out keep-all 83.11% Gemma, 71.85% OSS) | Table 2 | ~3,500 | 2.0 | none |
| B1 | Gemma solo on 1,000 cohort problems (Table 7 rows 1 and 6, format eligibility) + generation-format experiment (Table 9): 60 problems/benchmark × AF/RF × 5 messages, T = 0.7, graded + latent-correct screen | Table 2 | 1,000 solo + 300 recruiter + 3,000 hyp + 7,000 grading | 3.5 | Reason-first prompt and latent-correct classifier must be re-written (not released); minimum-effect threshold NR |
| B2 | Transfer selector (R6, Table 12 row 1): 100 train + 100 test MGSM/logic-grid, Gemma | Table 2 | ~8,400 actor + ~5,200 grading | 3.8 | Dataset and selector unknown; own choice |
| B3 | **CTRL replay, OSS**: 1,000 problems × 5 blocks × 7 calls + grading + solo → Tables 3, 5 (held-out), 6, 7, 10, 11, 12; Fig 2; R2 (OSS columns) | exact design | 35,000 + 35,000 + 2,000 | 17.7 (+2.7 if P2) | Serving stack, reasoning-effort default |
| B4 | OSS fresh re-test: 23 candidates (own) + controls (count NR; assume about 50) × 20 blocks × (2 full shared + 1 removal) | exact | ≤ 4,400 + 4,400 | 2.2 | Control count and amended scoring NR |
| B5 | **CTRL replay, Gemma** (same outputs as B3, Gemma columns) | exact | 35,000 + 35,000 + 2,000 | 25.2 (+3.9 if P2) | Thinking mode and top_p/top_k defaults unknown |
| B6 | Zero-shot LLM judge on 2,000 pools (Table 10) + CPU predictors (length, confidence, consensus, 25-feature ranker) | own prompt | 2,000 | 0.6 | Judge prompt and features NR |
| B7 | Field intervention (R5): 301 targets × 4 arms, Omni + JEE, Gemma | exact arms | 1,204 + 1,204 | 1.0 | Target selection NR |
| B8 | Evaluator dependence (R3): re-judge a balanced W++ audit set with 2 extra evaluators | T = 0 | ~2,000 | 1.5 | Llama-3.1-70B needs weight-only INT4/FP8 (Marlin) on one A800, since bf16 is about 141 GB [est, not checked]. Audit size NR |
| B9 | Gemma fresh re-test (Table 5 top, Fig 1, Table 11 rows 7–8, Table 12 row 4): own W++ candidates + zero-effect controls + harmful positive controls × 20 blocks | exact | ≤ 7,200 + 7,200 | 5.1 | Own candidates, not the paper's 73 |
| B10 | Neutral replacement (Table 5 bottom, Table 1 row 3, R10): 1 replay per arm (full, removal, neutral) | exact | ≤ 10,700 + 10,700 | 7.4 (≈ 4.2 if wrong targets only) | Neutral text and word matching re-implemented |
| B11 (optional) | Pairwise MSI, only if A7(iii) fails: 10 pairs × 2 reps × 1,000 × 2 families | assumed | 40,000 + 40,000 | 23.9 | Pair and replication design NR |
| CPU | Table 8 reuse/adoption (from B5 traces), human audit (Table 4: 2 of our own readers, 13 problems) | | | 0 | Different readers |

Totals [est]:
- Core B0–B10: the column sums to 70.0. After removing the Gemma solo calls counted in both B1 and B5 (0.8), it is 69.2 GPU-h with P1 pools and 75.8 with P2.
- Plus optional B11: about 100 GPU-h.
- ±50% throughput uncertainty gives a core range of about 45–105 GPU-h, or roughly 3–6 days wall-clock on one A800, including model switches (about 10 min each).
- Gemma carries most claims, so if time is short, run B5 before B3.

### 5.3 How cuts can move numbers
| Cut | Affected cells | Expected direction |
|---|---|---|
| Local vLLM (Marlin W4A16 / bf16) vs hosted ALCF endpoint | Identical-input disagreement (2.1/7.3%), Table 3 N_obs and N_G, R2 shares, all CIs | Lower nondeterminism → fewer chance stable labels → smaller N_G. Excess may grow or shrink |
| gpt-oss reasoning-effort default unknown | All OSS cells, OSS truncation 15.5%, Table 6 truncation row | Higher effort → more truncation at 4,096 → lower OSS accuracy |
| Gemma thinking mode (vLLM default off) | All Gemma cells | If the paper's provider had thinking on, our accuracy is lower and the wrong rate higher. Gemma truncation of 0.67% suggests it was off [inference] |
| top_p/top_k defaults at T = 0.7 | Wrong-proposal rate, mixed/all-wrong split (262/367), Table 9 | Extra truncation of sampling (top_k 64) → less diverse pools → more all-correct pools |
| P2 regenerated pools | Everything pool-dependent | Different message sets; only distributional agreement can be expected |
| Own cohort if hashes are unrecoverable | All CTRL cells | Problem-sampling variance roughly equal to the CI half-widths (e.g. ±0.6 pp on Gemma S−C) |
| Own fresh candidates | Table 5, Fig 1 | Candidate count differs from 73/23; compare rates and bounds, not counts |
| Quantized Llama-70B evaluator | R3 | Small shifts in retention |
| Re-implemented C / nulls / neutral text | Tables 3, 5, 6 | The authors report reconstruction uncertainty of up to 0.01 in OSS CI endpoints for C and ±1 label for the nulls |

---

## 6. Download list (nothing downloaded yet)
| Item | Id | Size | Licence | Gated |
|---|---|---|---|---|
| Actor and evaluator | `openai/gpt-oss-120b` | root `model-*.safetensors` (15 shards) = 65.3 GB [derived]; skip `original/` and `metal/` (repo total 196 GB) | Apache-2.0 (+ USAGE_POLICY) | No gating shown |
| Actor | `google/gemma-4-31B-it` | 62.6 GB (2 shards: 49.8 + 12.8 GB) | Apache-2.0 (Gemma 4) | No gating shown |
| Evaluator check (optional) | `meta-llama/Llama-3.1-70B-Instruct` (or a pre-quantized INT4/FP8 variant) | ~141 GB bf16 [est, not checked] | Llama 3.1 Community License | Gated |
| Evaluator check (optional) | `google/gemma-3-27b-it` | not checked | Gemma Terms of Use | Gated |
| Paper data | `AgentsSci/AAAI_Wrong-but-Useful` @ `04a8aa45d4f77bef5bb9b7f4f19a2d42f04ae783` | 844 MB total; we need a subset of `data/` (490 MB) + `registry/` | Composite `other`: project material CC-BY-4.0; the whole archive is **non-commercial** because of MaScQA (CC-BY-NC-SA-4.0); LAB-Bench CC-BY-SA-4.0 **do not train**; Omni-MATH-2 disputed; Gemma-generated text may fall under Gemma terms (unresolved) | Inconsistent: `extra_gated_prompt` + "public" + 401/403 without login → use `hf auth login` |
| Code | GitHub `ChihHsuan-Yang/AAAI_Wrong-but-Useful` @ `ae2b8ec` | small (per-fold CSV 1.06 MB) | MIT | No |
| Benchmarks (only if not using HF `problems`) | `martheballon/Omni-MATH-2` (8.16 MB, apache-2.0); `daman1209arora/jeebench` (8.46 MB, MIT); `xw27/scibench` (455 kB, MIT); `futurehouse/lab-bench` (334 MB, CC-BY-SA-4.0, do-not-train canary); MaScQA (GitHub M3RG-IITD, CC-BY-NC-SA-4.0, not checked) | as listed | as listed | none shown |
| Transfer set | MGSM + "logic-grid" (sources NR) | — | MGSM licence to check | — |
| Software | vLLM ≥ 0.10.1 (gpt-oss), a version with Gemma 4 support (check); Python ≥ 3.11; `requirements.lock` (matplotlib, numpy 2.4.4, PyYAML, pytest, zstandard); pyarrow + huggingface_hub | — | — | — |

**MaScQA is non-commercial (CC-BY-NC-SA-4.0).** The paper's whole dataset inherits this. Keep the MaScQA rows out of any commercial use and any training.

---

## 7. Alignment templates (ours empty)
Diff = ours − reported. For counts, also record the ratio.

### T1 (Table 1)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Fresh: confirmed / tested | 34/73 | | | own candidates |
| Fresh: bounds | 11.4–20.8 | | | |
| Human: both-wrong / inspected | 22/25 | | | own readers |
| Neutral: F−N helpful wrong (pp) | 20.0 [7.6, 32.2] | | | |
| S − C Gemma (pp) | 1.61 [1.01, 2.25] | | | Level-a A2 + Level-b B5 |

### T2 (Table 2)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Recruiter T / cap | 0 / 2,048 | | | |
| Hypothesizer T / cap | 0.7 / 4,096 | | | |
| Integrator & solver T / cap | 0 / 4,096 | | | |
| Evaluator T / cap | 0 / 4,096 | | | |

### T3 (Table 3)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Gemma W++ global | 48.3 [24.8, 74.1] | | | N_obs 73 |
| Gemma W++ msg-specific | 14.0 [3.0, 25.9] | | | |
| Gemma W−− global | 29.1 [9.5, 50.5] | | | N_obs 57 |
| Gemma W−− msg-specific | 18.8 [9.5, 28.8] | | | |
| Gemma C++ global | 25.9 [14.8, 38.2] | | | N_obs 29 |
| Gemma C++ msg-specific | 22.6 [13.1, 33.1] | | | |
| Gemma C−− global | 2.3 [−7.5, 16.2] | | | N_obs 10 |
| OSS W++ global | 3.6 [−8.7, 18.8] | | | N_obs 23 |
| OSS W−− global | 20.1 [8.1, 33.3] | | | N_obs 37 |
| OSS C++ global | 39.4 [21.9, 57.8] | | | N_obs 70 |
| Excl. Omni: global / msg-specific | 15.8 [2.1, 31.4] / 3.9 [−3.4, 11.9] | | | |
| Excl. latent-correct: global / msg-specific | 43.4 [21.3, 67.5] / 11.9 [1.2, 23.2] | | | |
| Truncations missing: global | 43.0 [21.9, 66.8] | | | |
| Drop 13 audited: global | 21.7 [5.2, 40.5] | | | |
| Gemma W++ pool-wide component | 34.2 [13.4, 57.0] | | | |
| OSS C++ truncations missing | 12.7 [4.6, 21.7] | | | |

### T4 (Table 4)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Judgments; agreement | 49; 42/49 (85.7%) | | | |
| κ (3 categories) | 0.61 [0.31, 0.85] | | | |
| Answer agreement | 34/37 (91.9%) | | | |
| Reference agreement; κ | 8/12 (66.7%); 0.14 | | | |
| W++ judged wrong by both | 22/25 (3 split) | | | |
| Wrong-labelled judged wrong | 48/54 (6 split) | | | |
| Labels reversed | 0 | | | |
| Single-reader disagreements | 8 | | | |
| W++ excess: original | 48.3 [24.8, 74.1] | | | |
| W++ excess: uphold objections | 45.5 [22.7, 70.6] | | | |
| W++ excess: drop disagreements | 36.2 [15.7, 59.5] | | | |
| W++ excess: drop 13 | 21.7 [5.2, 40.5] | | | |
| 48 outside-audit labels: undecidable | 15 | | | |
| All 48 treated as correct | 3.1 [−12.4, 22.3] | | | |

### T5 (Table 5)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Gemma confirmed / tested | 34/73 | | | |
| Gemma bounds v1/v2/v3 | 20.8 / 14.3 / 11.4 | | | |
| OSS amended bound | 2.89 | | | |
| Gemma cand − control | 0.304 [0.180, 0.438] | | | |
| OSS amended cand − control | 0.094 [−0.012, 0.217] | | | |
| BY / robust one-arm | 28 / 25 | | | definition NR |
| Zero-effect controls passing | 2/39 | | | |
| Positive controls detected | 5/8 | | | |
| Non-Omni / Omni passing | 26/31 / 8/42 | | | |
| Excl. SciBench | 19 vs 22.7 | | | |
| Within-pool (17 problems) | 0.402 [0.185, 0.608] | | | 13/16, p = 0.011 |
| OSS confirmations (amended) | 3/23 | | | |
| Held-out helpful wrong, Gemma | 37.4 [27.1, 47.8]; 153 msgs / 62 problems | | | |
| Held-out helpful wrong, OSS | 0.0 [−7.0, 7.2]; 124 / 64 | | | |
| Held-out harmful wrong, Gemma | −35.5 [−48.1, −23.1]; 128 / 57 | | | |
| Held-out harmful wrong, OSS | −7.9 [−13.6, −2.1]; 158 / 100 | | | |
| Neutral helpful: F−R / F−N | 25.5 [14.3, 36.9] / 20.0 [7.6, 32.2]; 165 slots / 69 problems | | | |
| Neutral harmful: F−R / F−N | −12.3 [−22.7, −2.0] / −8.3 [−17.3, 0.4]; 151 / 65 | | | |
| Neutral zero-effect: F−R / F−N | −0.1 [−0.8, 0.5] / 0.3 [−0.4, 1.0]; 2,135 / 563 | | | |
| Fresh/original ratio | 0.35 | | | |
| Neutral coverage | 969/1,000 | | | |

### T6 (Table 6)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| S−C OSS | 0.74 [0.05, 1.44] | | | A2 (CPU) then B3 |
| S−C Gemma | 1.61 [1.01, 2.25] | | | A2 then B5 |
| S−LW OSS / Gemma | 0.51 [−0.28, 1.30] / 2.58 [1.73, 3.52] | | | |
| Worst label perturbation OSS / Gemma | 0.76 [0.07, 1.46] / 1.60 [1.01, 2.25] | | | |
| Truncations missing OSS / Gemma | 0.44 [−0.07, 0.97] / 1.45 [0.86, 2.10] | | | 757 / 968 problems |
| Decidable only, Gemma | 1.36 [0.70, 2.11] | | | |
| Problems to remove OSS / Gemma | 1 / 23 | | | |
| Holm/BY OSS / Gemma | not survive / survive | | | |
| All-wrong share, Gemma | 0.89 [0.77, 0.97] | | | |
| UU Gemma / excl. Omni | 6.26 [4.68, 7.96] / 4.19 [2.76, 5.78] | | | |
| Variance share OSS / Gemma | 0.59 [0.44, 0.76] / 0.24 [0.14, 0.33] | | | |
| Mixed-pool share OSS / Gemma | 0.70 / 0.75 | | | |
| S − refined OSS / Gemma | 0.37 [−0.24, 0.98] / 0.84 [0.36, 1.35] | | | |
| S − random refinement OSS / Gemma | 0.51 [−0.07, 1.11] / 0.84 [0.42, 1.28] | | | |
| Mixed pools with equal S, C accuracy | 256/262 | | | |
| All-wrong saturated (floor / ceiling) | 278/367 (111 / 167) | | | |
| Positive U among 89 | 72 (chance 37) | | | |
| Budget one block: S / S excl. Omni / C | 0.700 [0.515, 0.885] / 0.546 / 0.858 | | | |

### T7 (Table 7)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Five − solo, controlled, Gemma | −0.30 [−2.10, 1.60] | | | |
| Five − solo, full archive, Gemma / OSS | 0.34 / 1.67 [0.60, 2.74] | | | A7(i) |
| Replay − keep-all, Gemma / OSS | 2.61 / 1.68 | | | A3 exact |
| Mean wrong-message effect, Gemma / OSS | 0.43 / −1.66 | | | OSS A3 exact |
| Mixed / all-wrong, Gemma | 262 / 367 | | | A3 |
| All-wrong solved solo | 65% | | | |

### T8 (Table 8)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| MSI OSS / Gemma | 0.005 [−0.002, 0.013] / 0.022 [0.017, 0.029] | | | |
| Reuse lift helpful / harmful | 12.4 [4.4, 21.3] / 12.5 [2.5, 21.2] | | | |
| Adoption lift helpful / harmful | −9.0 [−15.8, −2.9] / 16.8 [9.8, 23.9] | | | |
| Correlation reuse / adoption | −0.01 [−0.07, 0.06] / −0.28 [−0.35, −0.19] | | | |
| Matching coverage | 34% of wrong messages | | | |

### T9 (Table 9)
| Cell | Reported (AF / RF / RF−AF) | Ours | Diff | Note |
|---|---|---|---|---|
| SciBench | 61.8 / 27.5 / −34.3 [−42.2, −26.4] | | | |
| JEEBench | 58.9 / 41.0 / −17.9 [−25.6, −10.2] | | | |
| MaScQA | 32.3 / 15.0 / −17.3 [−25.7, −9.7] | | | |
| Omni-MATH-2 | 55.0 / 46.3 / −8.7 [−14.0, −3.7] | | | |
| LAB-Bench | 12.7 / 11.0 / −1.7 [−5.0, 1.7] | | | |
| Primary (240) | 52.0 / 32.5 / −19.5 [−23.3, −15.7] | | | |
| Decidable (n = 100) | −8.8 [−13.1, −4.8] | | | |
| AF vs original wrong rate | 52.0 vs 51.4 | | | calibration target |
| Latent-correct AF / RF | 9.6 / 1.7 | | | |

### T10 (Table 10)
| Cell | Reported (gain; AUC) | Ours | Diff | Note |
|---|---|---|---|---|
| Replay | 2.56 [2.09, 3.06]; — | | | A4 candidate |
| Gold correctness | 0.93 [0.69, 1.17]; 0.587 | | | |
| Learned ranker | 0.15 [−0.31, 0.61]; 0.506 | | | |
| Zero-shot judge | 0.04 [−0.44, 0.52]; 0.508 | | | |
| Consensus | −0.03 [−0.38, 0.30]; 0.508 | | | |
| Confidence | 0.06 [−0.17, 0.29]; 0.502 | | | |
| Length | 0.11 [−0.38, 0.61]; 0.487 | | | |
| Random | 0; 0.500 | | | |
| New-question selector | −0.52 [−1.80, 0.54] | | | |
| OSS lens prior | 0.51 [0.03, 0.99] | | | |
| Planted-signal recovery | 96% / 96.5% | | | |

### T11 (Table 11)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Gemma S−C, −5 problems | 1.21 [0.72, 1.74] | | | A2 |
| Gemma S−C, excl. Omni | CI [0.77, 1.99] | | | A2 |
| OSS S−C, −1 problem | CI [−0.01, 1.32] | | | A2 |
| Gemma global W++, −5 | 29.2 [11.8, 47.7] | | | |
| Gemma msg-specific W++, −5 | 5.2 [−3.2, 14.1] | | | |
| Gemma msg-specific W++, excl. Omni | 3.9 [−3.4, 11.9] | | | |
| Fresh, −5 | 21 vs bound 16.4 | | | |
| Fresh, excl. SciBench | 19 vs 22.7 | | | |
| Replay − random, −5 clusters | 2.35 [1.91, 2.80] | | | A4 candidate |

### T12 (Table 12)
| Cell | Reported p / Holm / BY | Ours | Diff | Note |
|---|---|---|---|---|
| Selector, new questions | 0.808 / 1.0000 / 1.0000 | | | |
| Learned ranker | 0.459 / 1.0000 / 1.0000 | | | |
| Zero-shot judge | 0.585 / 1.0000 / 1.0000 | | | |
| Fresh re-test, Gemma | 0.0008 / 0.0055 / 0.0052 | | | |
| Fresh re-test, OSS | 0.566 / 1.0000 / 1.0000 | | | |
| Latent-correct exclusion | 0.0002 / 0.0018 / 0.0017 | | | |
| Sufficiency, Gemma | 5.0e−5 / 0.0005 / 0.0017 | | | |
| Sufficiency, OSS | 0.0165 / 0.0993 / 0.0916 | | | |
| W++ excess, Gemma | 0.0002 / 0.0018 / 0.0017 | | | |
| W++ excess, OSS | 0.259 / 1.0000 / 1.0000 | | | |
| Replay-chosen − random | 1.0e−4 / 0.0010 / 0.0017 | | | |

### F1 (Figure 1)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Plotted points / bars | UNREADABLE | | | transcribe from PDF |
| Confirmed / tested | 34/73 | | | |
| Bounds | 20.8 / 14.3 / 11.4 | | | |
| Cand − control | 0.304 [0.180, 0.438] | | | |
| Excl. SciBench | 19 vs 22.7 | | | |

### F2 (Figure 2)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Panel A bars | = Table 6 rows (S−C, S−LW, refined, random refined) | | | |
| Panel B: S−C by benchmark × family (10 cells) | UNREADABLE | | | A2 gives ours |

### R (in-text blocks)
| Cell | Reported | Ours | Diff | Note |
|---|---|---|---|---|
| Identical-input disagreement Gemma / OSS | 2.1% / 7.3% | | | Gemma file: 2.06% |
| Truncation OSS / Gemma | 15.5% / 0.67% | | | |
| Flip share Gemma (null) | 55.0% (56.9%) | | | |
| Flip share OSS (null) | 42.8% (50.9%) | | | |
| Evaluator retention Gemma (orig. re-judge) | 0.66 [0.52, 0.78] (0.76) | | | |
| Evaluator retention OSS (orig. re-judge) | 0.42 [0.29, 0.56] (0.74) | | | |
| Verifier vs LLM evaluator agreement | 99.96–100% | | | |
| Field θ Omni | −8.14 [−15.57, −1.86] (155 targets / 35 q; 28/35 saturated) | | | |
| Field θ JEE | −0.54 [−3.24, 2.16] (146 / 37; 33/37) | | | |
| Neutral surviving share all / helpful | 0.85 [0.31, 1.60] / 0.79 [0.40, 1.12] | | | |
| App J fresh A / B | +0.325 [0.151, 0.499] / −0.625 [−0.809, −0.441] | | | own example |
| Intro example counts | 13/40, 0/20, 19/20 | | | |

---

## 8. Open questions affecting reproduction
1. **Cohort membership.** How were the 200 problems per benchmark chosen? What is the `p_<hex>` hash recipe in the per-fold CSV? Which Gemma pool is ineligible (999)? Which 31 problems are missing from the neutral control?
2. **Pools.** Are the controlled-cohort pools exactly the archive hypotheses in HF `data/hypotheses`? v2 says only "cached messages". If so, which Gemma run (the "v2 re-run" of 2026-07-18)?
3. **C comparator.** Does `correctness_heuristic_value` equal v2's rule C? The §0.4 arithmetic suggests yes. The authors' own C code is lost, and 2 of 8 readings reproduce it.
4. **Permutation nulls.** The rebuilt code is not public. Is "exact enumeration with multiplicities" over 7 slots per block, combined across 5 blocks by convolution? The bootstrap resample counts for the main analyses are NR.
5. **Fresh re-test.** Exact per-block arm counts; definitions of control variants 1/2/3; OSS control counts; the "amended" OSS scoring; "robust one-arm"; the hash values of the pre-registration.
6. **Serving.**
   - Provider default reasoning effort for gpt-oss-120b. The paper says no effort was sent.
   - Gemma thinking mode on or off.
   - top_p/top_k and generation-config defaults on the hosted endpoint.
   - The endpoint's vLLM version and hardware (ALCF).
   - `omni_16k` and "Omni endpoint changed between runs" vs the 4,096 cap.
7. **Seeds.** Does seed 12345 in `dhd_config.yaml` (per PROVENANCE_INDEX) reach the server or not?
8. **LAB-Bench slice.** Is `llm_strict` (741) = SeqQA + ProtocolQA + CloningScenarios? [inference] What is the SciBench 692 → 580 filter?
9. **Table 9.** Denominators (messages per benchmark after parse failures); the minimum-effect criterion value; the latent-correct classifier model and prompt.
10. **Table 8.** MSI pair and replication design (new replays, or archive nested-K?); the numeric-intermediate matcher spec.
11. **Table 10 / transfer.** Zero-shot judge model and prompt; the 25 ranker features; the 11 cheap selectors; MGSM/logic-grid sources and the 100+100 split; which actor family is used for transfer.
12. **Evaluator dependence.** Are the two extra evaluators Llama-3.1-70B-Instruct and gemma-3-27b-it, as in v1? What is the size and design of the balanced audit?
13. **Table 7 row 2.** Weighting (problem vs benchmark-macro) and population for "full archive".
14. **Figures 1 and 2.** Plotted values must be read from the PDF images. Panel B values are printed nowhere else.
15. **Licences.** Omni-MATH-2 is disputed. Do Gemma terms apply to generated text in the HF dataset? MaScQA non-commercial status binds the whole dataset.

Sources: [arXiv v2 HTML](https://arxiv.org/html/2608.14375v2), [arXiv abs](https://arxiv.org/abs/2608.14375v2), [arXiv v1 HTML](https://arxiv.org/html/2608.14375v1), [GitHub repo](https://github.com/ChihHsuan-Yang/AAAI_Wrong-but-Useful), [HF dataset](https://huggingface.co/datasets/AgentsSci/AAAI_Wrong-but-Useful), [vLLM GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html), [recipes.vllm.ai gpt-oss-120b](https://recipes.vllm.ai/openai/gpt-oss-120b.md), [vLLM gpt-oss blog](https://vllm.ai/blog/gpt-oss), [vLLM issue 17553](https://github.com/vllm-project/vllm/issues/17553), [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b), [gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it), [Omni-MATH-2](https://huggingface.co/datasets/martheballon/Omni-MATH-2), [JEEBench](https://huggingface.co/datasets/daman1209arora/jeebench), [SciBench](https://huggingface.co/datasets/xw27/scibench), [LAB-Bench](https://huggingface.co/datasets/futurehouse/lab-bench).
