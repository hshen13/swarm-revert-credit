# L. Prior-art check for DERIVATION_v5 (2026-11-27)

Purpose: for every proposition of `DERIVATION_v5_swarm_grpo_complete.md`, find the papers that already state it. Four parallel searches (game values and attribution estimators; multi-agent credit theory; LLM multi-agent RL and GRPO variants; Monte Carlo and sampling theory), each required to open the source page. Verdicts mean "found / not found in these searches".

## How entries were verified

- Read in full text by me (arXiv HTML downloaded and searched): Tang et al. 2503.19595v2; Ben-Gal and Tong 2604.22785v3; Takashiro et al. 2606.06080v1; C3 (Chen et al.) 2603.06859.
- arXiv API, title and first author returned for each id (one call, 27 of 27 found): 1001.3052, 1705.08926, 1802.10031, 1803.07246, 2008.03703, 2010.12082, 2012.01536, 2102.04402, 2108.08612, 2112.13937, 2202.00622, 2205.15466, 2206.10013, 2207.03470, 2210.03475, 2210.13011, 2409.00729, 2410.23808, 2502.07396, 2503.20783, 2505.15201, 2506.11849, 2604.08438, 2605.02827, 2605.23016, 2606.00151, 2607.21106.
- Crossref, title, authors, journal, volume, pages returned for each DOI (16 of 16): Hoeffding 1948 (10.1214/aoms/1177730196); von Mises 1947 (10.1214/aoms/1177730385); Efron and Stein 1981 (10.1214/aos/1176345462); Wolpert and Tumer 2001 (10.1142/S0219525901000188); Best, Chakravarti, Ubhaya 2000 (10.1137/S1052623497314970); Stuart 1954 (10.1111/j.2517-6161.1954.tb00165.x); Peherstorfer, Willcox, Gunzburger 2016 (10.1137/15M1046472); Howard 1966 (10.1109/TSSC.1966.300074); Blackwell 1953 (10.1214/aoms/1177729032); Hotelling 1944 (10.1214/aoms/1177731236); Dunnett 1955 (10.1080/01621459.1955.10501294); Owen 1972 (10.1287/mnsc.18.5.64); Owen 1975 (10.1002/nav.3800220409); Dubey, Neyman, Weber 1981 (10.1287/moor.6.1.122); Zhou, Mee, Hamers, Zheng, JASA 121:525-535 (10.1080/01621459.2025.2529027); Marichal and Mathonet 2011 (10.1016/j.ejor.2010.11.027).
- Not opened by me, taken from the search reports (book contents): Cochran, Sampling Techniques, 3rd ed., 1977 (Thm 5.6, sections 10.6, 10.8, 12.7, read by the search in the archive.org scan); Raiffa and Schlaifer 1961; Kelley 1927/1947; Bagnell and Ng, NIPS 2005 (Thm 3.1, read by the search in the proceedings PDF).

## What the key papers state (my reading)

**Tang, Zheng, Synnaeve, Munos, "Optimizing Language Models for Inference Time Objectives using Reinforcement Learning", ICML 2025, arXiv 2503.19595.** k i.i.d. samples from one policy, objective f(y_1..y_k) (pass@k, majority voting). Eq. 2: advantage A_i = f(y) - f(y without i), unbiased (Lemma 1). Eq. 3: subtracting the mean advantage; Lemma 2: that estimate "optimizes for an alternative objective", E[(1/k) sum_i f(y without i)]. Appendix B.2: leave-p-out objectives between the k-sample objective and the mean. No Shapley, Banzhaf or semivalue. This is DERIVATION_v5 proposition 8 (i) for one round with a deterministic f.

**Ben-Gal and Tong, "Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs", arXiv 2604.22785v3 (14 Nov 2026).** Layers of conditionally independent agents, a mechanism deploys one output. Lemma 1 (baseline invariance: any baseline whose conditional mean ignores the agent's own output keeps the gradient). Contribution field v(S with i) - v(S); "retention" (omitted agents averaged under their policies) versus "removal" (omitted agents deleted); under removal only the leave-one-out entry is guaranteed gradient-correct (Corollary 2). Proposition 4: best baseline is the squared-score-weighted conditional mean; gradient variance = irreducible + baseline mismatch + noise. Proposition 5: a learned critic that excludes the agent's output keeps the gradient whatever its accuracy. Section 6.1: removal contributions under routing without extra generation (propensity, doubly robust). Appendix B, Theorem 2: which exact counterfactual evaluations to run under a budget, probability proportional to a_i x sqrt((sigma^2 + delta^2)/c). Shapley mentioned as one average of the field, gradient-correct when each entry is. Covers DERIVATION_v5 lemma 0', proposition 6, the three-term noise of section 5, and half of proposition 7.

**Takashiro et al., "On Advantage Estimates for Max@K Policy Gradients", arXiv 2606.06080.** Leave-one-out mean of the other samples' scores is biased for max@K because those scores depend on the sample; the leave-two-out baseline recomputes the others' scores without sample i: unbiased and exactly centred (Proposition 3.1), needs batch B >= K+1. DERIVATION_v5 corollary 7.1 is the same construction in a swarm where B = N; there the coefficient has to be fitted (toy optimum about -0.5).

**C3 (Chen et al.), arXiv 2603.06859.** Proposition 1: agent ablation estimates "the value of the agent's presence"; it "moves every credit at that decision point by one offset" that more rollouts do not shrink. DERIVATION_v5 proposition 7 identifies the offset as J_N - J_{N-1} and notes that a state-only offset leaves the gradient unbiased.

## Verdict per proposition

| v5 item | Verdict | Sources |
|---|---|---|
| Lemma 0', P6 (i)(iii) | KNOWN | Wu et al. 1803.07246 eq. 8; COMA 1705.08926 App. A; Ben-Gal and Tong Lemma 1, Prop. 5 |
| P1 | trivial | |
| P2 | KNOWN in substance | Wolpert and Tumer 2001 (aristocrat utility); Lyu et al. 2102.04402 Lemma 2, Thm 1; no Hoeffding phrasing found |
| P3 (dilution bound) | NOT FOUND in this form | Bagnell and Ng 2005 Thm 3.1; Kuba et al. 2108.08612 Thm 1; corollary of first-order Sobol indices summing to at most 1 |
| P4, cor. 4.2, P6 (iv) | NOT FOUND | nearest: Ben-Gal and Tong (router deploys one output; winner-take-all biased); Message-Dropout (Kim et al. 1902.06527) has no gradient formula |
| P5 formula | KNOWN | Marichal and Mathonet 1001.3052 eqs. 17, 20; Owen 1972, 1975; Dubey, Neyman, Weber 1981; Li and Yu NeurIPS 2023; Han et al. 2112.13937 (semivalue family as MARL credit, called pseudo-advantages) |
| P5 mismatch bias, P5' (each credit is the gradient of a mixture over team sizes; Shapley -> sum_k J_k/k) | NOT FOUND | arXiv API: `abs:Shapley AND abs:"policy gradient" AND abs:"multi-agent"` (2 hits: 2511.07778, 1907.05707), `abs:Shapley AND abs:"shared policy"` (1, unrelated), `abs:semivalue AND abs:reinforcement` (0), `abs:Banzhaf AND abs:"policy gradient"` (0) |
| P7 | PARTLY KNOWN | C3 Prop. 1; Ben-Gal and Tong Cor. 2 |
| Cor. 7.1 | KNOWN construction | Takashiro et al. 2606.06080; Walder and Karkhanis 2505.15201 |
| P8 (i) | KNOWN | Tang et al. 2503.19595 Lemma 2 |
| P8 (ii) | NOT FOUND | |
| P9 | KNOWN | Data Banzhaf 2205.15466 (MSR); weighted Banzhaf; Feldman and Zhang 2008.03703; datamodels 2202.00622; AME 2206.10013; ContextCite 2409.00729 |
| P10 closed form | KNOWN | Li and Yu 2410.23808 eq. 9; Witter et al. 2506.11849; Adalina 2604.08438; Liu et al. 2605.02827 Remark 4; general rule: Llorente and Martino 2502.07396 eq. 37 |
| P10 ends (one-flip design with sqrt(N):1 at a 0/1 rule; ratio (sqrt(N)+1)^2/4 to weighing) | NOT FOUND | Dunnett 1955 for the square-root rule itself; Hotelling 1944 for the weighing bound |
| P11 | elementary | |
| P13 | CLASSICAL | Cochran 1977 section 12.7; Peherstorfer et al. 2016 |
| P15, P16 mathematics | CLASSICAL | Cochran Thm 5.6, 10.6, 10.8; Stuart 1954; Best et al. 2000; Stanley et al. 2605.23016 App. B.1 (pooling for exactly this allocation) |
| P15 with an engine time model, as branching counts in RL | NOT FOUND as a closed form | nearest: Nauman and Cygan 2210.13011; TRPO vine (1502.05477) keeps K as a hyperparameter |
| P17 | CLASSICAL | Kelley; Wiener; James and Stein |
| P18 | CLASSICAL | Hoeffding 1948; von Mises 1947; Efron and Stein 1981 |
| P20 | CLASSICAL decision theory | Raiffa and Schlaifer 1961; Howard 1966; Blackwell 1953 |
| P21 | KNOWN | Emmons et al. 2207.03470; Nishimori et al. 2606.00151 |
| leave-one-out or Shapley credit as RL reward for LLM agents | KNOWN | SHARP 2602.08335; CCPO 2603.21563; C3; COSAC 2604.17693; AttriMem 2607.21106 (random-ablation attribution as GRPO process reward, single policy) |

The fourth search (LLM multi-agent RL and GRPO variants: tree-structured GRPO and branching counts, noise-aware advantage scaling, gates on shared context, shared seeds) is appended below when it returns.

## Fourth search: LLM multi-agent RL and GRPO variants (returned 2026-11-27)

All 27 ids below were returned by the arXiv API with matching title and first author. Statements marked "read" I checked in the saved page text; the rest are from the search report (which marks each as full text or abstract only).

**Branching counts derived from variance and cost (single-agent trees).**
- EPIG-Tree, Khomich et al., arXiv 2609.20004 (read, Theorem 1): minimise sum_e A_e/n_e subject to sum_e c_e n_e <= B gives n_e proportional to sqrt(A_e/c_e), A_e = w_e^2 ||psi_e||^2 sigma_e^2; "a Neyman-allocation analogue for policy gradients". Branch allocation by greedy gain B_h/(m(m+1)) - lambda c_h.
- TWICE, Surio et al., arXiv 2610.31544v1 (read: abstract, credit estimate, allocation; v2 withdrawn by arXiv admins over affiliation listing): Gumbel noise keyed by turn and line, counterfactual twins inherit downstream noise; twin credit unbiased for any coupling, variance scaled by 1 - rho; a square-root rule decides where to fork ("cheap late decisions and prompts with mixed outcomes get twins"); Horvitz-Thompson weights for the fork probability.
- Wang et al. 2610.15888 (restart distribution proportional to d(s) sigma(s)); BPO, He et al. 2607.14171 (leave-one-out among K siblings); Tree-GRPO 2509.21240, TreeRL 2506.11902, TreePO 2508.17445, VinePPO 2410.01679, TRACE 2606.11119 (hand-set or heuristic branching).
- Not found: a joint multi-level formula for forks per level; forks restricted to the last step as a design rule.

**Noise-aware advantage scaling.**
- S-GRPO, Shen et al. 2508.05928: closed-form group weight equal to the correlation between observed and true reward under label flips, minimising squared error to the true advantage; weight zero when the observed success rate is below the flip rate.
- El Mansouri et al. 2510.18924 (debias the reward from estimated flip rates); EBPO 2602.05165 and Zeng et al. 2511.03710 (shrink the baseline); Dr. GRPO 2503.20783 (drops length and standard-deviation normalisation); AWPO 2512.19126 (gates a judge reward by a dispersion ratio).
- Not found: multiplier = estimated signal variance / (signal + known sampling-noise variance) for the scores of a designed estimator.

**Counterfactual credit in multi-agent LLM RL.** C3 2603.06859: substitution, n alternatives times c continuations at every decision point, budget split evenly. CCPO 2603.21563: removal, two agents, one solver-only run. SHARP 2602.08335: removal by masking, one re-run per sub-agent call on a hand-set fraction of calls. COSAC 2604.17693: substitution scored by a fitted reward model. Octopus 2611.06956: one leave-one-out group advantage broadcast to all threads. Ben-Gal and Tong 2604.22785: see above. Not found: a closed-form split of readouts between the factual and counterfactual boards; an explicit requirement that the counterfactual follow the run-time write rule.

**Gates on a shared context.** Mao et al. 1912.05304 (gate label 1[Delta Q > T], non-LLM); BANDMAS 2608.00458 (send only if predicted replay-derived contribution exceeds resource cost); SafeRoute-MAS 2611.13454 (classifier on leave-one-out effect labels, threshold frozen on validation); UpliftMem 2609.36805 (expected value of sample information to choose probes, contrasted with mutual information; single-agent memory); COEVOLVE 2609.35315; AgentPrune 2410.02506, AgentDropout 2503.18891 (edge or agent masks trained on task utility); LEAD-RL 2611.17041 (rubric label gates the sign of the inherited team advantage); Safe to Omit 2611.23570. Not found: a proof that adding the rubric score to the reward biases the gradient while a write-probability multiplier does not; a rubric valued by the expected gain of the keep/drop decision.

**Shared seeds.** TWICE (above); TRPO vine; Chatzi et al. 2409.17027; Ravfogel et al. 2411.07180. Not found for multi-agent message credit.

## Revised verdicts after the fourth search

| v5 item | Verdict |
|---|---|
| P12 (shared seeds) | KNOWN in single-agent agentic RL (TWICE) |
| P15, P16 as branching counts in LLM RL | square-root allocation KNOWN for single-agent trees (EPIG-Tree, TWICE); the swarm levels with a single-GPU engine time model NOT FOUND |
| P17 | same principle KNOWN for label noise (S-GRPO); with design-given noise variance NOT FOUND |
| P20 (i) threshold gate | KNOWN as a mechanism (Mao et al., BANDMAS, SafeRoute-MAS); on a rubric score and tied to the training contrast NOT FOUND |
| P20 (ii) value of a rubric | value of information used for memory probes (UpliftMem); for rubric choice NOT FOUND |
