# M. Prior art for DERIVATION_v6 (process layer, propositions 22–29)

Date: 2026-11-27 (all three searches returned). Three parallel searches (A: RL-trained swarms with a write gate; B: selection gain and width; C: the multilinear surrogate) plus my own reading. Verdicts mean "found / not found in these searches".

## How this was checked

- Every arXiv id below was returned by the arXiv API (`export.arxiv.org/api/query?id_list=`) in this session with the title and first author written next to it. I re-ran the id check myself for every id that enters the derivation or the paper (21 ids in `scratchpad/v6_own/ids_v6.xml` and `ids_v6_a.xml`).
- Read by me in full text (arXiv HTML, stripped to text, searched for the passages named below): Tang et al. 2503.19595; Ben-Gal and Tong 2604.22785; Chow et al. 2412.15287; Stronger-MAS / AT-GRPO 2510.11062; V1 2603.04304 (training section); SELFCEST 2602.13262 (method section); s3 2611.08615 (method and related work). TayPO 2003.06259: abstract only.
- Everything else comes from the search agents (their reports say which statements are full text and which are abstract).

## My reading of the closest papers

**Tang et al., "Optimizing Language Models for Inference Time Objectives using Reinforcement Learning", 2503.19595.** Lemma 1: for any k-sample objective `f(y_1..y_k)` with independent samples, `Σ_i (f − f_{¬i}) ∇log π(y_i)` is unbiased. For pass@k "the advantage is non-zero only for the best generation" and equals best minus second best. Proposition 25 of v6 is this lemma with `f = V∘G` (value of the swarm after the write gate). The statements "unwritten posts have exactly zero credit" and "the comparison board is the re-gated board" follow by substitution.

**Ben-Gal and Tong, "Marginal-Contribution Policy Gradients under Filtered Feedback for Multi-Agent LLMs", 2604.22785v3.** Corollary 2 ("Removal is a valid routing signal"): with `G_route^{−i}` a draw from the router after candidate i is removed, `E[ψ_i (G − G_route^{−i})] = ∇_i J_sys`; the identity stays valid when that term is replaced by a predictor that uses only the other candidates. This is the re-gated comparison for a stochastic router that deploys one answer. v6 uses it for a gate that writes several posts to a board over several rounds; corollary 25.3 (a biased predictor plus zeroing of unwritten posts is biased) is the case their statement excludes.

**Chow et al., "Inference-Aware Fine-Tuning for Best-of-N Sampling in Large Language Models", 2412.15287.** Single agent. N samples, a separate pre-trained verifier (fixed during RL) selects one, the base policy is trained with the environment reward through a variational form of the best-of-N policy; closed form for binary reward. Selection is used at inference. No shared context, no set-valued selection, verifier not updated.

**Stronger-MAS / AT-GRPO, 2510.11062.** Algorithm 1: at each turn and for each agent, K candidates from the same prompt; all K receive the group-normalised advantage of an immediate environment reward (a mix of team and local reward); the argmax continues the rollout ("tree-structured sampling"). The selection is a training-time rollout device driven by ground-truth-based rewards. No learned gate, no selection at inference, no counterfactual credit through the selection.

**V1, "Unifying Generation and Self-Verification for Parallel Reasoners", 2603.04304.** V1-PairRL trains one model as generator and pairwise self-verifier. "Both objectives use the same rollouts": G solutions per problem give the generation rewards and the pairs for verification training; the verification objective is the accuracy of pairwise ranking against ground-truth correctness. This is co-training on shared rollouts with two objectives. v6 proposition 27 differs in the target (the outcome difference between the run-time board and its re-gated neighbour) and in the claim that both updates ascend one objective.

**SELFCEST, "General learned delegation by clones", 2602.13262.** Same-weight clones under a root. It writes down the difference reward `R(τ) − R(τ_{−i})`, drops it as too costly, and multiplies the team GRPO advantage by a gate `w_i ∈ [0,1]` (protocol, quality or use based); the paper states that this is biased. Relevant to v5 proposition 4 (`A = ϖ·Δ`): a gate multiplying the advantage exists as a heuristic on the team advantage. The exact form with the contrast Δ and the run-time write rule was not found.

**s3, "Simple Scaling of Swarms via Cooperative Multi-agent RL", 2611.08615 (2026-11-05).** Shared-weight swarm with free messaging, trained with a team-level group-relative advantage: several independent team attempts per problem, every token gets its team's advantage; "the comparison between independent teams on the same problem replaces per-agent credit assignment". Trained with 4 agents, evaluated with up to 16. No gate, no per-agent credit. It is the newest instance of the team-outcome baseline and must be cited next to Avalon-M1.

**TayPO, "Taylor Expansion Policy Optimization", 2003.06259 (Tang, Valko, Munos).** Abstract: a policy-optimisation formalism from Taylor expansions "that generalizes prior work (e.g., TRPO) as a first-order special case" and relates to off-policy evaluation. This is the expansion along time. Proposition 29 is the expansion along exchangeable agents.

## Search A: RL-trained swarms with a write gate (returned)

| Claim | Verdict | Closest |
|---|---|---|
| W1. Sample N, write m by a learned judge that also runs at inference, in an RL-trained multi-agent system | PARTLY | Chow et al. 2412.15287 (single agent, m = 1, fixed verifier). Nothing found on a shared board |
| W2. Credit of a written post = outcome minus outcome of the re-gated board; unwritten posts zero | FOUND at m = 1 | Tang et al. Lemma 1; Ben-Gal and Tong Corollary 2. Not found: m > 1, several rounds, the count of m boards |
| W3. Gate and generator updated from the same counterfactual contrasts | PARTLY; joint part NOT FOUND | MASPRM 2510.24803 (selector trained by pairwise ranking of siblings ordered by downstream outcome, agents frozen); V1 2603.04304 (co-training on shared rollouts, ground-truth labels) |

Other neighbours from this search: "Shared Prefixes, Better Credit" 2608.02291 (sibling operators from one state train a Bradley–Terry router, frozen API agents); STOP 2604.16029 (N prefixes, top-k kept by a learned scorer on the same model, generator frozen); Gated-Memory Routing 2609.00237 (learned memory write gate across agents, LLMs frozen); Bagirov et al. 2510.23393 (max@k leave-one-out family).

Single-model parallel-thread RL, all without a selection step: APR 2504.15466 (correctness reward), Parallel-R1 2509.07980 (parallel-format bonus, one variant alternating), NPR 2512.07461, ThreadWeaver 2512.07843 (acceleration bonus), PaCoRe 2601.05593, AsyncThink 2510.26658 (concurrency term), DPT 2610.29501 (prefix-diversity term), Kimi PARL 2602.02276 (bonuses annealed to zero). Per-thread credit only in "Fishing Out Free Riders" 2607.18979 (Shapley from an external reward model, 4 paths). The additive bonuses in this cluster are the case covered by the bias formula of v5 proposition 4.

Five full texts read by the search agent (selector learned? used at inference? credit? trained from outcome differences?): AT-GRPO (fixed rule reward; no; all K get the normalised reward; no). MASPRM (learned value head; yes; agents not trained; yes, offline). LEAD-RL (fixed LLM judge with reference answer; no; team advantage clipped by label; no). MaxProof (verifier merged into the same model; yes; group reward from a frozen reference verifier; no). Scorpio (not learned; yes; no training).

## Search B: selection gain and width (returned)

All 15 arXiv ids re-checked by me through the arXiv API (`ids_v6_b.xml`), three DOIs through Crossref. Read by me: Wang et al. 2505.19634 (the passages on parallel branches and the roofline), Erdil 2506.04645 (the KV-versus-parameter read passage), Landesberg 2603.12520 (problem set-up and the attenuation section). The other quotes are the search agent's full-text checks.

| Statement | Verdict | Closest |
|---|---|---|
| S1 (prop. 22). Width from the engine | PARTLY | Wang et al. 2505.19634: decoding is memory-bound, "increasing the branches of LLM inference hardly requires extra latency", 1 to 16 branches with a vote, single agent. Athiwaratkun et al. 2403.08845 (parameter load is constant in batch size; KV load is the other part). Erdil 2506.04645 (KV reads exceed parameter reads beyond a batch size, the W/(kappa L) crossover). Sadhukhan et al. 2506.05333 (N chosen on a grid under a hardware-aware cost). Not found: the ratio N(W + kappa L)/(W + N kappa L) with its ceiling, the minimum width for a target speed-up, or their use to set the number of agents |
| S2 (prop. 28). Selection gain | FOUND for m = 1 | Reddy M 2609.09776 Prop. 1: expected gain = rho times the expected maximum, about rho sqrt(2 ln N). Landesberg 2603.12520 (same form with a within-prompt attenuation). Gui et al. 2610.34375 Prop. 3.1 (distribution-free integral form). Classical: Brogden 1949 (doi 10.1111/j.1744-6570.1949.tb01397.x), utility of selection = number selected x validity x spread x mean standard score of the selected. The m-of-N covariance form is classical (Price 1970) |
| S3 (prop. 28). Rubric chosen by selection gain; finer rubric never worse | PARTLY: theorem classical, use not found | Fernando and Gianola 1986 (doi 10.1007/BF00266552): selecting on the conditional mean of merit is optimal for a fixed selected proportion, for any distribution. Blackwell 1953 (doi 10.1214/aoms/1177729032). Zhou et al. 2504.15253 score judges as rerankers empirically. No LLM paper found that picks a rubric by its selection gain or proves the ordering for verifiers |
| S4 (props. 23, 24). First-order conditions for width and written count with a hardware time model | NOT FOUND | Sadhukhan et al. 2506.05333 (grid search); Gui et al. Prop. 3.1(ii) (value of one more sample, no cost side); Kalayci et al. 2510.01394 (optimal stopping at a per-generation cost); Dalal et al. 2603.15377 (useful beam width under verifier noise) |

## Search C: the multilinear surrogate (returned)

**The idea of proposition 29 is published; our form of it was not found.**

Read by me (arXiv HTML): **IAPO, "Learning Multi-Agent Orchestration: Higher-Order Interactions in Policy Improvement", 2611.07495 (Kaixuan Liu and Guojun Xiong, 2026-11-05).** Theorem 3.2 (interaction expansion): `J(pi') - J(pi) = sum_{m<=H} J^(m)` with `J^(m) = E_pi[ sum_{t1<...<tm} (rho_t1 - 1)...(rho_tm - 1) A_tm ]`; the first-order term "recovers the advantage-weighted objective underlying PPO-style optimization". Corollary 3.3: the first-order objective has the correct gradient and misses the curvature that comes from interactions. The method maximises `J^(1) + J^(2)` under a bound on the update and certifies each update. Setting: one orchestrator policy over a trajectory of decisions, workers frozen (a 7B executor); the pair term is estimated from returns along the trajectory. Ablation: removing the interaction term costs 7.2 to 17.3 points on the two code benchmarks. With N independent same-round posts in place of H sequential decisions the expansion coincides with proposition 29 in expectation.

From the search agent (formulas for IAPO, MA-FPPO and Bagirov checked against downloaded HTML; the rest through a page-summarising fetch):

| Claim | Verdict | Closest |
|---|---|---|
| (a) exact identity as a multilinear extension over subsets of posts | NOT FOUND in this form | IAPO Thm 3.2 and TayPO 2003.06259 give the same (rho - 1) expansion along time; "Partition Multilinear Extension" 2605.13269 is multilinear in policy probabilities, on-policy; SNIPE 2208.05553 has a truncated subset expansion of a product propensity weight in causal inference |
| (b) second-order term in the surrogate | PARTLY (the idea is published) | IAPO Cor. 3.3 and its J^(2); TayPO. Not found: the same-round pair of posts with the second-order difference of boards with posts removed |
| (c) "GRPO with leave-one-out is the first-order truncation" | PARTLY | Bagirov et al. 2510.23393 write the product of ratios in max@k and approximate it to first order inside GRPO; MA-FPPO 2609.32594 (App. B.5.4) notes that sums and products of ratios agree in gradient at the old parameters and differ over later epochs; IAPO says the existing objective is the first-order term |

Joint-ratio surrogates checked, no duplicate of the pair term: CoPPO 2111.04051 (clipped product of the other agents' ratios, no expansion).

## Verdicts by proposition (updated as searches return)

| Prop. | Statement | Verdict |
|---|---|---|
| 22 | minimum width for a target speed-up | "width is nearly free" KNOWN for single-agent test-time scaling (Wang et al. 2505.19634); the closed-form ratio, ceiling and minimum width for a swarm not found |
| 23 | width first-order condition (elasticity = share of state traffic) | not found |
| 24 | price of a written post, gate threshold | not found |
| 25 | gradient under a gate | KNOWN (Tang Lemma 1; Ben-Gal and Tong Cor. 2). Ours: use with a set-valued board gate; corollary 25.3 |
| 26 | gate must read the board; rubric as a vector; the M statistic | not found in search A |
| 27 | gate and policy updated from the same boards, one objective | joint form not found; neighbours MASPRM, V1 |
| 28 | selection gain identity; rubric chosen by selection gain | identity KNOWN (Reddy M 2609.09776; Landesberg 2603.12520; Brogden 1949; Fernando and Gianola 1986). Using it to choose the rubric not found |
| 29 | multilinear surrogate; second-order term | IDEA KNOWN (IAPO 2611.07495 for sequential orchestrator decisions; TayPO). Ours: the same-round, shared-weight case and the estimator from boards with one and two posts removed |

Revision to the v5 ledger: item "write rule in the advantage" moves from NOT FOUND to PARTLY (SELFCEST multiplies the team advantage by a gate and calls it biased; LEAD-RL clips the team advantage by a rubric label).
