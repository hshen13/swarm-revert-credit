# N. Theory dig for the division-of-labour swarm (probability, statistics, RL)

Date: 2026-11-27/28 (all five digs returned). Object: a task is split into K parts, sub-agents with shared weights do the parts in parallel, a per-part rubric accepts or sends back, the results are merged, training is by RL. Five parallel digs (reliability theory; testing theory; latent credit; hierarchical RL and proxy optimisation; parallel speed) plus my own reading. Verdicts mean "found / not found in these searches".

## How this was checked

- arXiv ids: returned by the arXiv API in the search agents' sessions; ids that enter the derivation are re-checked by me (status noted per section).
- Read by me (arXiv HTML stripped to text): Odds Law 2606.15712 (abstract, notation, sections on allocation and limits); Han 2607.13918 (introduction and set-up).
- Classical statements: the agents' reports say for each whether the source, a secondary source, or memory was used.

## 1. Reliability theory (returned)

### Classical results

1. Coherent structures (Barlow and Proschan 1975; Birnbaum, Esary, Saunders 1961, doi 10.1080/00401706.1961.10489927). For a coherent structure function phi: redundancy at the component level is at least as good as at the system level, `phi(x OR y) >= phi(x) OR phi(y)`, with equality for all x, y only for a parallel structure; with independent components `h(p OR p') >= h(p) OR h(p')`. Verified by the agent in a secondary source (Huseby and Dahl compendium, Thms 2.2.4, 2.2.5, 2.4.4).
2. Birnbaum importance (Birnbaum 1969): `I_B(i) = dh/dp_i = h(1_i, p) - h(0_i, p) = P(component i is critical)`. Series system: `I_B(i) = prod_{j != i} p_j`, largest for the weakest part. Criticality importance `I_B(i)(1 - p_i)/(1 - h(p))`.
3. Barlow-Proschan importance (doi 10.1016/0304-4149(75)90013-7): for i.i.d. lifetimes it is the Shapley value of the structure function (identity read in Marichal and Mathonet 2013, doi 10.1016/j.jmva.2012.09.002).
4. Redundancy allocation in a series system: one spare helps most on the weakest part; with k i.i.d. spares on n i.i.d. parts survival is Schur-concave in the allocation (Boland, El-Neweihi, Proschan 1988, doi 10.1017/S0269964800000899); under a budget, greedy steps on the gain in log reliability per cost are undominated (Fox 1966, doi 10.1287/mnsc.13.3.210; from the agent's memory).
5. Reliable computation from unreliable components: von Neumann 1956 (doi 10.1515/9781400882618-003): majority organs work below a gate-error threshold; a size-N circuit needs O(N log(N/delta)) gates (rigorous in Dobrushin and Ortyukov 1977); the log factor is necessary for some functions (Pippenger, Stamoulis, Tsitsiklis 1991, doi 10.1109/18.79921). Thresholds: Hajek and Weller 1991 (doi 10.1109/18.75261); Evans and Schulman 2003 (doi 10.1109/TIT.2003.818405). Moore and Shannon 1956 (doi 10.1016/0016-0032(56)90559-2).

### LLM work that already uses this (no training in any of them)

| arXiv id | Paper | What it has |
|---|---|---|
| 2511.09030 | Meyerson et al., "Solving a Million-Step LLM Task with Zero Errors" (MAKER) | maximal decomposition; per step, sample until one answer leads by k; `p_sub = 1/(1 + ((1-p)/p)^k)`, k grows as ln s, cost Theta(s ln s) |
| 2606.15712 | Aksu, "Odds Law" | read by me: a verification gate multiplies the odds of correctness by the verifier's likelihood ratio; target 1 - delta at O(log 1/delta) depth when the ratio exceeds 1; thresholds; allocation that equalises marginal log-odds gain per cost; information ceiling; correlation floor. Theory only |
| 2607.13918 | Han, "Partially Correlated Verifier Cascades in LLM Harnesses" | read by me: independence of checks fails when verifier and generator share blind spots; log-odds concave in the number of gates; a ceiling set by the blind spots |
| 2606.18121 | Aghazadeh et al. | sub-claims and noisy verifiers as a sparse factor graph, density evolution |
| 2601.22290 | Patel et al., "The Six Sigma Agent" | atomic actions, n parallel samples, majority; series product |
| 2611.07140 | Tuncturk et al. | structure function as a Bayesian network, common-cause failure |
| 2609.26419 | Molnar, "Reliability Theory for AI Control" | coherent structure, minimal cuts, Birnbaum importance for a safety stack |
| 2512.02080 | Dantas, "The 4/delta Bound" | four verified stages with retry |
| 2505.05115; 2509.09677 | Ord; Sinha et al. | success decays as a product over steps |

What the agent did not find: per-sub-agent credit or reward derived from component importance; redundancy-allocation theory used to decide how many attempts each part gets; the component-versus-system theorem stated for swarms; any training method built on a reliability model.

Id check by me: done for all ten ids of the table (arXiv API, `scratchpad/v7_own/ids_all.xml`).

## 2. Testing theory (returned)

Ids re-checked by me: 2610.02488, 2510.00915, 2602.09598, 2610.06829, 2610.21214, 2506.18203. Read by me: Cai et al. 2510.00915 (abstract, section list, the correction statements). Zhao et al. 2610.02488 has no arXiv HTML; its formulas are the search agent's reading.

### Classical results

1. Weight of evidence (Turing; Good 1979, doi 10.1093/biomet/66.2.393): posterior odds = prior odds x likelihood ratio; log-odds add over items that are independent given the hypothesis; the expected weight of evidence under the hypothesis is the KL divergence.
2. Neyman-Pearson 1933 (doi 10.1098/rsta.1933.0009); Stein's lemma (Chernoff 1956, doi 10.1214/aoms/1177728347): with one error held fixed the other decays as exp(-m D(P||Q)); Chernoff 1952 (doi 10.1214/aoms/1177729330): best symmetric exponent, the Chernoff information.
3. Wald 1945 (doi 10.1214/aoms/1177731118) and Wald-Wolfowitz 1948 (doi 10.1214/aoms/1177730197): the sequential probability ratio test needs about log(1/alpha)/KL observations and no test with the same errors needs fewer on average. "First to lead by k" voting is this test.
4. ARQ with imperfect detection (Lin and Costello, Error Control Coding, ch. 22; secondary source): accepted-error probability P_e/(P_c + P_e); mean transmissions 1/(1 - P_d).
5. Group testing (Dorfman 1943, doi 10.1214/aoms/1177731363; Hwang 1972; survey Aldridge, Johnson, Scarlett 2019, doi 10.1561/0100000099): k defectives among n found with about k log2(n/k) adaptive tests; with test noise rho the count divides by 1 - h(rho).
6. Multiplicity and conformal guarantees: Holm 1979; Benjamini-Hochberg 1995 (doi 10.1111/j.2517-6161.1995.tb02031.x); conformal risk control 2208.02814; Learn-then-Test 2110.01052; Mohri and Hashimoto 2402.10978; adaptive conformal inference under shift, Gibbs and Candes 2106.00170.
7. Latent class models without ground truth: Dawid and Skene 1979 (doi 10.2307/2346806); identifiability from three conditionally independent views (Kruskal 1977; Allman, Matias, Rhodes 2009, doi 10.1214/09-AOS689).

### LLM work

| arXiv id | Paper | What it has | Reward in RL? |
|---|---|---|---|
| 2610.02488 | Zhao et al., "Harnessing LLMs as Agents: What Does It Cost?" | retry until accepted with t unanimous checks: accepted-wrong probability in the ARQ form; t = Theta(log(n/delta)) | inference |
| 2510.00915 | Cai et al., "RL with Verifiable yet Noisy Rewards under Imperfect Verifiers" | read by me: verifier as a channel with constant false-positive and false-negative rates; backward correction gives an unbiased surrogate reward; single agent | yes |
| 2602.09598 | Liang et al., "Learning from the Irrecoverable" | bisection with re-execution to localise the error, single agent | credit |
| 2610.06829 | CLIFT | conformally certified self-check questions blended into step rewards | yes |
| 2610.21214 | Pan et al., "Rubric Judgments Lack Uncertainty" | per-criterion rubric weights from conformal p-values | yes |
| 2506.18203 | Saad-Falcon et al. | label-free estimate of weak verifiers' accuracies, naive-Bayes posterior | inference |

Not found by the agent: group testing over sub-results; Stein or Chernoff exponents as the worth of one rubric item; a sequential test over rubric items; a latent-class model over rubric items with an identifiability statement; the accept-error formula for parallel parts used as an RL reward.

## 3. Latent credit (multiple-instance learning, EM, hindsight credit) (returned)

Ids re-checked by me (16, `ids_l.xml`): 2606.27739, 2605.10158, 2510.00492, 2412.01981, 2506.03570, 1711.03174, 1107.2021, 2008.06036, 2105.14363, 2111.13485, 1806.07857, 1912.02503, 2011.09464, 2109.06093, 1803.07246, 1511.05286. Read by me: Jia et al. 2606.27739 (abstract, introduction, Theorem 3.1).

### Classical results

1. Multiple-instance learning (Dietterich, Lathrop, Lozano-Perez 1997, doi 10.1016/S0004-3702(96)00034-3): a bag is positive iff at least one instance is. With "team failed" as the positive label and "part wrong" as the positive instance, a conjunctive team is this model.
2. Noisy-or bag likelihood (Maron and Lozano-Perez, NIPS 1997): `P(bag negative) = prod_j (1 - P(instance j positive))`. With `1 - s_k` as the instance probability this is the v7 likelihood `P(Y = 1 | parts) = prod_k s_k`.
3. Learnability: Blum and Kalai 1998 (doi 10.1023/A:1007402410823), reduction to one-sided classification noise for independent instances; Sabato and Tishby 2012 (1107.2021), sample complexity poly-logarithmic in the bag size.
4. The same structure in psychometrics: the DINA model (Junker and Sijtsma 2001, doi 10.1177/01466210122032064), a noisy AND over latent binary skills, with necessary and sufficient identifiability conditions (Gu and Xu, 1711.03174).
5. Noisy-OR networks and explaining away (Pearl 1988; QMR-DT, Jaakkola and Jordan 1999, doi 10.1613/jair.583): `P(t_k = 0 | Y = 0) = (1 - s_k)/(1 - prod_j s_j)`.
6. Learning rewards from one outcome per episode: Efroni, Merlis, Mannor 2021 (2008.06036, additive, least squares); Chatterji et al. 2021 (2105.14363, logistic link); RUDDER 1806.07857; randomized return decomposition 2111.13485. All additive.
7. Credit from hindsight or with outcome-conditioned baselines: Hindsight Credit Assignment 1912.02503; Counterfactual Credit Assignment 2011.09464 (a baseline is unbiased when its extra inputs are independent of the action given the state); Direct Advantage Estimation 2109.06093.
8. When a critic may replace the return: Sutton et al. 1999, Thm 2 (compatible function approximation); Konda and Tsitsiklis 2003 (doi 10.1137/S0363012901385691); factorised action-dependent baselines, Wu et al. 1803.07246.

The agent also checked numerically that the posterior `P(t_k = 1 | parts, Y) - s_k` equals the derivative of the bag log-likelihood with respect to the logit of `s_k`, and that calibration alone does not make a rubric reward unbiased (a constant score equal to the success rate is calibrated and gives zero gradient). Both agree with `check_v7.py`.

### LLM work

| arXiv id | Paper | What it has | Difference from v7 |
|---|---|---|---|
| 2606.27739 | Jia et al., "The Weakest Link Tells It All" (LCA) | read by me: a process reward model trained from final correctness alone, posed as multiple-instance learning with a softmax-weighted-sum pooling; instance-level consistency (Thm 3.1) | steps of one agent's reasoning chain; pooling is a soft minimum, not the product; not used as credit in training a swarm |
| no arXiv record (ICLR 2026 workshop) | Kim et al., "Learning Discriminative PRMs without Step Labels" | outcome loss through an aggregator such as the geometric mean of step scores (abstract only) | single agent |
| 2605.10158 | Gadetsky et al., "Unsupervised Process Reward Models" | product over steps up to the first error | never fitted to outcomes |
| 2510.00492 | Lee et al. | writes `p(y = 1 | x) = prod_t u_t(x)` in an appendix | trained with step labels |
| 2412.01981; 2506.03570 | Yuan et al.; FreePRM | outcome label copied to every step | uniform credit |

Verdicts for the multi-agent setting (agent's searches): the product likelihood fitted from team outcomes, NOT FOUND (partly for single-agent process reward models); posterior blame as credit, NOT FOUND; the loop of fitting, crediting and updating, NOT FOUND; the statement of when a judge reward gives an unbiased gradient, NOT FOUND (nearest Cai et al. 2510.00915).

## 4. Hierarchical RL, shaping, proxy optimisation (returned)

Ids re-checked by me: 2610.11281, 2604.17693, 2607.20083, 2603.19685, 2607.05458, 2007.01962, 2209.13085, 2310.09144, 2002.06673, 2108.12099, 2407.13692, 2505.15034. Read by me: Dandapanthula et al. 2610.11281 (abstract and introduction).

### Classical results

1. MAXQ (Dietterich 2000, doi 10.1613/jair.639): `Q(i,s,a) = V(a,s) + C(i,s,a)`. A hierarchically optimal policy is the best one consistent with the hierarchy; a recursively optimal policy makes each sub-task optimal for its own reward given its children. The recursive optimum equals the hierarchical one when the sub-task's terminal values are right. Options with subgoal values (Sutton, Precup, Singh 1999, doi 10.1016/S0004-3702(99)00052-1).
2. Potential-based shaping (Ng, Harada, Russell 1999, Thm 1): `F = gamma Phi(s') - Phi(s)` is necessary and sufficient for the optimal policies to be unchanged. Multi-agent versions: Devlin and Kudenko 2011, 2012; difference rewards with potentials, Devlin et al. 2014.
3. Reward machines (Toro Icarte et al. 2022, doi 10.1613/jair.1.12440). For teams, Neary et al. 2021 (2007.01962), Thm 3: when the team machine decomposes, the team succeeds iff every sub-task does and `max{0, sum V_i - (N-1)} <= V <= min_i V_i`.
4. Value decomposition: VDN (sum), QMIX (monotone mixing), QTRAN and QPLEX (the IGM condition). The agent found no multiplicative or AND-structured mixing.
5. Local against global reward: Bagnell and Ng 2005 (NIPS), Thm 3.1: learning from the global reward alone needs on the order of n / log n trials for n agents, local rewards need O(log n).
6. Proxy optimisation: Skalse et al. 2022 (2209.13085, hackable reward pairs); Karwowski et al. 2023 (2310.09144, a stopping rule from the angle between proxy and true reward); Perdomo et al. 2020 (2002.06673): repeated retraining converges when the sensitivity of the data distribution to the model is below a ratio of the loss's strong convexity to its smoothness, and can fail above it.
7. Verifier games and time scales: Anil et al. 2021 (2108.12099), Thm 2: an equilibrium in which the verifier leads is necessary and sufficient for a complete and sound protocol, one in which the prover leads is neither; Kirchner et al. 2024 (2407.13692); critic faster than actor (Konda and Tsitsiklis 2000; Borkar 1997, doi 10.1016/S0167-6911(97)90015-3).
8. Policy gradient as selection: softmax policy gradient discretises replicator dynamics (Hennes et al. 2020, 1906.00190); the Price equation (Price 1970, doi 10.1038/227520a0).

### LLM work

| arXiv id | Paper | What it has |
|---|---|---|
| 2610.11281 | Dandapanthula et al., "How to post-train on a surrogate" | read by me: single agent; a judge is recalibrated on a few outputs with true labels; a regret bound in the variance of the gap between judge and true reward; states that on-policy sampling fails when the judge is miscalibrated on rare outputs |
| 2604.17693 | COSAC | an additive per-agent reward fitted to the team reward |
| 2607.20083; 2606.21262; 2505.15034 and others | DynamicRubric; ARCO; RL Tango | rubric, judge or verifier co-trained with the policy, no stability condition stated |
| 2603.19685; 2607.05458 | MiRA; HarnessMDP | a subgoal or rubric term written as a potential difference |
| 2611.17041; 2602.02276; 2602.13262 | LEAD-RL; Kimi PARL; SELFCEST | rubric-gated or bonus-based sub-agent rewards, no invariance statement |

Not found by the agent in any LLM-swarm paper: the gap between recursive and hierarchical optimality; policy invariance of a sub-agent rubric reward; the conjunction bound; a condition under which a co-trained checker is stable.

### What this says about v7

- A sub-agent rewarded with its own rubric item alone is recursively optimal at best. The residual term `Y - h(s)` in the advantage is what ties it back to the team objective.
- The classical theorem for why the team reward alone is slow is Bagnell and Ng 2005.
- A product critic for conjunctive tasks has no counterpart in the value-decomposition line as far as this search goes.
- Refitting the rubric on the policy's own outputs is known to fail for rare miscalibrated outputs (Dandapanthula et al.). In v7 the protection is proposition A (the gradient stays unbiased whatever the rubric says), with the refit lowering the noise.

## 5. Parallel speed (returned)

Ids re-checked by me: 2603.12229, 2605.06914, 2312.04511, 2307.15337.

### Classical results

1. Amdahl 1967 (doi 10.1145/1465482.1465560); Gustafson 1988 (doi 10.1145/42411.42415): speed-up 1/(s + p/N); scaled speed-up N + (1 - N)s'.
2. Brent 1974, Lemma 2 (doi 10.1145/321812.321815): q operations doable in time t with unlimited processors take at most t + (q - t)/p on p. Graham 1969 (doi 10.1137/0117039). Blumofe and Leiserson 1999, Thm 1 (doi 10.1145/324133.324234): any greedy schedule has T <= T_1/P + T_inf; parallelism = T_1/T_inf.
3. Expected maximum: K i.i.d. exponentials H_K/mu; K i.i.d. geometrics between H_K/lambda and 1 + H_K/lambda with q = exp(-lambda) (Eisenberg 2008, doi 10.1016/j.spl.2007.05.011, secondary); distribution-free bound mean + sd (K-1)/sqrt(2K-1) (Hartley and David 1954; Gumbel 1954). Fulkerson 1962 (doi 10.1287/opre.10.6.808): the critical path of mean durations underestimates the expected makespan.
4. Redundancy against stragglers: Dean and Barroso 2013 (doi 10.1145/2408776.2408794); Joshi, Liu, Soljanin 2014 (doi 10.1109/JSAC.2014.140518); Lee et al. 2018 (doi 10.1109/TIT.2017.2736066); Joshi, Soljanin, Wornell 2017 (doi 10.1145/3055281).

### LLM work

Speed metrics in use: latency against a sequential agent (LLMCompiler 2312.04511, Skeleton-of-Thought 2307.15337); critical steps (Kimi 2602.02276); longest thread (ThreadWeaver 2512.07843); makespan from work and span in a simulator (OrchBench 2607.25656); Amdahl's law tested on LLM teams (Mieczkowski et al. 2603.12229); a fitted step time theta0 + theta1 n_seq + theta2 L_total for branch parallelism in serving (Gandhi et al. 2605.06914).

Not found by the agent: the greedy bound combined with a batch-dependent step time, so that useful width and the Amdahl speed-up are expressed in W, kappa and L; a speed model in which the redo count per part is random (expected maximum over K parts); hedging or replication analysed for batched decoding.

### Measured on our server (not literature)

`/workspace/arr_swarm/WIDTH_REPORT.md`, qwen35_9b, vLLM plain batching, 256 generated tokens, three repeats: seconds per step = 0.01048 + 3.323e-7 x width x context tokens (12 cells). Measured speed-up at 2,000 context tokens: 3.48, 5.61, 8.6, 10.7 at widths 4, 8, 16, 32; at 8,000: 2.41, 3.11, 3.64, 3.92. Fitted W/(kappa L): 15.8 at 2,000 and 3.94 at 8,000.
