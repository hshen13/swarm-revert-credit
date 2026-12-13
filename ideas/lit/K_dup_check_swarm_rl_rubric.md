# K. Duplication check: fast agent-swarm RL with rubric credit

Date: 2026-11-26. Method checked: `SWARM_RL_RUBRIC_DESIGN_v0.md`. Prior screens G, H, I, J were read first and their settled searches were not repeated.

**How this was done.** Two search rounds per item on the arXiv API (`export.arxiv.org/api/query`, abstract-field queries, submitted 2024-01-01 to 2026-11-27, newest first), plus five web searches and the reference list of C3 (2603.06859). Every arXiv id below was returned by the arXiv API in this session with the title and first author written next to it. Statements marked "full text" come from the arXiv HTML page of that paper, which I downloaded and searched myself (AT-GRPO, C3, Octopus, TokenDance, LEAD-RL, PCCC-RL, Ben-Gal and Tong, SHARP, MAPoRL, MAPPA, Hydragen). Everything else is from abstracts. Verdicts mean "found / not found in these searches".

Verdict scale: DONE = the piece exists in a published paper in substantially the same form. PARTLY = the idea or each component exists, our exact form was not found. NOT FOUND = no paper found in these searches.

---

## Item 1. Round-synchronous blackboard swarm, shared board first, one cached prefix per round

**Verdict: PARTLY.** Round-level KV sharing for synchronized agents and prompt reordering for prefix reuse both exist as systems papers. A swarm protocol designed so that the shared part is an exact prefix, and evaluated on task quality, was not found. The identical-prefix case is the easy case that the cache-sharing literature starts from, so the layout by itself is a design choice and reads as engineering.

| Paper | What it does | Difference from ours |
|---|---|---|
| TokenDance, 2604.03143 (Bian et al., 2026-04) | Agents run in synchronized rounds and all read the same output blocks ("All-Gather"). One collective KV-reuse pass per round, sibling caches stored as diffs against a master. One A100-80GB, up to 2.7x more concurrent agents than vLLM with prefix caching. | Full text: each prompt is `[private history H][shared blocks O]`, so the shared blocks sit at different offsets and need position-independent reuse plus recomputation. We put the shared part first, so stock prefix caching is exact. No task score, no training. |
| MORTIS, 2611.08638 (Ma et al., 2026-11-05) | Compiler analysis of agent programs; reorders prompt components to expose more prefix reuse; up to 1.99x job completion time and 1.97x throughput over SGLang. | General agent programs, automatic reordering. Not a swarm protocol, no rounds, no RL. This is the closest statement of "reorder the prompt so the shared part is a prefix". |
| KVCOMM, 2510.12872 (Ye et al., NeurIPS 2025); KVCMAS, 2609.34060; RelayCaching, 2603.13289; LatentRemedy, 2610.18014 | Reuse the KV of shared context that sits behind different agent prefixes, with offsets or low-rank corrections. | They repair the layout we avoid. Reuse is approximate; ours is exact. |
| Blackboard-style LLM systems: 2507.01701 (Han and Zhang), 2510.01285 (Salemi et al.), ScaleMAS 2610.16120 (Qi et al.) | Agents coordinate through a shared board or datastore. ScaleMAS scales to 128 agents and beats blackboard baselines at lower inference compute. | Abstracts say nothing about cache layout, rounds sharing a prefix, or tokens per second. ScaleMAS is asynchronous with bounded reads, a different answer to the same reading-cost problem. |

Also relevant: Hydragen 2402.05099 (batched attention over a shared prefix, our E5), Prompt Choreography 2512.23049 (global KV cache, calls attend to reordered cached messages, parallel calls; TACL 2026), Octopus 2611.06956 (`fork` shares the parent KV prefix in O(1)), KVFlow 2507.07400, Parrot 2405.19888 (OSDI 2024), Autellix 2502.13965, DroidSpeak 2411.02820 (see G). Two of these changed title on publication: Autellix appeared at NSDI 2026 as "Agentix: An Efficient Serving Engine for LLM Agents as General Programs", and DroidSpeak at NSDI 2026 as "DroidSpeak: KV Cache Sharing Across Fine-tuned Model Variants" (USENIX pages checked).

Queries, round 1: `abs:blackboard AND (LLM | "language model") AND ("multi-agent" | agents)` (14 hits); `("KV cache" | "prefix cache" | "prefix caching" | "prompt caching") AND ("multi-agent" | "agent swarm")` (74 hits, all read by title); `"shared prefix" AND agents AND LLM` (17); `("cache-friendly" | "cache-aware" | "cache hit") AND prompt AND agents` (15). Round 2: `("prompt structure" | "prompt layout" | "prompt ordering" | reorder | reordering) AND (prefix cache terms) AND agents` (6); `("shared memory" | "shared workspace" | "message board" | "shared context") AND "multi-agent" AND (KV cache | throughput | latency) AND (parallel | synchronous | rounds)` (2); `(debate | discussion) AND (KV cache | prefix caching | cache reuse)` (10); web: "multi-agent LLM blackboard shared context first prompt layout prefix cache".

---

## Item 2. The N same-round posts as the comparison group for a GRPO-style gradient

**Verdict: PARTLY, close.** Grouping same-context samples per agent and turn in multi-agent LLM RL is published (AT-GRPO, C3). What was not found is using the posts that the N agents write anyway in one round as that group, with no extra sampling.

| Paper | What it does | Difference from ours |
|---|---|---|
| Stronger-MAS / AT-GRPO, 2510.11062 (Zhao et al., ICLR 2026) | States that "standard GRPO grouping assumptions break down because prompts vary by role and by turn". Full text: at each turn, for each agent, sample K candidates from the identical prompt; group key = (environment, agent, turn); advantages inside the group; only the best candidate continues. | The group is K resamples of one agent. Ours is the N agents' own posts, all of which stay on the board. Their reward per candidate is an immediate verifier score. |
| C3, 2603.06859 (Chen et al., 2026-03) | Full text: n alternatives drawn from the same context at a decision point, leave-one-out baseline among the peers, used as the PPO advantage. | Same-context group again by resampling one role; each alternative is continued to the terminal reward. |
| Branching Policy Optimization, 2607.14171 (He et al.); Tree-GRPO, 2509.21240 (Ji et al., ICLR 2026) | Single-agent: siblings that share a prefix form the comparison group; BPO proves lower variance than the trajectory-level baseline. | Single agent. The variance argument carries over and should be cited. |
| Dr. MAS, 2602.08847 (Feng et al., NeurIPS 2026) | Shows that a GRPO baseline shared across agents with different reward distributions destabilizes training; normalizes per agent. | A warning for our group: N agents with different role suffixes do not have identical contexts. See "Contradictions" at the end. |

Also: M-GRPO 2511.13288 (group-relative advantages for planner and sub-agents separately), MHGPO 2506.02718 (heterogeneous groups, ACL 2026), MAGRPO 2508.04652 (trajectory-level groups), Octopus 2611.06956 (one leave-one-out group advantage per episode tree, broadcast to all threads).

Queries, round 1: `(GRPO | "group relative") AND "multi-agent" AND ("same context" | "shared context" | "same state" | "same prefix" | "same round" | "same prompt")` (1); `(GRPO | "policy gradient") AND "multi-agent" AND LLM AND (baseline | advantage) AND (grouping | "agent-wise" | "per-agent" | "turn-wise" | "round-level")` (19); `GRPO AND (tree | branching | fork) AND (sibling | "shared prefix" | "intra-tree")` (14); `MAGRPO | "MA-GRPO" | "multi-agent GRPO"` (8). Round 2: `"multi-agent" AND LLM AND RL AND (parallel | simultaneous | concurrent) AND ("shared policy" | "single policy") AND (advantage | baseline | variance)` (1); web: "multi-agent LLM reinforcement learning same round agents outputs comparison group advantage".

---

## Item 3. Counterfactual credit for one message by forking at the message and continuing, cheap through the shared prefix

**Verdict: DONE in substance.** Executed counterfactuals from a recorded shared prefix, per message, used as the RL advantage, exist (C3). Removal of one agent's message with a re-run exists for training (CCPO, SHARP) and for measurement (Wrong but Useful). What remains ours is scale and plumbing: every post of an N-agent, R-round board, with the fork served from the engine's KV cache.

| Paper | What it does | Difference from ours |
|---|---|---|
| C3, 2603.06859 | "Reset the system to any point in the trace, replace one message, re-run everything downstream." Full text: "Because the prefix is reused rather than regenerated, an evaluation costs only the workflow downstream of u"; 37% fewer training tokens than MAPPO; 6 workflows of 2 to 10 decision points for the variance law; training results on a 2-agent chain with Qwen3-4B. | Substitution, where we remove. Saving is counted in regenerated tokens, with no serving-engine measurement. Training only on 2 agents. |
| CCPO, 2603.21563 (Li et al., 2026-03) | Agent's marginal contribution = realized outcome minus the outcome with that agent removed; feeds GRPO or REINFORCE++; 2-agent Think–Solve on math. | Removal, as in our design. Two agents, a single downstream agent re-prompted. |
| Wrong but Useful, 2608.14375 (Yang et al., 2026-08) | "Trajectory value" of a message = change in a fixed integrator's probability of a correct answer with the cached message present versus removed; controlled replay on five benchmarks. | Measurement only, one integrator step, no training. This is our definition of true credit c. |
| SHARP, 2602.08335 (Li et al., 2026-02) | Leave-one-out: mask agent m, re-run, credit = accuracy difference; planner plus workers, shared policy. | Per agent in a fixed hierarchy, full re-run. |

Also: COSAC 2604.17693 (counterfactual advantage from fictitious continuations, no extra environment calls, NeurIPS 2026), Ben-Gal and Tong 2604.22785 (contribution signals, optimal allocation of counterfactual evaluations, nine agents), PCCC-RL 2606.05263 (single agent, restore tool state and replay), "Safe to Omit" 2611.23570 (when a receiver can skip a helper's message), LW2S 2609.30734 (skip interventions on workflow components), the survey 2605.02801 ("explicit counterfactual message-level credit remains especially sparse", May 2026), Matteson 2606.15621 (re-feeding a prefix is not the same as resuming the live KV state unless kernels are batch-invariant; relevant to our forks).

Queries, round 1: `counterfactual AND ("credit assignment" | credit | attribution) AND LLM AND "multi-agent" AND (message | communication)` (3); `("leave-one-out" | Shapley | "marginal contribution") AND "multi-agent" AND LLM AND (RL | fine-tuning | GRPO)` (10); `(replay | fork | "re-run" | continuation) AND counterfactual AND agents AND LLM AND (credit | attribution)` (24). Round 2: `("message-level" | "per-message" | "each message" | "single message") AND (credit | contribution | value | influence) AND "multi-agent" AND LLM` (6); `influence AND "multi-agent" AND LLM AND RL AND (communication | message) AND (reward | credit)` (4); the C3 reference list (15 ids fetched and read).

---

## Item 4. Rubric chosen by mutual information with counterfactual contribution; judge score calibrated to counterfactual credit before it is used as reward

**Verdict: PARTLY.** Split in two:
- Choosing among rubric designs by the information their output carries about counterfactual contribution: **NOT FOUND** in these searches.
- Calibrating a cheap credit signal against executed counterfactuals on a sampled subset, then training on it: **PARTLY**. Done for a single agent with a fitted predictor (PCCC-RL). Judge-versus-ablation agreement has been measured for multi-agent systems (Agents that Matter). The two have not been joined for a rubric judge in swarm RL.

| Paper | What it does | Difference from ours |
|---|---|---|
| PCCC-RL, 2606.05263 (Meng et al., 2026-06; ACML 2026 according to its arXiv comment) | "Predicts each action's credit up front, checks a random subset" by counterfactual replay, and corrects the prediction with inverse selection probabilities. HotpotQA and MuSiQue. | Single agent; the predictor is a fitted model, with no rubric and no judge; correction is a doubly-robust estimator, where we refit a calibration map. Same tasks as our T1. Under identical information its single-update gain over the simpler baseline is not separable from zero (full text: +0.12 and +0.36 points, intervals include 0). |
| Agents that Matter, 2605.27621 (Lu et al., 2026-05) | Compares LLM-judge attribution with real agent ablation; "introspective LLM judges fail to faithfully approximate this behavior"; leave-one-out is as good as combinatorial methods. | Analysis only. It already owns the finding "judge credit disagrees with counterfactual credit". |
| LEAD-RL, 2611.17041 (Wu et al., 2026-11-12) | Shared-policy main agent plus subagents; a training-time rubric labels each subagent report helpful, neutral or harmful and gates its inherited team advantage. | Rubric credit inside swarm RL, published two weeks ago. One rubric, never checked against a counterfactual, judge sees the reference answer. |
| MAPPA, 2601.23228 (Li et al., 2026-01) | Coach LLM scores every action 0–10; all agents trained. | Holistic judge, no calibration. |

Single-agent precedent for fitting a scorer to rollout-measured credit and then training on it: process reward models, for example Math-Shepherd 2312.08935 (step labels from Monte Carlo rollouts, used in step-by-step PPO) and PAV 2410.08146 (a verifier predicts the step-level advantage under a prover policy and serves as dense RL reward). A reviewer will read our calibration step as the multi-agent, rubric-judge version of this line.

Rubric-selection neighbours: ORSD 2611.06543 (picks among self-generated rubric bundles by "alignment between rubric satisfaction and task success"), Rubricon 2610.38220 (samples rubrics and keeps the most discriminative), EvoLM 2605.03871 (rubric generator trained for discriminative utility), RACE 2610.40096 and RARE 2610.25434 (adapt the rubric when its reward saturates or stops discriminating). All score a rubric against outcome or preference labels on whole responses; none against counterfactual contribution of a message, and none with a mutual-information criterion.

Information-theoretic rewards: CPMI 2604.10660 (contrastive pointwise mutual information between a reasoning step and the correct answer as the step reward, ACL 2026), CoSIR 2610.17893 (each shared message scored by the reduction in team surprisal; Qwen3-4B/8B and Gemma-3-4B trained by self-play on distributed-evidence tasks). CoSIR is an information measure used directly as the message reward, in the task family of our T1 and T3.

Rubric rewards and their failure modes (for related work): Rubrics as Rewards 2507.17746 (ICLR 2026), 2610.26932, ARCO 2606.21262 (per-step rubric model co-evolving with the agent; HotpotQA, 2Wiki, MuSiQue), MRRG 2607.01830, reward hacking 2605.12474 and CHERRL 2606.04923, Rubric Dropout 2608.11669, protocol-level rubrics 2609.38847, judge ensembles 2610.21179, Shapley attribution over rubric checks 2610.24971, Semantic Cooperative Games 2607.18255 (single-trajectory semantic Shapley, no re-runs), Yang et al. 2511.10687 (framework paper: Shapley credit refined into per-message rewards by a judge; no experiments).

Queries, round 1: `rubric AND ("mutual information" | "information-theoretic" | "information gain" | informativeness | bits)` (317, first 40 by date read); `rubric AND (RL | GRPO | reward) AND LLM`, 2026 only (242, first 60 read); `(judge | rubric | "reward model" | "process reward") AND calibrat* AND counterfactual` (15); `(rubric | "LLM judge") AND "multi-agent" AND (credit | contribution | attribution)` (49). Round 2: `(rubric | judge | "reward model") AND "mutual information" AND (reward | RL)` (9); `"rubric selection" | "rubric design" | "rubric quality" | "discriminative rubric"` (33); `("doubly robust" | amortized | surrogate | "control variate" | "prediction-powered") AND credit AND (counterfactual | replay) AND LLM` (4); `(judge | rubric | "process reward") AND "multi-agent" AND RL AND ("per-message" | "per-agent" | "per-action")` (4); `(rubric | checklist) AND ("mutual information" | "conditional entropy" | "information-theoretic")` (4); `("LLM judge" | "reward model") AND ("mutual information" | "information-theoretic") AND (credit | contribution | counterfactual | causal)` (12); web: "rubric judge reward calibrated against counterfactual credit multi-agent".

---

## Item 5. The combined system: fast single-GPU swarm RL with rubric credit, against single-agent RL and swarm RL baselines

**Verdict: PARTLY.** No paper found with all of: one GPU, 8–30B models, blackboard swarm, per-post credit from a calibrated rubric, comparison with single-agent RL and the published swarm-RL methods at equal GPU time. Three November 2026 papers each cover a large part.

| Paper | What it does | Difference from ours |
|---|---|---|
| Avalon-M1, 2611.32539 (Zarov et al., 2026-11-24) | One policy plays a CEO and up to eight specialists that work through a message board and shared workspace; trained from one collective advantage; wall-clock limit per rollout; compares with a same-token single agent and with eight independent attempts plus selection. | 120B model, no per-agent credit ("a shared-advantage baseline"), latency is "derived", computed from token counts (see H). It owns "RL-trained organization with a shared policy and a board" and the single-agent comparison. |
| LEAD-RL, 2611.17041 (2026-11-12) | Shared-policy swarm RL with rubric-gated credit; five benchmarks; BrowseComp +2.49 points and 24.5% lower critical-path cost over shared team credit. | Hierarchical delegation, web research tasks, no speed system, no rubric selection or calibration. It owns "rubric credit in swarm RL". |
| Octopus, 2611.06956 (Sha et al., 2026-11-03) | Serving runtime, memory manager and RL trainer co-designed around a shared KV prefix tree; 89.6% KV hit rate; training deduplicates shared prefixes (8.1x average); Qwen3.5-4B, rank-64 LoRA. | Branches of one agent with `fork`/`read_thread`, binary reward, one group advantage per tree. It owns "serving and RL co-designed around shared prefixes for a multi-thread agent". |
| When Does Multi-Agent RL Improve LLM Workflows?, 2605.24202 (Zeng et al., 2026-05) | Three workflows, Qwen3 0.6B–4B, shared versus per-role policies; single-agent RL matches or beats trained voting and orchestrator–worker teams. | The standing negative result our C2 has to beat (see H). |

Baselines named in the design, all verified: Kimi K2.5 / PARL 2602.02276, MAPPA 2601.23228, SHARP 2602.08335 (full text: evaluated on MuSiQue, GAIA-text, WebWalkerQA, FRAMES), MAPoRL 2502.18439 (ACL 2025; full text: GSM8K and other reasoning sets), MATPO 2510.04678, MARFT 2504.16129. Others from September to November 2026: OPSD4MAS 2611.16206 (communication turned into token-level credit by on-policy self-distillation plus leave-one-out filtering), MultiAgent-OPD 2610.23234 (shared-parameter leader–searcher–answerer team, frozen teacher scores subagent tokens), IAPO 2611.07495 (interaction-aware orchestrator credit), BCMAAC 2610.35398, CoSIR 2610.17893, MAPL 2609.32827, TeamGym 2610.37571 (training and evaluation environment for teams with distributed pivotal information, by the first author of MAPoRL; a candidate replacement or addition for T3). Single-GPU RL systems (single agent): CTRL 2611.27119, EpiLoRA 2611.03899, LOCAL 2608.15241 ("first single-GPU runtime" for continuous on-device agent learning, handles adapter-version invalidation of KV caches).

Queries, round 1: `("multi-agent" | swarm | "agent team") AND (RL | GRPO | "policy gradient") AND LLM AND (fine-tuning | training | LoRA) AND (collaboration | cooperative | orchestrator | subagents | communication)`, 2026-08-25 onward (25); `("single GPU" | "one GPU") AND ("multi-agent" | swarm) AND LLM AND (RL | training)` (6); `swarm AND (RL | GRPO) AND LLM`, 2026 (8). Round 2: title contains (multi-agent | swarm | team | collective | organization | orchestrator | subagent) AND abstract (RL | GRPO | RLVR) AND LLM, 2026-09-01 onward (35); `"shared LoRA" | "shared policy" | "parameter sharing"` AND multi-agent AND LLM AND RL (5); web: "single GPU multi-agent LLM swarm reinforcement learning shared prefix KV cache rubric credit".

---

## Item 6. Single-GPU throughput bound for a communicating swarm, compared with measurement

**Verdict: PARTLY.** The ingredients of the bound are published: batched decoding is limited by memory bandwidth over weights plus KV, and shared-prefix batches decode faster. A closed-form bound in the number of agents and the shared-context length for a communicating swarm, plotted against measured swarm throughput, was not found.

| Paper | What it does | Difference from ours |
|---|---|---|
| Mind the Memory Gap, 2503.08311 (Recasens et al., IEEE CLOUD 2025); SLIM, 2607.29575 (same group) | GPU profiling: large-batch decoding stays memory-bound, DRAM bandwidth saturates in the attention kernels as active context grows; SLIM is a saturation-aware performance model for picking batch size. | Independent requests, no agents, no shared context. This is the physical basis of our `b·B/(W + b·κ·L)` line. |
| Hydragen, 2402.05099 (Juravsky et al., 2024) | Exact attention split into shared prefix and unique suffix. Full text: throughput "always remains within 50% of the upper bound where attention is entirely removed from the model". | The bound is an empirical no-attention run, with no formula; no communication between sequences. |
| Feather, 2605.06046 (Rathi et al., 2026-05) | Prefix-homogeneous batches reach higher decode throughput than larger mixed batches; scheduler learned by RL. | Empirical; a point in favour of our layout, with no bound. |
| AAFLOW+, 2607.10987 (Sarker et al., 2026-07) | KV as a first-class object in multi-agent workflows; gains "based on an analytical cost model parameterized by empirical hardware microbenchmarks". | A cost model for multi-agent KV sharing, used to produce the numbers; it is not compared with a measured end-to-end run. |

Also: token-budget theory 2610.23246 (closed-form optimal number of debating agents from the reading-versus-reasoning trade-off; accuracy, not speed), LIFE 2508.00904 (analytical TTFT/TPS forecasting from hardware specs), BatchLLM 2412.03594 (MLSys 2026 according to its arXiv comment), PackInfer 2602.06072, MASSys 2611.28671 (see G).

Queries, round 1: `(throughput | "tokens per second") AND ("upper bound" | "analytical model" | "closed-form" | "performance model" | "theoretical limit") AND (agents | agentic) AND LLM AND (serving | inference | GPU)` (4); `("analytical model" | "performance model" | roofline | "closed-form") AND ("LLM inference" | "LLM serving") AND batch AND throughput` (16); `("memory-bound" | "memory bandwidth") AND ("KV cache" | decoding) AND throughput AND batch` (47); `("shared prefix" | "common prefix") AND throughput AND batch AND (attention | "KV cache")` (7). Round 2: `("agents per GPU" | "number of agents" | "concurrent agents") AND throughput AND GPU AND LLM AND (bound | scaling | limit)` (0); `("communication overhead" | "reading cost" | prefill) AND "multi-agent" AND LLM AND (throughput | speedup) AND (Amdahl | analytical | "scaling law" | "upper bound")` (3); web: "throughput upper bound batched LLM decoding memory bandwidth weights plus KV cache shared prefix".

---

## (a) Verdicts

| # | Piece | Verdict | Closest |
|---|---|---|---|
| 1 | Round-synchronous blackboard, shared board first, one cached prefix | PARTLY | TokenDance 2604.03143, MORTIS 2611.08638 |
| 2 | Same-round posts as the GRPO comparison group | PARTLY (close) | AT-GRPO 2510.11062, C3 2603.06859 |
| 3 | Per-message counterfactual credit by fork and continue, cheap through the prefix | DONE in substance | C3 2603.06859, CCPO 2603.21563, 2608.14375 |
| 4a | Rubric chosen by mutual information with counterfactual contribution | NOT FOUND | ORSD 2611.06543, CoSIR 2610.17893 |
| 4b | Judge score calibrated to counterfactual credit, then used as RL reward | PARTLY | PCCC-RL 2606.05263, Agents that Matter 2605.27621, PAV 2410.08146 |
| 5 | Combined single-GPU swarm RL with rubric credit and the full baseline set | PARTLY | Avalon-M1 2611.32539, LEAD-RL 2611.17041, Octopus 2611.06956 |
| 6 | Throughput bound for a communicating swarm against measurement | PARTLY | 2503.08311, Hydragen 2402.05099 |

## (b) Papers a reviewer is most likely to say we duplicate, ranked

1. **C3, 2603.06859.** Shared-context teams, executed per-message counterfactuals from the recorded prefix, same-context alternatives as the comparison group, the cost argument from prefix reuse, and a proof that ablation credit is biased. It covers items 2 and 3 and criticizes our definition of c.
2. **Avalon-M1, 2611.32539.** Shared policy, message board, RL from collective reward, comparison with a same-token single agent and with independent attempts. A reviewer will read our system as "Avalon-M1 on one GPU with credit".
3. **LEAD-RL, 2611.17041.** Rubric judge assigns per-report credit in shared-policy swarm RL.
4. **AT-GRPO / Stronger-MAS, 2510.11062.** Agent- and turn-wise same-prompt groups for GRPO in multi-agent training.
5. **TokenDance, 2604.03143** (with MORTIS 2611.08638). Round-level KV sharing for synchronized agents on one A100-80GB; reordering prompts for prefix reuse.
6. **PCCC-RL, 2606.05263.** Cheap credit prediction corrected by a replayed random subset, on HotpotQA and MuSiQue.
7. **Octopus, 2611.06956.** Serving and RL co-designed around shared KV prefixes.
8. **Agents that Matter, 2605.27621.** Judge credit checked against ablation.
9. **SHARP 2602.08335, MAPPA 2601.23228, CCPO 2603.21563, CoSIR 2610.17893.** Already baselines or close neighbours.

## (c) Claims that can no longer be stated as new

- "Counterfactual credit for a single message is computed by re-running from the shared prefix" and "the shared prefix makes it affordable": C3 2603.06859. Removal specifically: CCPO 2603.21563 and 2608.14375.
- "Samples from the same context form the comparison group in multi-agent LLM policy gradients": AT-GRPO 2510.11062 and C3.
- "A rubric judge gives each agent's contribution its own credit in swarm RL": LEAD-RL 2611.17041; with a holistic judge, MAPPA 2601.23228.
- "LLM-judge credit disagrees with counterfactual credit": Agents that Matter 2605.27621.
- "Predict credit cheaply, check a random subset by replay, correct the prediction": PCCC-RL 2606.05263.
- "Agents in synchronized rounds share KV on one 80 GB GPU": TokenDance 2604.03143. "Reorder the prompt to expose a shared prefix": MORTIS 2611.08638.
- "A shared-policy team with a message board trained by RL beats or matches a same-budget single agent": Avalon-M1 2611.32539.
- "Decoding throughput is bounded by memory bandwidth over weights plus KV": 2503.08311.

What can still be stated, on the evidence of these searches: the mutual-information criterion for choosing a rubric (4a) and its test against RL gains (C3 in the design); calibration of a rubric judge to counterfactual credit inside swarm RL; the closed-form swarm throughput line with measurements; and the measured combination on one GPU with the full baseline matrix at equal GPU time. The single mechanism that gives speed, grouping and credit at once is a framing of known parts.

## Points that contradict or strain the design document

1. **Definition of true credit c (§5.2: one branch keeps the post, one removes it).** C3 Proposition 1 (full text) shows that ablating a message that downstream agents read shifts the downstream observation distribution, so the result measures "the value of the agent's presence", with an offset that more rollouts do not shrink; substitution by a resample from the same context is the unbiased per-decision advantage. CCPO uses removal and is criticized in C3 for it. The design should either use substitution for c, or report both and say which one the reward is calibrated to.
2. **"N posts from the same context are a natural comparison group" (§1).** With role suffixes the N contexts differ. AT-GRPO states that GRPO grouping breaks when prompts vary by role, and Dr. MAS shows that a baseline shared across agents with different reward distributions destabilizes training. The ablation list has in-round versus global normalization and has no per-role normalization; the no-roles setting is the only one where the group is exactly valid.
3. **Baseline set (§4.2) misses three papers.** LEAD-RL (rubric-gated credit, shared policy) is the nearest method to OURS and is absent. Avalon-M1's rule is R2 (one team advantage for every token) and should be named there. C3 (substitution credit) is the stronger form of R5.
4. **Forks by re-feeding the prefix.** Matteson 2606.15621 reports that re-fed prefixes can change counterfactual credit estimates on batch-variant kernels and that vLLM's batch-invariant kernels remove the effect. The smoke test S-A records E0-versus-E4 answer agreement; the fork path needs the same check.
5. Checked and consistent: SHARP did use MuSiQue; MAPPA and MAPoRL did use math tasks; 2609.35875 does report debate tying or losing to budget-matched voting; HiddenBench is 2505.11556 (accepted at ICML 2026) and AgentsNet is 2507.08616.

## Reference list

Verified entries are in `paper_swarm/references.bib` (68 entries) with the per-entry record in `paper_swarm/BIB_LEDGER.md`. Raw API records, full texts and the scripts are in `lit/_work_K/`.

## Not done

No citation-chain expansion beyond C3's reference list. OpenReview and conference sites were used only to confirm venues for the reference list, not searched for unpublished submissions. Full text was read for the eleven papers named at the top; all other descriptions are from abstracts.
