# G. Agent swarm on one 80 GB GPU, ~100x faster: quick literature screen

Date: 2026-11-26. Scope: 2 search rounds, titles + abstracts; full text opened only to pull a headline number or a benchmark list.

Question: how to simulate an agent swarm on a single A100-class GPU with ~100x speed-up, for (1) search-based problem solving and (2) multi-role discussion; who has done it and how.

**Verification.** Every arXiv id in this file was returned by the arXiv API (export.arxiv.org) with the title, first author and v1 date written next to it. Venues marked "(web)" come from a search-result listing and were not checked on the venue site. Numbers come from abstracts unless marked "full text"; full-text numbers were extracted by an automated page read and should be rechecked before they go into a paper.

**Ids you asked me to confirm**

| Paper | arXiv id | First author | v1 date |
|---|---|---|---|
| KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems | 2510.12872 | Hancheng Ye | 2025-10-14 |
| DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving | 2411.02820 | Yuhan Liu | 2024-11-05 |
| LatentMAS = "Latent Collaboration in Multi-Agent Systems" | 2511.20639 | Jiaru Zou | 2025-11-25 |
| Cache-to-Cache: Direct Semantic Communication Between Large Language Models | 2510.03215 | Tianyu Fu | 2025-10-03 |
| Autellix: An Efficient Serving Engine for LLM Agents as General Programs | 2502.13965 | Michael Luo | 2025-02-19 |
| (Parrot: Efficient Serving of LLM-based Applications with Semantic Variable) | 2405.19888 | Chaofan Lin | 2024-05-30 |

Name clash to watch: "KVComm: Enabling Efficient LLM Communication through Selective KV Sharing" is a different paper (2510.03346, Xiangyu Shi, 2025-10-02). There is also Q-KVComm (2512.17914).

---

## A. Systems / efficiency for many agents on one GPU

**Verdict: 有 for each mechanism taken alone (gains of 1.7x to 15x); 没有 for 100x end to end, and 没有 for the mechanisms stacked and measured on search or discussion quality.**

Nearest papers we did not have:

1. **TokenDance** (2604.03143, Zhuohang Bian, 2026-04-03). Agents that run in synchronized rounds and all read each other's outputs ("All-Gather") hold nearly duplicate KV caches. Reuse is done once per round for all agents, and sibling caches are stored as block-sparse diffs against one master copy. Single A100-80GB, Qwen2.5-7B/14B, GenerativeAgents and AgentSociety traces. Up to 2.7x more concurrent agents than vLLM with prefix caching under an SLO; per-agent KV storage down up to 17.5x; 1.9x prefill over per-request position-independent caching. Full text: absolute counts are small (8 agents vs 2 for vLLM at QPS 16 under a 1.5 s round SLO).
2. **ScaleSim** (2601.21473, Zaifeng Pan, 2026-01-29, ICML 2026 poster (web)). Only about 20% of simulated agents call the LLM at a time, and the order is predictable; an "invocation distance" estimate drives prefetch and eviction of per-agent GPU state (prefix caches, adapters). Full text: one H100, Qwen2.5-7B, 25 to 1,000 agents. Up to 1.74x over SGLang.
3. **Multi-LoRA roles with a shared cache.** LRAgent (2602.01053, Hyesung Jeon, 2026-02-01, ICML 2026 poster (web)): base-weight cache shared across roles, adapter part kept low-rank; throughput and TTFT "close to fully shared caching". ForkKV (2604.06370, Shao Wang, 2026-04-07): fork with copy-on-write for KV; up to 3.0x throughput over multi-LoRA serving systems. PReCache (2609.34054, Hyesung Jeon, 2026-09-28): training-free; 3.1x TTFT and 2.3x per-request throughput over no sharing, 1.1 points accuracy loss.
4. **Agent-aware scheduling.** TOPAS (2608.25523, Hongqiu Ni, 2026-08-26): decides jointly which agent prefixes stay cached and which requests run; mean/p99 job completion time down up to 39.8%/49.4% on synthetic DAGs, 22.0%/26.6% on a MetaGPT workflow, inside SGLang. CacheScout (2608.14624, Rui Zhang, 2026-07-16): learns agent-to-agent transitions online to guide eviction and prefetch; TTFT down 18–45%, peak throughput up to +57% over vLLM. Pythia (2604.25899, Shan Yu, 2026-04-28): workflow semantics exposed to the serving layer; no number in the abstract. Stateful Inference (2605.26289, Victor Norgren, 2026-05-25): persistent KV across turns, only new tokens ingested, prompt-lookup speculative decoding; 2.1x to 4.2x per turn over vLLM and SGLang.
5. **Latent (non-text) messages.** Thought Blocks (2610.23056, Zhenhan Guan, 2026-10-16): the message is a fixed-size KV block built in one shot; 8.6x average latency speed-up over text multi-agent communication, 2.5x over autoregressive latent communication, 84.8% fewer autoregressive steps. Swarm Telepathy (2610.15095, Abdulrahman Alabdulkareem, 2026-10-10): cross-family KV transfer with no prefill; 4x wall-clock and +40% accuracy over text-to-text. Warning paper: "Do Latent Channels Actually Communicate?" (2607.26773, Huixiang Zhang, 2026-07-29) replaces the latent message with one from a different example and finds a large share of the gain survives (Qwen3-4B on MATH-500: 8.33 of 15.00 points).
6. **Shared-cache branching, the closest to search.** Octopus (2611.06956, Tianming Sha, 2026-11-03): an episode is a GPU-resident DAG; `fork` shares the parent KV prefix in O(1), `read_thread` mounts a sibling's KV pages without copying; 89.6% KV hit rate; Qwen3.5-4B reaches 49.6% on BrowseComp-Plus. Earlier and related: Hogwild! Inference (2504.06261) and Group Think (2505.11107) run several reasoning threads inside one shared KV cache.

Also seen: ICaRus (2603.13281, Sunghyeon Woo, 2026-02-27, ICLR 2026 (web)): fine-tuned models share one frozen "logical encoder" so their KV caches are identical; up to 11.1x lower P95 latency and 3.8x throughput with 8 models. PrefillShare (2602.12029, same first author): 4.5x lower p95, 2.0x throughput. PolyKV (2604.24971, Ishan Patel, 2026-04-27): 15 agents read one compressed KV pool, 19.8 GB to 0.45 GB. CoMixKV (2611.10096, Weizhong Huang, 2026-11-06): joint mixed-precision KV quantization across agents. Speculative Actions (2510.04371, Naimeng Ye, 2025-10-05): a fast model guesses the next action and runs it in parallel; up to 20% latency reduction. AI Metropolis (2411.03519, Zhiqiang Xie, 2024-11-05, MLSys 2025 (web)): out-of-order simulation, 1.3x to 4.15x. Warp-Cortex (2601.01298, single author): 100 agents in 2.2 GB on an RTX 4090; the 1,000-agent figure is theoretical, weak evidence.

**What seems open.** All of these report serving metrics (TTFT, job completion time, agents under an SLO) on replayed traces or QA sets. None reports solution quality of a search or a discussion at fixed wall-clock, none stacks the mechanisms, and the largest end-to-end figure is 15x (Autellix, already known to us).

---

## B. Search with swarms of small open-weight models

**Verdict: 有 for "small open-weight models reach AlphaEvolve-level bounds and gold-level olympiad scores"; 部分 for single-GPU and for a learned predictor that allocates the search budget.**

1. **ThetaEvolve** (2511.23473, Yiping Wang, 2025-11-28). One 8B model (DeepSeek-R1-0528-Qwen3-8B), a large program database, batch sampling, optional RL at test time. Full text: circle packing 2.63598308 against AlphaEvolve's 2.63586276; each step is 32 prompts x 16 responses = 512 programs; with a 1.5B model on 4 A6000 the same 400 steps take 5.4 h against 63.6 h for OpenEvolve (about 11.8x, from batching). Stated hardware is 8 A100-80G, so the one-GPU case is unreported.
2. **Hill Sampling** (2609.25510, Jacob Beck, 2026-09-22). Sample programs from a frozen open-weight model, keep the best so far, condition every later sample on it. State of the art on circle packing among published methods and better than the AlphaEvolve reference on Erdős minimum overlap, in hours on eight H100. Its message: the evolutionary harness and test-time weight updates are not needed.
3. **Small-model and cost-aware evolution.** Helix (2603.07642, Chang Su, 2026-03-08): 14B model, circle packing 2.63598308. CodeEvolve (2510.14150, Henrique Assumpção, 2025-10-15): Qwen3-Coder-30B beats the AlphaEvolve score on both circle-packing instances at about 10x lower cost than a closed ensemble. LEVI (2605.09764, Temoor Tanveer, 2026-05-10): diversity-preserving archive, a router that sends local edits to small models, a rank-preserving proxy benchmark; best score at a 3.3–6.7x smaller budget, 35x cheaper on one problem. FrugalEvo (2610.03675, Hui Chen, 2026-10-02): strong model proposes strategies, cheap model implements, prompts are built to share prefixes across steps for cache reuse; circle-packing state of the art for 0.55 to 1.68 USD against about 50 USD for the multi-agent baselines CORAL and SwarmResearch. ExpEvolve (2610.29303): idea-level factors, up to 5.0x sample efficiency.
4. **Hard math with small models.** QED-Nano (2604.04898): 4B model, agent scaffold spends up to 2M tokens per problem (web). SU-01 (2605.13301, Yafu Li, 2026-05-13): 30B-A3B backbone reaches the IMO 2025 gold line with test-time scaling. MaxProof (2606.13473, Jiacheng Chen, 2026-06-11): one model acts as generator, verifier, refiner and ranker over a population of proofs with tournament selection; 35/42 on IMO 2025. Pythagoras-Prover (2606.12594, Joshua Ong Jun Leang, 2026-06-10): 4B model at 86.1% miniF2F pass@32, 32B solves 93 of 672 PutnamBench. AIMO 3 lessons (2603.27844, Natapong Nitarach, 2026-03-29): the one clean single-GPU data point, one H100 80 GB, 5 hours, 50 IMO-level problems; every prompt-diversity trick fails, majority vote reaches 42/50 while pass@20 is about 45.5, and the paper says a verifier-based selector could close that gap.
5. **A predictor of success allocates the budget.** FOREAGENT (2601.05930, Jingsheng Zheng, 2026-01-09): the LLM predicts which of two ML solutions will win before running them (61.5% pairwise accuracy); predict-then-verify converges 6x faster and scores +6%. Lean cost-quality agent (2606.04883, Kári Rögnvaldsson, 2026-06-03): a control plane estimates the chance of success and the cost of one more attempt and decides whether to continue or restart; cost down 28.9% on a PutnamBench subset. BAVT (2603.12634, Yushu Li, 2026-03-13): a residual value critic prunes branches; the low-budget setting beats the baseline run at 4x the budget. Reap (2611.02678, Yutong Wang, 2026-11-02): policy-value MCTS in Lean with a lightweight model, 79.9% miniF2F pass@32. Scorpio (2611.00350, Anirudh Buvanesh, 2026-10-30): measures why self-evaluation stops closing the pass@1 to pass@N gap, then scores randomly grouped candidates jointly; same peak accuracy at 17–42% lower inference cost. PAC-CF (2604.14345): calibrated irreversible pruning. PACEvolve++ (2605.07039): a trainable advisor picks hypotheses, a frontier model implements them.

Multi-agent search with communication: CORAL (2604.01658, Ao Qu, 2026-04-02) and SwarmResearch (2607.02807, Yuvraj Virk, 2026-07-02). Both run frontier or API coding agents, not a local swarm.

**What seems open.** Time-to-bound on one GPU is never reported; the "small model" results use eight GPUs. Success predictors exist for ML engineering and Lean, not for AlphaEvolve-style program search driven by the searching model's own prediction of its candidates. "Evolution or Illusion?" (2609.19799, Tal Oved, 2026-09-17) shows method rankings flip across the seeds-by-iterations grid, so a speed claim has to be made on that whole frontier.

---

## C. Multi-role discussion at equal compute

**Verdict: 有. The matched-budget answer is mostly "discussion ties voting", with one small positive result.**

1. **Beyond Symmetric Agents** (2609.35875, Leonardo Ferreira, 2026-09-26). 23 small open-weight models, five tasks, 5,500+ runs, every debate configuration paired with a generation-budget-matched majority vote. Debate ties or loses to self-consistency while costing 1.6x wall-clock and 3.4x tokens. Personas lower accuracy, mixed-model teams lose to a vote over their own rosters, nearly all the benefit comes from the first exchange. Debate transcripts silently overflow the serving context window; fixing that alone moves the comparison from -1.8 points to parity.
2. **Single-Agent LLMs Outperform Multi-Agent Systems on Multi-Hop Reasoning Under Equal Thinking Token Budgets** (2604.02460, Dat Tran, 2026-04-02). Qwen3, DeepSeek-R1-Distill-Llama, Gemini 2.5; the single agent matches or beats every multi-agent architecture when reasoning tokens are held constant.
3. **Multi-Agent Reasoning Improves Compute Efficiency** (2605.01566, Florian Valentin Wunderlich, 2026-05-02, ACL 2026 SRW (web)). The positive result: at equal compute, debate +1.3 and Mixture-of-Agents +2.7 points over self-consistency on MMLU-Pro; self-consistency saturates earlier.
4. **When it can help.** "When Debate Helps" (2610.04686, Zihao Zhao, 2026-10-03): two conditions, a correct proposal must exist when the majority is wrong ("recoverable headroom"), and the readout must use verification evidence; societies selected for proposal coverage gain at matched budget. Matched-ceiling study (2605.09618, Julia Hu, 2026-05-10): 960 generated tokens per example, Llama-3.1-8B and Ministral-8B; an oracle that picks greedy, vote or debate per example gains about 14 points, yet vote entropy cannot find the cases where debate is needed (66% of debate-helpful examples have a unanimous but wrong vote). Token-budget theory (2610.23246, Manh Nguyen, 2026-10-16): reading peers' messages consumes the same window as reasoning; closed-form optimal number of agents from single-agent measurements. Background: Debate or Vote (2508.17536, Hyeong Kyu Choi, 2025-08-24; NeurIPS 2025 from memory, unchecked) proves debate is a martingale over beliefs.
5. **Efficient variants, token cost against full text debate.** S²-MAD (2502.04790): -94.5%, under 2% accuracy loss. iMAD (2511.11306, Wei Fan, 2025-11-14): a small classifier triggers debate only when it is likely to fix a wrong answer, up to -92%. RUMAD (2602.23864, Chao Wang, 2026-02-27, AAMAS 2026 (web)): PPO controller over the communication graph, over -80%. SVR-MAD (2605.23099, Weifan Jiang, 2026-05-21): graph built from who survives peer challenge, -61%. GroupDebate (2409.14051): -51.7%. DySCo (2606.01828) and sparse topology (2406.11776): no number in the abstract. Latent versions are LatentMAS and Thought Blocks (section A); an arXiv query for latent or KV-based debate with an efficiency claim returned nothing else.

**What seems open.** Every efficient-debate paper measures itself against full text debate, not against independent sampling plus voting. Latent or KV-shared discussion compared with voting at matched wall-clock on one GPU has not been run.

---

## D. Benchmarks and communication

### D1. What the efficiency papers evaluate on

| Paper | Benchmarks / workloads | Task score | Speed | Hardware, models |
|---|---|---|---|---|
| KVCOMM (full text) | MMLU in a RAG setting, GSM8K, HumanEval; 2 to 5 agents | with vs without reuse: MMLU 64.7–69.9 vs 47.1–69.9; GSM8K 79.6–81.5 vs 81.1–82.4; HumanEval 81.4–83.2 vs 83.9–86.3 | reuse rate 67.6–87.6%; TTFT up to 7.8x for the fifth agent, about 6.7x mean with three agents, against full prefill | one H100; Llama-3.1-8B, Qwen2.5-Coder-7B |
| DroidSpeak (full text) | LongBench subsets HotpotQA, multifieldQA_en, 2wikimQA, multi_news, lcc, repobench-p; case studies on GSM8K and HumanEval | F1, Rouge-L, code similarity, negligible loss | prefill 1.7–3.1x, throughput up to 4x, against no sharing | two nodes of 8 A100-80G; 7B to 70B pairs |
| LatentMAS (full text) | GSM8K, AIME24, AIME25, GPQA-Diamond, MedQA, ARC-Easy, ARC-Challenge, MBPP-Plus, HumanEval-Plus | +14.6% (sequential) and +13.3% (hierarchical) over a single model; +2.8 and +4.6 over text multi-agent | 4x and 4.3x end to end over text multi-agent; 2.6–7x over vLLM-served text multi-agent; output tokens -70.8% and -83.7% | 8 A100-80G; Qwen3-4B/8B/14B |
| Cache-to-Cache (full text) | OpenBookQA, MMLU-Redux, ARC-Challenge, C-Eval; LongBench-E for length scaling | +6.4–14.2% over single models; +3.1–5.4% over text-to-text | 2.5x average latency over text-to-text (1.5x to 14.4x per pair) | one A100, batch size 1; 0.5B to 4B models |
| Autellix (full text) | ShareGPT, BFCL v3 (ReAct tool calls), LATS (MCTS on HotpotQA), a mix | none reported | 4–15x program throughput at equal latency over vLLM | 8 A100-80G; Llama-3.1-8B on one GPU |
| Parrot | chain and map-reduce summarization, chat, MetaGPT-style multi-agent coding (seen in figure names only; evaluation text not re-read, uncertain) | none (from memory) | "up to an order of magnitude" (abstract) | not checked |
| TokenDance (full text) | GenerativeAgents and AgentSociety traces | output divergence from vLLM only | see A.1 | one A100-80G; Qwen2.5-7B/14B |
| ScaleSim (full text) | AgentSociety, AgentSociety with GenerativeAgents-style spatial interaction, information diffusion on a social graph | none | 1.74x over SGLang; per-step time, TTFT | one H100; Qwen2.5-7B |
| TOPAS | three synthetic DAGs, two MetaGPT software workflows | none | job completion time | SGLang |

Two things stand out. The communication papers (KVCOMM, LatentMAS, C2C) test on single-answer QA, math and code sets where communication is not required to solve the task. The systems papers (Autellix, Parrot, TokenDance, ScaleSim, TOPAS) report no task score at all. Note for KVCOMM: the automated read found a 4.9-point drop on 2-agent HumanEval (86.3 to 81.4) and a table TTFT (428.6 ms to 17.5 ms) that differs from the abstract's 430 ms to 55 ms; recheck before citing.

### D2. Benchmarks where agents must communicate

| Benchmark | Automatic verifier | Runs with 8–30B open-weight models on one 80 GB GPU | Published evidence that communication beats independent sampling + voting at matched compute |
|---|---|---|---|
| MultiAgentBench / MARBLE (2503.01935, Kunlun Zhu, 2025-03-03) | rule-based for Minecraft, Werewolf, database, coding; LLM judge for research and bargaining | paper ran Llama-3.1-8B, 3.1-70B, 3.3-70B through a hosted API; 8B locally is feasible | none; only an agent-count ablation, no voting baseline, no token matching |
| HiddenBench (2505.11556, Yuxuan Li, 2025-05-15, ICML 2026 (web)), 65 hidden-profile tasks, facts split across agents | yes | 15 models tested; open-weight coverage not checked | voting cannot solve it by construction; groups still fail and get worse as they grow; a structured protocol helps |
| AgentsNet (2507.08616, Florian Grötschla, 2025-07-11), graph-theoretic coordination tasks, up to 100 agents | yes | not checked | communication required by construction; no compute-matched comparison |
| AlphaEvolve-style problem sets (source: 2511.02864, Bogdan Georgiev, 2025-11-03; circle packing, Erdős minimum overlap, autocorrelation inequalities) | yes, numeric scorer on CPU | yes: 8B (ThetaEvolve), 14B (Helix), 30B (CodeEvolve), all published on multi-GPU setups | mixed. CORAL (full text): four co-evolving agents reach 1103 cycles against 1180 for the best of four independent runs, with frontier agents and unmatched evaluation counts. Hill Sampling: no population beats evolution. Evolution or Illusion: more independent seeds can beat more depth |
| ALE-Bench (2506.09050, Yuki Imajuku, 2025-06-10) | yes, AtCoder Heuristic scorer | no 8–30B open-weight result found (uncertain) | none found |
| MLE-bench (2410.07095, Jun Shern Chan, 2024-10-09) | yes, Kaggle metric | heavy: each task trains models under a 24 h budget; no small open-weight result found | none; AIRA (2507.02554) compares greedy, MCTS and evolutionary policies |
| MLS-Bench (2605.08678, Bohan Lyu, 2026-05-09) | yes | not checked | none; reports that more search or compute alone does not remove the bottleneck |
| ARC-AGI-2 (2505.11831, Francois Chollet, 2025-05-17) | yes, exact match | yes; the Kaggle track runs offline on fixed hardware (from memory, unchecked) | none found |
| AIMO 3 (2603.27844) | yes, integer answers | yes: one H100 80 GB, 5 h for 50 problems | negative for prompt-diverse voters; discussion not tested |

### D3. Speed as a first-class metric

- **MASSys** (2611.28671, Haoyuan Zheng, 2026-11-21): runs the same workflow and task across serving substrates and load levels; records latency, delivery rate, cost, failures next to quality. The Star workflow drops from first to fourth in mean latency under KV-cache pressure while Chain rises from fourth to first.
- **MAFBench** ("Architectural Design, Not Only Model Intelligence, Governs Multi-Agent LLM Performance", 2602.03128, Abdelghny Orogat, 2026-02-03; the name MAFBench is from a web listing): nine frameworks with the LLM fixed; orchestration alone raises latency by over 60x, and a minimal implementation of the same paradigm removes that cost.
- **MAESTRO** (2601.00481, Tie Ma, 2026-01-01): 12 multi-agent systems, exported traces with latency, cost and failures.
- Fixed hardware, per-step time or agents under an SLO: ScaleSim, TokenDance, AI Metropolis.
- Quality at fixed wall-clock: AIMO 3 (5 h, one H100), CORAL (3 h per task), MLE-bench (24 h), Long-Horizon-Terminal-Bench 2.0 (2610.14146, Zongxia Li, 2026-10-09; 3 h with a checkpoint every 30 min). OrchBench (2607.25656): makespan in a deterministic simulator.
- Not found: agent-steps per second or candidates per second per GPU as a reported headline. It can only be derived, for example ThetaEvolve at about 10.5 programs per second on 4 A6000 with a 1.5B model (204.8K programs in 5.4 h).

---

## Bottom line: "a swarm on one GPU, 100x faster"

**Speed-ups that already exist, with their baselines**

| Layer | Gain | Baseline |
|---|---|---|
| Program-level scheduling (Autellix) | 4–15x program throughput | vLLM, same latency |
| Application-level dataflow (Parrot) | up to about 10x | request-level serving |
| Shared KV across models (ICaRus) | 11.1x lower P95, 3.8x throughput | separate caches, 8 models |
| Multi-LoRA shared cache (ForkKV, PReCache) | 3.0x throughput; 3.1x TTFT | multi-LoRA serving; no sharing |
| Round-level KV sharing (TokenDance) | 2.7x agents, 17.5x less KV memory | vLLM + prefix caching, one A100 |
| Simulation memory management (ScaleSim) | 1.74x | SGLang, one H100 |
| KV reuse across agents (KVCOMM, DroidSpeak) | 7.8x TTFT; 4x throughput | full prefill |
| Latent messages (LatentMAS, C2C, Thought Blocks, SwaT) | 4–4.3x; 2.5x; 8.6x; 4x | text multi-agent communication |
| Sparse or selective debate (S²-MAD, iMAD, RUMAD) | 5x to 18x fewer tokens | full text debate |
| Batched program sampling (ThetaEvolve) | about 11.8x wall-clock | OpenEvolve, same program count |
| Search architecture and routing (LEVI, FrugalEvo) | 3.3–6.7x budget, 35x on one problem; about 30x to 90x in dollars on circle packing | frontier-model runs; CORAL and SwarmResearch |
| Predict-then-verify (FOREAGENT) | 6x faster convergence | execute-everything ML agent |
| Framework overhead (MAFBench) | over 60x latency penalty measured | minimal implementation of the same paradigm |

No paper reports 100x end to end. The serving gains are all measured against vLLM or SGLang with batching and prefix caching already on, and they sit between 1.7x and 15x, so a 100x claim against that baseline needs several layers multiplied together or a change in the algorithm (fewer generated tokens, fewer evaluations), and a 100x claim against sequential one-agent-at-a-time calls would be mostly ordinary batching.

**What would still be new**

1. One stack on one 80 GB GPU that combines round-level KV sharing, forked branches, latent or one-shot messages and predictor-gated evaluation, reported as time-to-solution at equal quality. Each piece exists alone; the product is unmeasured.
2. Search quality at fixed wall-clock on fixed hardware. The systems papers report no task score; the search papers report no hardware throughput and use eight GPUs. AIMO 3 (one H100, 5 h) is the only existing format that already fixes both.
3. Budget allocation by the searching model's own prediction of candidate success in AlphaEvolve-style program search. Nearest neighbours are FOREAGENT (ML engineering, 61.5% pairwise), the Lean control plane (-28.9% cost) and iMAD (a classifier that decides whether to debate).
4. For discussion, the target has to be stated against voting, since matched-budget studies show debate about equal to independent sampling plus voting. The open cases are tasks where voting cannot work (information split across agents, HiddenBench or AgentsNet style) and latent or KV-shared discussion against voting at matched wall-clock.
5. A communication benchmark with an automatic scorer where 8–30B models have headroom and communication is required. KVCOMM, LatentMAS and C2C all test on GSM8K, MMLU, ARC or HumanEval, where it is not.

**Ids cited above without author or date (all confirmed through the arXiv API)**

| id | Title (short) | First author | v1 date |
|---|---|---|---|
| 2602.12029 | PrefillShare | Sunghyeon Woo | 2026-02-12 |
| 2601.01298 | Warp-Cortex | Jorge L. Ruiz Williams | 2026-01-03 |
| 2504.06261 | Hogwild! Inference | Gleb Rodionov | 2025-04-08 |
| 2505.11107 | Group Think | Chan-Jan Hsu | 2025-05-16 |
| 2610.29303 | ExpEvolve | Yongqiang Chen | 2026-10-21 |
| 2604.04898 | QED-Nano | "LM-Provers" (collective name) | 2026-04-06 |
| 2604.14345 | PAC-CF | Tianhao Qian | 2026-04-15 |
| 2605.07039 | PACEvolve++ | Minghao Yan | 2026-05-07 |
| 2502.04790 | S²-MAD | Yuting Zeng | 2025-02-07 |
| 2409.14051 | GroupDebate | Tongxuan Liu | 2024-09-21 |
| 2606.01828 | DySCo (Dynamic Trust-Aware Sparse Communication Topology) | Wanshuang Gou | 2026-06-01 |
| 2406.11776 | Improving Multi-Agent Debate with Sparse Communication Topology | Yunxuan Li | 2024-06-17 |
| 2507.02554 | AI Research Agents for ML (AIRA, MLE-bench) | Edan Toledo | 2025-07-03 |
| 2607.25656 | OrchBench | Zhenzhen Ren | 2026-07-28 |

Seen but not used above: Squeeze Evolve (2604.07725, Monishwaran Maheswaran, 2026-04-09; verifier-free evolution, about 3x lower API cost and about 10x fixed-budget serving throughput), TurboEvolve (2604.18607, Yang Yang, 2026-04-12; K candidates per call with an online scheduler for K), "Towards a Science of Scaling Agent Systems" (2512.08296, Yubin Kim, 2025-12-09; multi-agent change over single agent ranges from +80.8% to -70.0% by task), ExTS (2608.23848, Haoyang Fang, 2026-08-24; tree search under a small evaluation budget).

**Uncertain or unchecked items in this file:** venues marked (web); Parrot's workloads and its 11.7x figure (only "order of magnitude" confirmed from the abstract); NeurIPS 2025 for Debate or Vote; open-weight coverage of HiddenBench and AgentsNet; ARC Prize Kaggle hardware limits; ALE-Bench and MLE-bench results with small open-weight models (none found, not proven absent); all "full text" numbers were read by an automated fetch.
