# NEEDED_CITES: citation keys used by the drafted sections

Written 2026-11-26 by the drafting agent. `references.bib` and `BIB_LEDGER.md` were read, never edited.
Audit script: scratchpad `keys_audit.py` (lists every `\cite*` key in `main.tex` and `sections/*.tex` and checks it
against `references.bib`). State at 15:55: 37 keys used, 36 present in `references.bib` (68 entries), 1 missing,
4 `\needcite{}` markers with no key.

Citation rule followed: first draft cited only ids in `lit/G`, `lit/H`, `lit/J`; after the coordinator's second
message, keys are taken from `references.bib` (verified in `BIB_LEDGER.md`). Key = `arx` + arXiv id without the dot.

## 1. Keys used and present in references.bib (36)

| Key | Paper (short) | Used in | What the text says about it | Check |
|---|---|---|---|---|
| arx170706347 | PPO | method 3.5 | clipped surrogate | ok |
| arx210303874 | MATH | setup 4.1 | math task, level-5 train and test | ok |
| arx210609685 | LoRA | method 3.1 | one adapter serves every call | ok |
| arx210800573 | MuSiQue | setup 4.1 | split-evidence QA source | ok |
| arx220311171 | Self-consistency | setup 4.2 | the two Vote rows | ok |
| arx230514325 | Multi-agent debate | method 3.1, related P1 | private transcripts; discussion | ok |
| arx230906180 | vLLM | setup 4.4 | inference engine | ok |
| arx240203300 | GRPO | method 3.2, 3.5; setup 4.2 | group-relative objective; single-agent RL arm | ok |
| arx240519888 | Parrot | related P4 | schedules agent programs as a whole | ok |
| arx241102820 | DroidSpeak | related P4 | KV sharing across models | ok |
| arx250213965 | Autellix / Agentix | related P4 | program-level scheduling | ok |
| arx250218439 | MAPoRL | setup 4.2 | verifier-influence arm, debate readout | ok |
| arx250308311 | Mind the Memory Gap | bounds 3.6, related P4 | batched decoding is bound by memory traffic | verify use: abstract level (lit/K item 6) |
| arx250509388 | Qwen3 family report | setup 4.2 | cited for Qwen3.5-9B and Qwen3.8-27B | nearest citable report (ledger); model cards still needed |
| arx250511556 | HiddenBench | related P1, setup 4.1 | split information, test-only task | ok |
| arx250717746 | Rubrics as Rewards | related P3 | rubric scores as rewards for single agents | verify use: search abstract only (lit/J) |
| arx250817536 | Debate or Vote | related P1 | debate induces a martingale over beliefs | ok |
| arx251011062 | AT-GRPO | method 3.2, related P2 | groups several candidates for one turn of one agent | ok (lit/K full text) |
| arx251012872 | KVCOMM | related P4 | KV reuse across agents | ok |
| arx260123228 | MAPPA | related P3, setup 4.2 | one overall judge score per action, all agents trained | ok |
| arx260202276 | PARL (Kimi Agent Swarm) | related P2, setup 4.2 | trains the orchestrator alone | ok |
| arx260208335 | SHARP | related P2, setup 4.2 | rerun with one agent masked | ok |
| arx260306859 | C3 | method 3.2, related P2, setup 4.2 | substitution credit from the shared prefix; same-context groups | ok (lit/K full text) |
| arx260402460 | Single agent vs multi-agent, equal thinking tokens | related P1 | single agent matches or beats at the same thinking budget | ok |
| arx260403143 | TokenDance | method 3.2, related P4 | round-level KV sharing; shared blocks after private history | ok (lit/K full text) |
| arx260524202 | When does multi-agent RL improve workflows | related P2 | single-agent RL matches or exceeds two of three workflows | ok (lit/H full text) |
| arx260527621 | Agents that Matter | method 3.3, related P3 | judge scores order contributions, miss their size; diverge from ablation | verify use: numbers in lit/J carry a dagger |
| arx260605263 | PCCC-RL | related P3, setup 4.6 | predicted credit corrected on a replayed subset; doubly robust | ok (lit/K full text) |
| arx260702770 | Gemma 4 | setup 4.2 | cited for the three Gemma-4 bases | ok |
| arx260935875 | Beyond Symmetric Agents | related P1 | debate ties or loses to a budget-matched vote | ok |
| arx261004686 | When Debate Helps | related P1 | gain when a correct proposal exists while the majority is wrong | ok |
| arx261017893 | CoSIR | related P3 | message reward = reduction of team surprisal | verify use: abstract only (lit/K) |
| arx261106956 | Octopus | related P4 | serving and RL around a shared prefix tree, branches of one agent | ok (lit/K full text) |
| arx261108638 | MORTIS | related P4 | reorders prompt components to expose prefix reuse | verify use: abstract only (lit/K) |
| arx261117041 | LEAD-RL | related P3, setup 4.2 | rubric label gates the share of team advantage; judge reads the reference | verify use: "reads the reference answer" from lit/K |
| arx261132539 | Avalon-M1 | related P2, setup 4.2 | shared policy, message board, one advantage for every token | ok (lit/H, first third of full text) |

## 2. Key used but missing from references.bib (1)

| Key | Paper | Used in | Note |
|---|---|---|---|
| arx260615621 | Matteson, arXiv 2606.15621: re-feeding a prefix is not the same as resuming the live KV state | setup 4.3 (Statistics), app_stats (noise floor) | key given by the coordinator; id appears in lit/K item 3 and design section 12.4; not in the bib at 15:55 |

## 3. Citations wanted, no key in references.bib (`\needcite{}` in the text)

| Marker | Where | What is needed | Id from memory, unverified |
|---|---|---|---|
| APPS | setup 4.1 | APPS benchmark (training pool of the coding task) | arXiv 2105.09938 |
| LiveCodeBench | setup 4.1 | LiveCodeBench (coding test set) | arXiv 2403.07974 |
| MathArena | setup 4.1 | source of AIME26 and HMMT26 | NeurIPS 2025 D&B, DOI 10.52202/085713-0679 (from PAPER_WORKFLOW_LESSONS.md section 9) |
| Holm | setup 4.3 | Holm (1979), sequentially rejective multiple test procedure | Scand. J. Statist. 6(2):65-70 |

Also wanted, with no marker in the text yet:
- Model cards of Qwen3.5-9B, Gemma-4-12B, Gemma-4-26B-A4B, Qwen3.8-27B, Gemma-4-31B (the ledger advises a family
  report plus the model card).
- MASPRM (arXiv 2510.24803), named in STORY.md as the nearest work to rubric synchronization; one clause in related P3.
- HotpotQA (`arx180909600`, in the bib) only if the fallback task of the design is used.
- Efron and Tibshirani for the bootstrap, if the statistics appendix cites one.

## 4. In references.bib, verified, and left out of the drafts for space

Related work was cut to about 1.1 columns. These are ready to cite if room returns, with where they would go:
- related P1: arx260501566 (small gain for debate at equal compute), arx250708616 (AgentsNet).
- related P2: arx260208847 (Dr. MAS, per-agent normalization), arx260417693 (COSAC), arx260321563 (CCPO, removal
  credit), arx250416129 (MARFT), arx251004678 (MATPO), arx250804652 (MAGRPO), arx250921240 (Tree-GRPO),
  arx170508926 and wolpert2001optimal (counterfactual baselines, difference rewards).
- related P3: arx260718255 (Semantic Cooperative Games), arx260814375 (Wrong but Useful, value of a message by
  removal and replay), arx260604923, arx260811669, arx260512474 (rubric gaming), arx260621262, arx260701830,
  arx261026932 (rubric rewards), arx241008146 (PAV), arx230605685 (LLM as a judge).
- related P4: arx240205099 (Hydragen; also the reference for engine configuration E5, in a comment of
  `sections/speed_bound.tex`), arx260406370 (ForkKV), arx251120639, arx251003215, arx261023056 (latent messages),
  arx261127119 (CTRL), arx231207104 (SGLang), arx250701701 and arx261016120 (blackboard systems), arx230808155.

## 5. Uses to verify before submission

The descriptions marked "verify use" above come from abstracts or from automated page reads in the lit files. Two
statements need the paper itself:
1. LEAD-RL: "a rubric that reads the reference answer" (related P3). Source: lit/K item 4, one line.
2. TokenDance: "shared blocks placed after private history" (method 3.2, related P4). Source: lit/K item 1, full text.

## 2026-11-27：推导 v5 的文献核对后新增的必引（都已核对存在；作者全名写 bib 时再取）

来源和核对方式见 `../lit/L_derivation_v5_prior_art.md`。

| 用在哪 | 文献 | 编号 |
|---|---|---|
| k 个同分布样本的目标；留一优势；减均值 = 少一个样本的目标 | Tang, Zheng, Synnaeve, Munos, ICML 2025 | arXiv 2503.19595 |
| 贡献信号、基线不变性、三项噪声、移除与保留 | Ben-Gal, Tong | arXiv 2604.22785 |
| max@K 的留二基线 | Takashiro et al. | arXiv 2606.06080 |
| pass@K 策略优化 | Walder, Karkhanis | arXiv 2505.15201 |
| 独立加入概率下的指标 = 多线性扩展的偏导 | Marichal, Mathonet, EJOR 2011 | arXiv 1001.3052 |
| 多线性扩展；Banzhaf 值 | Owen 1972；Owen 1975 | 10.1287/mnsc.18.5.64；10.1002/nav.3800220409 |
| 半值 | Dubey, Neyman, Weber 1981 | 10.1287/moor.6.1.122 |
| 同一批随机子集估计所有成员的值 | Wang, Jia (Data Banzhaf), AISTATS 2023；Li, Yu, NeurIPS 2023 | arXiv 2205.15466 |
| 上下文片段的随机消融归因 | Cohen-Wang et al. (ContextCite) | arXiv 2409.00729 |
| 最优抽样分布的闭式 | Li, Yu, NeurIPS 2024；Witter et al., NeurIPS 2025 | arXiv 2410.23808；2506.11849 |
| 称重设计；对照与多个处理的平方根分配 | Hotelling 1944；Dunnett 1955 | 10.1214/aoms/1177731236；10.1080/01621459.1955.10501294 |
| 多阶段抽样的最优分配 | Cochran, Sampling Techniques, 3rd ed., 1977；Stuart 1954 | 10.1111/j.2517-6161.1954.tb00165.x |
| 带次序约束的分配 | Best, Chakravarti, Ubhaya 2000 | 10.1137/S1052623497314970 |
| Hoeffding 分解；正则泛函的展开 | Hoeffding 1948；von Mises 1947；Efron, Stein 1981 | 10.1214/aoms/1177730196；10.1214/aoms/1177730385；10.1214/aos/1176345462 |
| 不看自己动作的基线 | Wu et al., ICLR 2018 | arXiv 1803.07246 |
| 差分奖励 | Wolpert, Tumer 2001 | 10.1142/S0219525901000188 |
| 共享奖励下方差随 agent 数增长 | Kuba et al., NeurIPS 2021；Bagnell, Ng, NIPS 2005 | arXiv 2108.08612 |
| 对称团队的最优策略、混合策略 | Emmons et al., ICML 2022；Nishimori et al. | arXiv 2207.03470；2606.00151 |
| 信息的价值；实验的比较 | Howard 1966；Blackwell 1953 | 10.1109/TSSC.1966.300074；10.1214/aoms/1177729032 |
| 归因系数当 GRPO 的过程奖励（单策略） | Li et al. (AttriMem) | arXiv 2607.21106 |
| 跨题目的 rollout 分配 | Nguyen et al. (VIP)；Hu et al. (DUET) | arXiv 2602.01601；2605.08441 |
| 树上分叉数由方差和开销推出（单智能体） | Khomich et al. (EPIG-Tree)；Surio et al. (TWICE，引 v1) | arXiv 2609.20004；2610.31544 |
| 树形或前缀共享的 GRPO | Ji et al. (Tree-GRPO)；Hou et al. (TreeRL)；Li et al. (TreePO)；Kazemnejad et al. (VinePPO)；He et al. (BPO) | arXiv 2509.21240；2506.11902；2508.17445；2410.01679；2607.14171 |
| 带噪奖励下的优势加权与收缩 | Shen et al. (S-GRPO)；Han et al. (EBPO)；Liu et al. (Dr. GRPO) | arXiv 2508.05928；2602.05165；2503.20783 |
| 消息或记忆的阈值门；信息的价值 | Mao et al.；Dong et al. (BANDMAS)；Xue et al. (SafeRoute-MAS)；Liang et al. (UpliftMem) | arXiv 1912.05304；2608.00458；2611.13454；2609.36805 |
| 共用随机数的反事实生成 | Chatzi et al.；Ravfogel et al. | arXiv 2409.17027；2411.07180 |

## 2026-11-27: process layer (DERIVATION_v6), ids verified through the arXiv API / Crossref

| What it is cited for | Paper | Id |
|---|---|---|
| shared-weight swarm trained with a team advantage, 4 agents trained, 16 evaluated (baseline) | s3: Simple Scaling of Swarms via Cooperative Multi-agent RL (Jha et al.) | arXiv 2611.08615 |
| exact interaction expansion of policy improvement; second-order term | Learning Multi-Agent Orchestration: Higher-Order Interactions in Policy Improvement (Liu and Xiong) | arXiv 2611.07495 |
| Taylor expansion of the off-policy objective along time | Taylor Expansion Policy Optimization (Tang, Valko, Munos) | arXiv 2003.06259 |
| leave-one-out through a router re-run without the candidate | Ben-Gal and Tong, Corollary 2 | arXiv 2604.22785 |
| best-of-N aware fine-tuning with a fixed verifier | Chow et al. | arXiv 2412.15287 |
| max@k policy gradients, off-policy first-order form | Bagirov et al. | arXiv 2510.23393 |
| one model trained as generator and pairwise self-verifier on shared rollouts | V1 (Singh et al.) | arXiv 2603.04304 |
| selector trained by pairwise ranking of sibling candidates, agents frozen | MASPRM (Yazdani et al.) | arXiv 2510.24803 |
| same-weight clones; gate multiplying the team advantage, stated as biased | General learned delegation by clones (Li et al.) | arXiv 2602.13262 |
| learned pruning of parallel paths, generator frozen | Cut Your Losses! (Bi et al.) | arXiv 2604.16029 |
| single-model parallel reasoning trained with RL, additive parallelism rewards | APR 2504.15466; Parallel-R1 2509.07980; NPR 2512.07461; ThreadWeaver 2512.07843; AsyncThink 2510.26658 | arXiv |
| per-path Shapley credit for parallel reasoning | Fishing Out Free Riders (Zhang et al.) | arXiv 2607.18979 |
| parallel branches at almost no extra latency on one GPU | Faster and Better LLMs via Latency-Aware Test-Time Scaling (Wang et al.) | arXiv 2505.19634 |
| KV reads against parameter reads | Inference economics of language models (Erdil) | arXiv 2506.04645 |
| selection gain = judge correlation times expected maximum | Reddy M 2609.09776; Landesberg 2603.12520; Gui et al. 2610.34375 | arXiv |
| utility of selection; optimality of the conditional mean | Brogden 1949; Fernando and Gianola 1986; Blackwell 1953 | doi 10.1111/j.1744-6570.1949.tb01397.x; 10.1007/BF00266552; 10.1214/aoms/1177729032 |
