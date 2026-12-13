# H. 单卡 swarm + RL 的五个方向快速初筛（2026-11-26）

范围：两轮检索，只看标题和摘要；十篇最关键的论文另外打开了 arXiv HTML 正文取数字（2611.32539 只读了前三分之一、2611.27119、2605.07579、2605.24202、2609.39247、2607.06503、2605.08527、2609.36393、2610.10833、2611.02678）。正文里的数字由网页抓取工具摘出，没有逐条对照 PDF，下文用「正文」标出。本文出现的 87 个 arXiv id 都在 2026-11-26 用 arXiv API 的 `id_list` 查询核对过 id、标题、第一作者和 v1 日期。serving 与效率（Parrot、Autellix、KVCOMM、DroidSpeak、LatentMAS、Cache-to-Cache）和 debate vs voting 另有初筛，这里没有重做。

| 方向 | 判定 | 最近的 2026 论文 | 还空着的 |
|---|---|---|---|
| 1 rollout 与训练交错或异步的 RL 训练系统 | 有（单卡：部分） | 2611.27119 CTRL, 2611.03899 EpiLoRA, 2605.08527 MARLaaS, 2604.26256 DORA, 2609.36830 PACE | 一张 80 GB 卡上，引擎和 LoRA 训练器共用一份基座，负载是多 agent 共享前缀 |
| 2 LLM agent 团队的多智能体 RL 微调 | 有（通信成本进奖励、同算力单 agent 对照：部分） | 2611.32539 Avalon-M1, 2605.24202, 2603.06859 C3, 2604.17693 COSAC, 2602.07848 MARTI-MARS² | 8–30B、共享黑板、逐条消息记功、和同算力单 agent RL 对齐比较 |
| 3 用自己搜索出的已验证成功样本训练开源模型 | 有 | 2601.16175 TTT-Discover, 2611.02678 Reap, 2605.17283 OProver, 2610.04851 CURIO, 2606.07856 | 成功样本来自 swarm；训练后在大采样预算下仍胜过基座 |
| 4 用价值模型或自我预测分配搜索算力 | 部分 | 2605.07579 POISE, 2609.39247 AC2, 2607.06503, 2610.05572, 2611.02678 Reap | 同一模型的自我预测在并行 agent 之间分配算力，并和外部预测器在同样信息下比较 |
| 5 奖励里含墙钟时间或算力 | 部分（接近有） | 2609.36393 RPG, 2610.10833 On the Clock, 2608.24658 Parason, 2611.32539 Avalon-M1, 2601.16486 | 固定硬件上实测时间做奖励的 swarm；让多出来的时间变成更高的分数 |

---

## 方向 1：rollout 生成与训练交错或异步的 RL 训练系统

**判定：有。** 2026 年这是系统方向最挤的题目之一，两轮检索里直接相关的系统和算法论文约 40 篇。「单卡」是其中最薄的一块：判定为部分。

2025 的基线：verl（HybridFlow，2409.19256，Guangming Sheng）、OpenRLHF（2405.11143，Jian Hu）、AReaL（2505.24298，Wei Fu，全异步，比同步快 2.77 倍）、PipelineRL（2509.19128，Alexandre Piché，约 2 倍）、Agent Lightning（2508.03680，Xufang Luo）、SkyRL-Agent（2511.16108，Shiyi Cao）、RollArt（2512.22560，Wei Gao，1.31–2.05 倍）。

最相关的 2026 论文：
- **2611.27119** *CTRL: Concurrent Training and Rollout for LLM Reinforcement Learning via GPU Co-Residency*，Ruijia Yang，2026-11-20，arXiv。每张卡上同时驻留一个 rollout 引擎和一个 learner rank，用 CUDA MPS 分时，优化器状态放主机内存，权重逐层流过一个有界的显存窗口。在 H100、A800、RTX 4090 上用 Qwen3 模型，吞吐是 verl 两种异步基线中较强者的 1.11–2.24 倍（24 组设置，陈旧度上限 2）。正文：Qwen3-8B/14B，全参训练；端到端实验都是 4 卡或 8 卡节点，单卡只有微基准（RTX 4090 上引擎和 learner 同驻，产出是各自独占的 1.24–1.31 倍）；发布新权重时暂停解码、把在途请求存成部分响应、前缀缓存作废、恢复后在新版本下重新 prefill，每条轨迹记最早的行为策略版本；用「发布闸门」保证被消费的 batch 陈旧度不超过 T（T=0/2/4），不丢样本。没有用 LoRA。
- **2611.03899** *EpiLoRA: Fusing Many LoRA Adapters into Low-Precision GEMMs for Serving and RL*，Hieu Tran，2026-11-02，arXiv。vLLM 插件，把多个 adapter 的下投影并进低精度 GEMM 的收尾阶段；LoRA RL 训练器直接在引擎的 FP8 基座权重上计算，不需要 16 位副本，27B 模型在一张 48 GB 卡上训练。单 adapter 解码每 token 时间比 vLLM 最快配置低至多 24%。只读了摘要。
- **2605.08527** *MARLaaS: Multi-Tenant Asynchronous Reinforcement Learning as a Service*，Timothy Tin Long Yu，2026-05-08，arXiv。多个任务共用一个基座、各持一个 LoRA；rollout、环境交互、训练三段解耦、事件驱动。32 个并发任务下加速器利用率最多提高 4.3 倍，端到端训练时间减少 85%。正文：一台引擎用 multi-LoRA batching 同时服务多个 adapter，训练串行（一次只更新一个任务），每个任务只用自己最新版本策略产生的轨迹；硬件是 16–32 个 Ascend NPU，模型 Qwen3-0.6B/14B/32B；adapter 更新时在途生成和缓存怎么处理没有写。
- **2604.26256** *DORA: A Scalable Asynchronous Reinforcement Learning System for Language Model Training*，Tianhao Hu，2026-04-29，arXiv。提出异步训练要守的三个约束：轨迹内策略一致、数据完整、陈旧度有界；做法是多版本流式 rollout：同时保留多个策略版本，以满足轨迹内策略一致。吞吐是现有系统的 2–3 倍，万卡级工业训练比同步快 2–4 倍。
- **2609.36830** *Where Does Staleness Accumulate? Pool Aware Effective Staleness Control for Asynchronous RL in LLM Post-Training*，Chenliang Li，2026-09-29，arXiv。把陈旧度拆成生成期和排队期两部分，按池子占用量自适应地拒收过旧轨迹（PACE）。同样墙钟预算下六个基准平均准确率比不过滤的异步 RL 高 18.7%，用少 47.1% 的 GPU 时间追平同步 RL。

陈旧度的算法侧还有一组：2602.17616 VCPO（Luke J. Huang，2026-02-19；按有效样本量缩放学习率，128 步离策略仍稳定，工具任务快 2.5 倍）、2610.09597 COPC（Zicheng Hu，2026-10-07；优势估计也要做离策略修正）、2607.01083（Jingwei Song，2026-07-01；最大稳定学习率约与同步间隔 S 成反比）、2605.17570 Mu-GRPO（Minghao Tian，2026-05-17；约 2 倍墙钟加速）、2605.12070（Zhong Guan，2026-05-12；异步下旧 logits 缺失的修复）、2610.21640 ReFlow（Yukun Tian，2026-10-15；近期轨迹回放，吞吐 2.06 倍）。

权重同步和缓存：2609.25442 WeightBridge（Xuanlin Jiang，2026-09-21；GPU 停顿时间最多降 42 倍）、2611.00646 ShardFly（Jiayu Xiao，2026-10-31）、2608.10402 TideRL（Yanyu Ren，2026-08-11；KV 缓存命中率 1.58 倍）、2610.03286 VenusRL（Mingjun Zhang，2026-10-02；端到端 4.24 倍）、2611.22206 TAILROLL（Niloofar Gholipour，2026-11-17；GRPO 组里样本够了就提前终止长尾响应）。面向多 agent 的训练系统：2602.09578 FlexMARL（Zhida Jiang，2026-02-10；按多 agent 执行图调度，7.3 倍）、2606.04484 AgentJet（Qingxu Fu，2026-06-03）。小硬件：2601.21699 DAVID-GRPO（Hojae Han，2026-01-29；四张 RTX 3090、每步 144 条 rollout、Qwen2.5-1.5B）。

**还空着的：** 没有找到在一张卡上、引擎和 LoRA 训练器共用同一份基座、并报告端到端 RL 吞吐的系统。CTRL 的单卡数据是微基准，全参训练；EpiLoRA 只有摘要里一句话；MARLaaS 的 LoRA 共享是多卡多租户。LoRA 更新后前缀缓存和在途生成怎么处理，只有 CTRL 写清楚了（全部作废重算）。多 agent 共享长前缀（黑板）时这笔重算代价有多大，没有人测。

---

## 方向 2：LLM agent 团队 / swarm 的多智能体 RL 微调

**判定：有。** 训练方法、记功方法、训练框架在 2026 年都有多篇。两个子问题是部分：通信成本进奖励，以及和同算力单 agent 的对照。

2025 的基线：MAPoRL（2502.18439，Chanwoo Park，ACL 2025）、MARFT（2504.16129，Junwei Liao）、Optima（2410.08115，Weize Chen；奖励里有 token 成本）。

最相关的 2026 论文：
- **2611.32539** *Avalon-M1: Reinforcement Learning from Collective Rewards*，Iliyan Zarov，2026-11-24，arXiv。一个 CEO 加最多八个专员共用一个策略，通过消息板和共享工作区协作，用同一个由结果得出的优势训练，每条 rollout 有时限。Avalon-M1-Mini（120B）在 147 个环境上训练；八人组织把 IMO-ProofBench-Advanced 从 23.8% 提到 39.0%；12 个基准上，组织达到相近分数所用的推算延迟约为同 token 单 agent 的三分之一、八次独立尝试加选择的一半多一点。正文（前三分之一）：基座是 Nemotron-3-Super-120B-A12B；算法 CISPO，组大小 16，不用 critic；所有 token 拿到同一个集体优势，不估计单个 agent 的贡献；训练时每条 rollout 的墙钟上限从 2 小时升到 5 小时多；评测的「推算延迟」由 token 数按固定速率换算，不是硬件计时；同 token 的延长思考能追回组织增益的约五分之四，八次独立尝试加选择平均只落后不到 1 分。训练用的 GPU 数量在读到的部分没有找到。
- **2605.24202** *When Does Multi-Agent RL Improve LLM Workflows? Workflow, Scale, and Policy-Sharing Tradeoffs*，Yifan Zeng，2026-05-22，arXiv。三种工作流（Eval-Opt、Voting、Orch-Workers）、Qwen3 三个规模、GRPO，共享策略（SP）对每类角色一个策略（IP）。放进同样结构的单 agent RL 追平或超过训练后的 Voting 和 Orch-Workers，只有 IP 下的 Eval-Opt 超过它。正文：Qwen3-0.6B/1.7B/4B，LoRA rank 64；所有角色拿同一个二值结果奖励；Math 4B 上 Eval-Opt 未训练 48.2、SP 65.8、IP 75.2，单 agent RL 66.6；作者说明各配置没有按生成 token 或算力对齐；奖励里没有 token 项。SP 学得慢的原因是按输出平均 loss 让短输出角色占了大部分梯度，按长度重新加权后 SP 追上 IP。
- **2603.06859** *The Trace Is the State: Exact Credit Assignment for LLM Agent Teams*，Yanjun Chen，2026-03-06，arXiv。团队通过共享上下文通信时，下游读到的一切都在 trace 里，所以可以真的执行反事实：在一个决策点换掉一条消息、把运行续到终局（C3）。4 次续写的排序和 16 次续写参考的秩相关 0.69，同样数据训练的 critic 只有 0.29；作为优势训练 2 agent 团队胜过 MAGRPO，训练 token 比 MAPPO 少 37%。
- **2604.17693** *COSAC: Counterfactual Credit Assignment in Sequential Cooperative Teams*，Shripad V. Deshmukh，2026-04-20，NeurIPS 2026。无 critic 的顺序团队反事实记功，直接效应的方差界不含团队规模；LLM 微调里训练 regret 比最好的无 critic 基线低 17%，Python 编码上比 MA-GRPO 低 61%。
- **2602.07848** *MARTI-MARS²: Scaling Multi-Agent Self-Search via Reinforcement Learning for Code Generation*，Shijie Wang，2026-02-08，arXiv。把多 agent 树搜索当成可学习的环境，从参数共享的同构多角色训练走到异构多 agent 训练；8B/14B/32B，两个 32B 协作达到 77.7%；结论是策略多样性越高、RL 的上限越高。

其他：2602.08847 Dr. MAS（Lang Feng，2026-02-09，NeurIPS 2026；按 agent 各自归一化优势，数学 avg@16 +5.6%、搜索 +15.2%）；2603.21563 CCPO（Zhongyi Li，2026-03-23）；2602.08335 SHARP（Yanming Li，2026-02-09；Shapley 记功，比单 agent 高 23.66%、比多 agent 基线高 14.05%）；2604.22785（Elai Ben-Gal，2026-04-03；九个 agent，边际贡献信号比共享奖励学得快）；2601.21972 CoLLM-CC/DC（Shuo Liu，2026-01-29；集中式 critic 在长程稀疏奖励下胜出）；2608.01425（Yi Mao，2026-08-02；每个 agent 一个 LoRA，奖励上升时可能只是一个 agent 包办）；2605.16727 PopuLoRA（Roger Creus Castanyer，2026-05-16；7B 共享冻结基座上的 LoRA 种群，和按 adapter 对齐算力的单 agent 基线比）；2602.08272（Junwei Su，2026-02-09；理论：子任务独立时 MARL 才省样本）。

通信成本：LAMaS（2601.10560 与 2607.13359 是同一工作，Xi Shi，2026-01-15；对关键路径上的算子加延迟惩罚，端到端延迟降 50% 以上，学的是编排图，不改 LLM 权重）；2602.23864 RUMAD（Chao Wang，2026-02-27；PPO 控制器调通信拓扑，token 成本降 80% 以上，LLM 冻结）。

**还空着的：** 把通信成本写进奖励并且更新 LLM 权重的，检索到的 2026 年论文只有 Avalon-M1（通过时限）。逐条消息记功只在 2 agent 链上做过（C3）。两篇做了单 agent 对照的论文给出的结论一致：训练后的团队在准确率上相对同结构或同 token 的单 agent 优势很小，Avalon-M1 的优势在延迟。8–30B 模型、共享黑板、算力对齐的单 agent RL 基线，这三样没有同时出现过。

---

## 方向 3：用自己搜索得到的已验证成功样本训练开源模型

**判定：有。** 测试时 RL、expert iteration、过滤式行为克隆在 2026 年都有开源模型上的结果，而且已经出现负面证据。

2025 的基线：ThetaEvolve（2511.23473，Yiping Wang；8B 模型测试时 RL，在圆堆积和自相关不等式上取得新界）、STP（2502.00212，Kefan Dong；猜想与证明自博弈）、Self-play SWE-RL（2512.18552，Yuxiang Wei，ICML 2026）。AlphaProof 的正式论文没有查 arXiv id。

最相关的 2026 论文：
- **2601.16175** *Learning to Discover at Test Time*，Mert Yuksekgonul，2026-01-22，arXiv。在单个测试问题上做 RL，目标和搜索子程序都偏向最有希望的解（TTT-Discover）。用开源的 gpt-oss-120b，在 Erdős 最小重叠问题、一个自相关不等式、GPUMode 内核竞赛（比已有最好快至多 2 倍）、AtCoder 往届比赛和单细胞去噪上取得新的最好结果；通过 Tinker API 训练，每个问题几百美元。
- **2611.02678** *Reap: Uncovering Monte Carlo proof search with a lightweight model*，Yutong Wang，2026-11-02，arXiv。Lean 4 里的策略-价值 MCTS 加迭代的搜索式 RL，1.7B 模型。miniF2F-test pass@32 79.9%。正文：从 Qwen3-1.7B-Base 出发，策略头和价值头共用主干；AlphaProof 式 expert iteration 五个阶段，只保留通过 Lean 重放验证的自己搜出的轨迹；RL 全程 60 个 A100 GPU 日；pass@32 从 SFT 的 62.3% 升到 79.9%。
- **2605.17283** *OProver: A Unified Framework for Agentic Formal Theorem Proving*，David Ma，2026-05-17，arXiv。agentic 证明、SFT、RL 多轮交替：修复轨迹做 SFT 数据，解不出的难题留给 RL。OProver-32B 的 Pass@32：MiniF2F 93.3%、ProverBench 58.2%、PutnamBench 11.3%。
- **2610.04851** *CURIO: Curiosity-Driven Test-Time Learning for Open-Ended Discovery*，Tao Feng，2026-10-04，arXiv。测试时 RL 加隐状态世界模型的预测误差奖励。Qwen3 8B 到 235B，六个数学发现任务中五个胜过只用任务奖励的对照，圆堆积追平已报告最好结果，Hadamard 相对提升 18.3%。
- **2606.07856** *Teacher-Free Self-Training Amplifies but Does Not Compound: A Pass@K Crossover on a Free-Verifier Domain*，Igor Lima Strozzi，2026-06-05，arXiv。生成器、学出来的 critic、精确验证器，全部跑在一张 24 GB 卡上的 4-bit Qwen3-4B。critic 引导的选择比验证器过滤的 best-of-k 高 9.1 个百分点；逐轮自训练的增益递减；训练后的模型在 pass@8 胜出，在 pass@64 被基座反超。自训练集中了概率质量，没有扩大能解的范围。

其他：2610.06269 Guidance-TTT（Chonghe Jiang，2026-10-05；测试时只训练一个小的策略指导模型，大模型冻结负责实现）；2606.29082 Evolution Fine-Tuning（Young-Jun Lee，2026-06-27；2B–9B，22 个留出任务平均 +10.22%）；2607.07820 DeepSearch-World（Xinyu Geng，2026-07-08；轨迹生成、过滤、微调循环，9B，BrowseComp 31.2%）；2610.11605 NanoProof（Matěj Kripner，2026-10-08；全开源，miniF2F pass@16 50.8%，算力比 AlphaProof 少四个数量级以上）；2601.20802 SDPO（Jonas Hübotter，2026-01-28；测试时对单题训练，达到同样发现概率所需尝试少 3 倍）。

对训练必要性的反面证据：2609.25510 Hill Sampling（Jacob Beck，2026-09-22；冻结模型反复改最好的已验证解，圆堆积上创公开方法最好结果，8 张 H100 几小时；测试时用进化策略更新权重还不如学习率设为零）；2610.32046 TTME（Yepeng Liu，2026-10-23；只更新外部记忆，在五个数学任务上全部胜过测试时训练，FLOPs 少 82.8–84.6%）。

**还空着的：** 成功样本由 swarm 产生、并在一张卡上闭环训练的做法没有找到。2606.07856 给出了一个必须过的检验：训练后的模型要在大采样预算（pass@64 一类）下仍然胜过基座。和冻结模型搜索（Hill Sampling、TTME）在同样墙钟下的比较，现有测试时训练论文大多没有做。

---

## 方向 4：用学出来的价值模型或自我预测分配搜索 / swarm 算力

**判定：部分。** 「模型做自己的 critic」在单 agent RL 里已经有两篇；外部预测器做提前终止有一批；同一模型的自我预测和外部预测器在同样信息下比较、并用来在并行 agent 之间分配算力，没有找到。

2025 的基线：RL^V（2505.04842，Kusha Sareen；推理模型同时学价值，测试时扩展效率 8–32 倍）、STL（2503.02878，Ethan Mendes；8B 价值模型自我改进）、MAPR（2510.03259，Yoonjeon Kim，ICML 2026；用 RL 训练模型预测自己 rollout 的通过率）。

最相关的 2026 论文：
- **2605.07579** *Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor's Internal States*，Yunho Choi，2026-05-08，NeurIPS 2026。一个线性 probe 读策略前向时已有的隐状态和熵，在线预测 prompt 级价值做基线（POISE）；用另一条独立 rollout 的状态预测本条的价值，保持梯度无偏。摘要：probe 和一个单独的 LLM 规模价值模型打平。正文：Qwen3-4B 上 probe 对 Avg@8 的 Pearson r 0.838、MAE 0.126；只用 prompt 隐状态 r 0.569；平均分 58.10，DAPO 56.75。价值只用作基线，没有用于分配 rollout、提前终止或搜索；没有读别的模型状态的 probe。
- **2609.39247** *Trust the Critic More*，Kaiyue Wen，2026-09-30，arXiv。critic 不再只做基线：用它给 1 万 token 的动作块记功，并且不必把每条轨迹跑到结束（AC2）。Qwen3-4B，FineProofs-RL，超过 GRPO 峰值 18.5% 所需解码 FLOPs 少 2.5 倍。正文：critic 就是策略本身，通过 prompt 查询、和策略共享参数；critic 误差低于阈值的题目只续写一个块，四分之一仍做完整 rollout 以监控误差；没有和外部 critic 比较。
- **2607.06503** *Doomed from the Start: Early Abort of LLM Agent Episodes via a Recall-Controlled Probe Cascade*，Kai Ruan，2026-07-07，arXiv。在 agent 自己的隐状态上放线性 probe 预测失败，多轮级联控制召回。90% 召回下 TextCraft 省 60.2% 生成 token、WebShop 省 54.9%；只看行为的监控一直更弱。正文：Qwen-2.5-7B、Llama-3.2-3B、Qwen3-1.7B；决策只作用于单条 episode，省下的算力没有重新分给其他尝试；只在推理时用，不是 RL 的 critic。
- **2610.05572** *Disentangling Task Difficulty from Run-Level Failure in Agent Failure Prediction*，Mohsen EsfandyariDoulabi，2026-10-04，arXiv。已报告的 AUROC 0.85–0.94 主要来自任务难度；同一任务内区分哪次运行会失败，早期监控只有 0.50–0.55（轨迹预测器、公开的监控器、隐状态 probe 都如此）。固定 token 预算下按任务分配胜过只做终止；提前终止要到任务内 AUROC 0.84–0.93 才有收益。
- **2611.02678** Reap（见方向 3）。价值头和策略共用主干，预测剩余搜索代价，用在 PUCT 选择里。正文：把价值置零，miniF2F 解出数从 195 降到 193，证明平均短约 1 步。

外部预测器：2610.25525 StopLoss（Jiarong Liang，2026-10-18；小的外部监控器，SWE-bench Pro 子集上每个保留解的成本降至多 31%，Qwen3-8B 主干时 48%）；2609.02783 EarlyEval（Yuling Shi，2026-09-02；LightGBM，省 13–26% 步数）；2610.19614 Precog-RM（Alexander Gill，2026-10-14；跨任务的轨迹结果预测，做 GRPO 的提前终止控制器，训练 FLOPs 降 47.3%）；2602.03584 V₀（Yi-Kai Zhang，2026-02-03；通用价值模型，rollout 前预测成功率来分配 GRPO 采样预算）；2610.13870 ARIA（Pascal Sowietzki，2026-10-09；外部元控制器决定何时请教强模型）。相关：2604.18419（Hen Davidov，2026-04-20，ICML 2026；价值低于放弃奖励时中途放弃）；2611.32013 *To Critic Or Not To Critic*（Jason Wei，2026-11-24；1200 多次训练，critic 在小 batch 和小预算下占优）；2610.15840 LVRL（Kaijie Zhu，2026-10-11；冻结 LLM 做价值函数，AppWorld 比 GRPO 高 13.6 分）；2605.05802 Selective Rollout（Zhiyuan Zhai，2026-05-07；组内动作前缀趋同就终止，墙钟快 10.7%）；2602.09375 LaPha（Hanchen Xia，2026-02-10；共享隐空间上的价值头引导测试时搜索）。

**还空着的：** 在同样的输入下，比较「模型预测自己能否成功」和「另一个模型或外部预测器预测它」，并把这个预测用于多条并行分支或多个 agent 之间的算力分配。POISE 最接近（自己的 probe 对单独的 critic），但只做基线；Doomed 只终止单条 episode。多 agent RL 里用自我预测做 critic 的没有找到。2610.05572 是这条路上的硬门槛：任务内 AUROC 低于 0.84 时提前终止没有收益。

---

## 方向 5：奖励里含墙钟时间或算力

**判定：部分（接近有）。** 2026 年已经有把实测时间写进 RL 目标的论文，也有负面结果；swarm 加固定硬件实测时间的组合只有 Avalon-M1 接近。

2025 的基线：Win Fast or Lose Slow（2505.19481，Hao Kang；延迟敏感的评测与部署，不训练）。

最相关的 2026 论文：
- **2609.36393** *Reward-rate Policy Gradient for Efficient Machine Learning Engineering Agents*，Muhang Tian，2026-09-28，arXiv。按半马尔可夫决策过程优化单位时间的回报：估计回报率，每个动作按它耗的时间扣费（RPG）。Qwen3.5-4B 加自我改进循环，固定时间预算内比普通 RL 在 MLE-Bench 上高 19.2%、NanoGPT 上高 85.7%。正文：r̃ = r − ρ̂·δ，δ 是脚本在沙箱里的实测墙钟；失败脚本按时限全额扣费再加惩罚，防止快速失败刷分；计时所用硬件没有写。
- **2610.10833** *On the Clock: Towards Punctual and Productive Time-Budgeted AI Agents*，Aaron Wang，2026-10-07，NeurIPS 2026 workshop。Qwen3.6-27B（MLE-Bench Lite）和 Qwen3-4B（Zork I）在明确的墙钟预算下工作；比较 harness 注入计时信息和带预算奖励的 GRPO。RL 在 Zork 上几乎完全守时并泛化到没见过的预算，但在 MLE-Bench 上没有超过未训练的 harness。正文：Zork 奖励是（得分 + 0.1×接近预算的奖励），超过 1.1 倍预算则清零；训练到 500 步时 128 条 rollout 里 127 条靠重复一个无效指令填时间；多预算训练塌到最短预算的策略；训练用一台 8×H200。
- **2608.24658** *Parason: Revealing Subtask and Trial Parallelism in LLM Reasoning*，Zhengyang Zhang，2026-08-25，arXiv。把串行推理改写成并行结构，用 PA-GRPO 训练，奖励同时含准确率、延迟和两种并行比例。AIME24/25 上平均加速约 1.7 倍，准确率相当。
- **2611.32539** Avalon-M1（见方向 2）。训练时每条 rollout 有墙钟上限，并行工作只有在时限前提高回报才有价值；评测用按 token 换算的推算延迟。
- **2601.16486** *Timely Machine: Awareness of Time Makes Test-Time Scaling Agentic*，Yichuan Ma，2026-01-23，arXiv（检索结果显示收录于 ACL 2026，没有核对）。把测试时算力定义为墙钟时间；Timely-RL 先 SFT 冷启动再用 RL 学时间规划，摘要没有给出数字。

其他：2606.11440 INFRAMIND（Ahasan Kabir，2026-06-09；按服务队列状态调整多 agent 编排，10–300 秒时限内答对且准时的比例从 20.4% 升到 33.8%，不训练 LLM）；LAMaS（见方向 2）；2609.00813 AnySearch（Xiaowei Sun，2026-09-01；一个策略适应任意工具预算）；2611.12125 CARE-PO（Xiaoyang Ye，2026-11-09；工具调用成本进奖励）；2607.25816（Jiabao Ji，2026-07-28；同一模型预测自己下一步工具调用来隐藏等待时间，Hit@1 44.1→61.2）；2602.14468 LACONIC（Chang Liu，2026-02-16；长度成本的约束式 RL，输出短 50% 以上）。

**还空着的：** 「固定硬件上 T 秒内解出」作为 swarm 的 RL 目标，时间用实测。已有工作里，时间要么是单 agent 的动作耗时（RPG、On the Clock），要么是按 token 换算的（Avalon-M1 评测、LAMaS）。On the Clock 的负面结果是这个方向的核心难点：RL 很快学会守时，学不会把多出来的时间变成分数。swarm 里每个 agent 的 token 用量会改变引擎的 batch 行为，时间奖励和引擎吞吐之间的耦合没有人研究。

---

## 组合：单卡 swarm + 黑板通信 + 带时间奖励的验证器 RL + 自我预测做价值 / critic

已经在同一篇论文里出现的组合：
- 共享策略 + 消息板 + 集体结果奖励的 RL + 时限：**Avalon-M1（2611.32539，11-24）**。它用 120B-A12B 模型在集群上训练，不用 critic，不做逐 agent 记功，评测延迟是推算值。
- 一张卡上训练与推理并存 + 单 agent RL：CTRL（2611.27119，单卡只有微基准）、EpiLoRA（2611.03899，27B LoRA RL 在一张 48 GB 卡上）。
- 自我预测做 critic + 单 agent RL：POISE（2605.07579）、AC2（2609.39247）。AC2 还用它少跑 rollout。
- 实测时间进奖励 + 单 agent RL：RPG（2609.36393）、On the Clock（2610.10833）。
- 一张 24 GB 卡 + 学出来的 critic + 验证器 + 自训练：2606.07856（单 agent，4-bit Qwen3-4B，结论偏负面）。
- 共享上下文通信 + 逐条消息的精确记功：C3（2603.06859，2 agent 链）。

没有找到的组合：
- 8–30B 模型的 swarm 在一张卡上做 RL，引擎和 LoRA 训练器共用一份基座。
- 多 agent RL 里由同一个模型的自我预测充当 critic 或价值；以及自我预测对外部预测器、用于 swarm 内算力分配的比较。
- swarm 的奖励含固定硬件上的实测墙钟时间。
- 上面四项同时出现。两两组合里，「单卡 + 多 agent RL」和「自我预测 critic + 多 agent」这两对也没有找到。

要引用和对照的先例：Avalon-M1 是整体设定最接近的一篇，延迟优势是它的主要结论，准确率相对同 token 单 agent 和八次独立尝试的优势很小。2605.24202 说明同结构的单 agent RL 是必须有的基线。2606.07856 和 2610.05572 分别给自训练和提前终止设了要过的检验。

## 检索记录

- arXiv API（`export.arxiv.org/api/query`，提交日期 2026-01-01 至 11-27）：12 个组合查询成功，覆盖方向 1 和 2；之后返回 429。
- arxiv.org 高级检索（摘要字段，同一日期范围）：30 个查询，覆盖方向 2–5 和补漏（expert iteration / AlphaZero / AlphaProof、test-time RL、self-play、value model、early stopping、self-prediction、critic、wall-clock / time budget / latency × reward、cost-aware、blackboard / message board / swarm、single GPU）。
- API 恢复后用 `id_list` 取回并核对了 165 条记录，本文引用其中 87 条。
- Web 检索 5 次；打开 arXiv HTML 正文 10 篇。
- 没做：引用链扩展、OpenReview、各框架的 GitHub 和文档（verl、ART、Unsloth 等没有 arXiv 论文的单卡方案只在一次 web 检索里见到，没有核对，没有写进正文）。
