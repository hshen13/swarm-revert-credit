# J. Agent swarm 里怎么给每条贡献记功（评分细则/裁判） — 初筛

日期：2026-11-26。两轮检索（标题+摘要，关键几篇读了正文前半）。标 † 的内容来自被截断页面的模型摘要，没有逐字核对。

## 结论

没有解决。现有做法分三类：绕开、让裁判逐步打分、真删掉重跑。裁判打分和真实贡献的一致性已经有人量过，结果是排序勉强对、数值不对。

## 1. 绕开：只训练调度者

- **Kimi K2.5 Agent Swarm / PARL**（2602.02276）。奖励 `r = λ1·r_parallel + λ2·r_finish + r_perf`，λ1、λ2 训练中退火到 0。只训练 orchestrator；子 agent 冻结，轨迹不进优化目标，输出当作环境观测。论文明说冻结的原因之一是 credit assignment ambiguity。`r_perf` 怎么算没写。子 agent 没有单独的奖励。

## 2. 裁判逐步打分

- **MAPPA**（2601.23228）。coach LLM 给每个动作打 0–10 分，看到角色、输入、动作、工具输出；真值只给最后一个 agent 的最后一步。三个 agent 都训练（Qwen3-4B，各自权重），REINFORCE++。AIME 49.2→66.7（30 题），DSBench 成功率 50.0→66.7（24 例）。没有用反事实、Shapley 或人工标注核对 coach 的分数；报告了 agent 迎合 coach 偏好回归任务的迹象。
- **MAPoRL**（2502.18439，ACL 2025）。verifier 给每轮回答打分；奖励 = 本轮分 + 之后各轮各 agent 分数的平均（按影响记功）。
- **LCA**（2502.03723）、**LLM-MCA**（2502.16863）：LLM 把团队奖励拆给各 agent，传统 MARL 环境。只看了摘要。
- 单 agent 的评分细则 RL：**Rubrics as Rewards**（2507.17746，ICLR 2026）；评分细则 RL 的迎合问题 2606.04923、Rubric Dropout 2608.11669。只看了检索摘要。

## 3. 真删掉重跑

- **SHARP**（2602.08335）。`credit = R_acc(τ) − R_acc(τ∖m)`，把 agent m 屏蔽后重跑，留一法近似 Shapley。planner + workers 固定层级，共享一个策略，Qwen3-8B。五个 benchmark 平均 32.56，对 MATPO 30.81、单 agent GRPO 27.89。† 每批训练时间约 684 s → 1345 s。
- **C3**（2603.06859，The Trace Is the State）。换掉一条消息后续跑；见 H 文件。只做到 2 个 agent 的链。

## 4. 评分细则 + Shapley（只做分析）

- **Semantic Cooperative Games**（2607.18255）。裁判按评分细则逐项打分，定义价值函数 `v(z) = Σ w_k r_k(z)`，再解析地算 Shapley，不重跑。3–4 个 agent。† 与蒙特卡洛基准的 Kendall τ_b：该方法 0.814，整体裁判 0.479，留一法 0.575；三次裁判投票中 5.34% 的细则项出现 2:1 分歧。不用于 RL。

## 5. 裁判打分准不准

- **Agents that Matter**（2605.27621，华盛顿大学）。用裁判估计「去掉某些 agent 后的效用」，对比真重跑。PlanCraft、GPT-5-mini，R² / Spearman：独立 0.38 / 0.47；去中心 0.78 / 0.72；中心化 −15.61 / 0.74；混合 −2.16 / −0.08。4–5 个 worker，四个 benchmark。只做分析。
- **Who&When**（2505.00212，ICML 2025）。事后找责任 agent：最好的方法 53.5%；找出错的那一步：14.2%。

## 还空着的

- 没查到：用反事实重跑校准裁判，再拿校准后的分数做 RL 奖励。
- 没查到：自由通信（黑板式）的 swarm 里给每条消息记功并训练所有 agent。SHARP 是固定层级，C3 是 2 个 agent。
- 我上一轮说的「检验裁判准不准」前半已被 2605.27621 做了（分析层面）。
