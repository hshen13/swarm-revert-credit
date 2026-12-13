# 多 LLM agent 的 RL 记功：2026-11-28 查新

查的问题：amendment 10a 的臂 C4（每张卡片的功劳 = 冻结 answerer 对标准答案的对数似然，有这张卡片减去没有这张卡片；跨波次按"没有 i 就写不出 j"的概率回传）有没有人做过。

核对方式：检索由后台 agent 做；下面 15 个 arXiv 号我用 arXiv API 逐个核过，标题、作者、日期都对得上。最接近的四篇（C3、Ben-Gal & Tong、COSAC、CCPO）我读了摘要，并对 HTML 全文做了关键词扫描（log-likelihood / teacher-forcing / ceiling 等），没有通读。写进论文之前这四篇要通读。

## 1. 多 agent LLM 的反事实 / 去一 / Shapley 记功（已有，2026 年很挤）

| 论文 | arXiv | 做法 | 与 C4 的差别 |
|---|---|---|---|
| CCPO, Counterfactual Credit Policy Optimization for Multi-Agent Collaboration（Li 等） | 2603.21563 | 去掉一个 agent 后重新采样，功劳 = 联合结果 − 反事实结果；Think–Solve 两个 agent；配 GRPO | 用采样出来的 0/1 结果，不用似然 |
| SHARP（Li 等） | 2602.08335 | 全局准确率奖励 + 每个 agent 的边际功劳 + 工具过程奖励；规划者–执行者 | 边际功劳基于答案是否匹配 |
| C3, The Trace Is the State（Chen 等） | 2603.06859 | 在一个决策点换一条消息，把后面重跑到终局；给了方差规律；训练 2 个 agent；只重新生成下游消息所以省 token | 终局奖励靠重跑采样；"共享前缀所以便宜"这一点它已经讲了 |
| Marginal-Contribution Policy Gradients under Filtered Feedback（Ben-Gal & Tong） | 2604.22785 | 路由器只部署一个输出时的贡献信号理论：保持梯度、噪声分三项；9 个 agent 预注册训练 | 奖励是终局结果；场景是"选一个"，不是分工串联 |
| COSAC（Deshmukh 等） | 2604.17693 | 岭回归把团队奖励分解到每个 agent，再用虚拟续写算反事实优势；把 aristocrat utility 推到顺序团队；K 到 16 的 bandit | 分解的是团队奖励；无似然 |
| Agents that Matter（Lu 等） | 2605.27621 | 把 agent 归因写成合作博弈，去一和 Shapley | 用于归因与裁剪，不训练 |
| Who Gets the Reward & Who Gets the Blame?（Yang 等） | 2511.10687 | 概念框架，Shapley 式消息级信号 | 无实验 |

## 2. 冻结模型对标准答案的对数似然当奖励（已有，都是单 agent 或检索器）

| 论文 | arXiv | 做法 |
|---|---|---|
| Atlas（Izacard 等）里的 LOOP 目标 | 2208.03299 | 去掉一篇文档后语言模型对答案的对数似然，用来蒸馏检索器 |
| CIGAsk（Li, Wu, Meng） | 2609.24290 | 冻结参考模型对标准答案的对数似然，有无用户回复之差，作为多轮 GRPO 里每轮的功劳；单 agent |
| IGPO（Wang 等） | 2510.14967 | 每轮奖励 = 策略自己对标准答案概率的增益 |
| CIGPO（Dou） | 2607.16244 | 同上，换成冻结参考模型；前后差，不是去一 |
| TreeHCA（Mukherjee 等） | 2610.12828 | 多轮单 agent 的事后记功 |
| CTRL-RAG（Tan 等） | 2603.04406 | 有无证据的似然差当奖励 |

## 3. 消息之间的因果 / 必要性记功（部分有）

- OPSD4MAS（Wang 等，2611.16206）：把后面的交流变成前面回答的 token 级功劳，对抽取出的事实做去一筛选，配 GRPO。打分用的是策略自己，不是冻结 answerer，也不是标准答案。
- 没找到用"必要性概率 1 − P(j | 没有 i)/P(j | 有 i)"做回传权重的。

## 4. 组合（没找到）

"多 agent 里每个 agent 的功劳 = 冻结 answerer 对标准答案的对数似然的去一差分"没有找到。综述 Reinforcement Learning for LLM-based Multi-Agent Systems through Orchestration Traces（Zhang，2605.02801）也说消息级的显式反事实记功很少。

## 结论

- C4 是两样已有东西的组合：差分奖励（第 1 组）和似然奖励（第 2 组）。单独哪一样都不能说新。
- 能说新的只有三点，而且都要先通读上面四篇再定：把被差分的量换成对数似然用在分工的团队上；"必须全对"的任务里只看团队结果（包括精确的成功概率变化）的记功有上限 odds(p^K)/odds(p)；按必要性概率跨波次回传。
- 这几篇也是要比的基线：CCPO、C3、COSAC 和它们用的 MAGRPO。CCPO 和 OPSD4MAS 有公开代码。
