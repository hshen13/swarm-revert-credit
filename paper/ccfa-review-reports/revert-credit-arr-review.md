# Revert Credit — ARR 审稿报告（CCFA paper-reviewer）

Template: ccfa-review-1 · Mode: full（科学 + 写作）· Detail: detailed · Rubric: generic-7（另附 ARR Overall 对照）· Source version: `paper_swarm/main_draft_v3.pdf`，2026-12-02 CCFA 重写版（Overleaf 6b1016e6…，14 页）· Contribution type: 方法 + 分析（含命题与封存预言）

## 1. 评审信息与范围 / Review Information

- **稿件**：Revert Credit: Reinforcement Learning for a Language-Model Swarm on One GPU（ARR 长文，review 模式，匿名）。
- **读过的材料**：全部正文与附录 A–C 的 LaTeX 源和编译后的 PDF；`data/` 里的配对 bootstrap 与持有者比例输出；服务器报告 `TRAIN_A13_REPORT.md`、`BASELINES_REPORT.md`（只用于核对稿中数字）；本项目新颖性初筛 `lit/O_cone_credit_quickscreen.md`。
- **没有的材料**：7 个基线和单 agent GRPO 的结果（稿中为「—」）；同一时段重测的耗时；测试集结果；Figure 1。缺的这些结果只算范围限制，不算缺陷；但凡是依赖它们的论断，下面都按缺证据处理。
- **执行方式**：主审由我（Claude）完成。另起一个不看主审结论的独立审稿代理（同为 Claude，非 GPT-6，也非真人审稿人），结果合并进第 11 节。
- **利益说明**：主审者就是这份稿子的执笔者，判断可能偏宽，这也是另起独立审稿的原因。

## 2. 总体结论与关键理由 / Expected Review Outcome

**结论：偏拒（generic 4/10；按 ARR 约 2–2.5 分）。置信度 4/5。**主审初评 5/10，独立审稿 3/10；合并核实后的结论如上，理由见第 11 节。

- **决定性的新发现（[C014]，critical）**：
  - EM 的增益主要来自第 1 波就把最后一跳贴出，不来自接力。
  - 按表 1 和 P(L₁) 计数：最后一跳上黑板从 11 题增到 31 题，其中第 1 波直接贴出 8 → 25（+17），接力补上的只有 3 → 6（+3）。
  - 稿子的主叙述（「修好了接力」「接力是读黑板能改变的那部分」）与增益的来源不符。

- **正面价值**：
  - 把「单卡并发 swarm」里 RL 失效的原因说成两条可检验的机制：中心化结果功劳的信噪比塌缩，以及训练回报与路由接受规则的混同。
  - 给出相应的记功规则。
  - 所有预言都在训练前封存，附录逐条列出过与不过。这种做法在这个方向很少见，可信度高。
- **决定性问题**：
  - **新颖性（[C001]）**：最接近的 MAS-Gate 没有引用和比较。它已经用「有/无某节点时参考答案的对数似然之差、一次前向、不重跑」给节点记功。
  - **归因（[C002]）**：增益来自空基线（撤回）还是来自稠密打分（s_sync 是概率，而基线用的是 0/1 EM），没有拆开；命题 2 的对比恰好把两者绑在一起。
  - **证据规模和完整性（[C003]、[C004]）**：
    - 主结论建立在 50 道开发题、1 个模型、3 个已完成的基线上。
    - 对 CCPO、SHARP 的 EM 差异不显著。
    - 「修好接力」只在「被唤醒持有者写精确片段」这一项上显著，接力填充率对 CCPO 的差异不显著。
  - **对比公平性（[C005]）**：「达到单 agent 精度、延迟只是零头」拿训练过的 swarm 比没训练的单 agent；单 agent GRPO 还没有结果。

## 3. 预审与投稿适配 / Desk Rejection Assessment

| 项目 | 结果 | 依据 |
| --- | --- | --- |
| 领域适配（ACL/ARR，LLM 多 agent 训练） | pass | 任务是多跳问答，方法是 LLM agent 的 RL |
| 匿名 | pass | 作者栏为 Anonymous；正文无自引身份信息 |
| 正文页数 ≤ 8 | pass | Limitations 从第 8 页开始 |
| Limitations 节 | pass | 在结论之后、参考文献之前 |
| 可评审性 | concern | Figure 1 仍是占位框；表 1 有 8 行为「—」。不构成拒稿理由，但审稿人会按缺证据处理 |
| Responsible NLP 清单、AI 写作声明 | not assessed | 是独立表单，不在稿件内 |

## 4. 论文摘要与贡献拆解 / Summary And Contributions

- **问题**：16 个读者加 1 个回答者共用一份 LoRA 放在一张 GPU 上，通过黑板和按值唤醒的路由做多跳接力。用已发表的多 agent RL 方法训练后，准确率几乎不动，接力也很少成功。
- **分析（第 3 节）**：
  - 命题 1：撤回一张卡及其因果锥，用得到的黑板得分当基线。在「封闭读取」假设下无偏。
  - 命题 2：以 0/1 结果为基础的中心化功劳，信噪比上界随 p→1 消失；撤回记功配确定性打分时，信噪比随 p 上升。
  - 命题 3：两类消费者（回答者、路由）共用一个策略时，softmax 策略梯度会偏向采样更多、对回答者同样好的整句。
- **方法（第 4 节）**：
  - 读者的功劳 = s_sync(B) − s_sync(B∖C(m))。
  - s_sync = 只对「原样出现在卡上的别名」求回答者的 teacher-forced 概率之和。
  - 回答者的功劳 = 1[答案是黑板上的别名] − s_sync(B)。
- **实验发现**：
  - 等优化步数下，EM 从 17 升到 25/50。
  - 被唤醒持有者写精确片段 9/20，基线 ≤ 2/18。
  - 封存预言 36 条中了 25 条。
  - 固定批次实验：同步打分把「精确对整句」的方向从 −0.59 翻成 +0.22。
- **主要贡献**：方法是 s_sync 加锥撤回；分析（命题 + 预言）是同等分量的支撑贡献。

## 5. 主要优势 / Strengths

1. **机制讲得具体，而且可测。** 第 2 节的 EM 恒等式（式 1）把目标拆成 P(L) 和 q_L。表 1 的接力列把「为什么准确率没涨」落到可数的行为上：被唤醒持有者写整句，而不是写精确片段。
2. **封存预言、如实报告。** 附录 B 表 3 和表 4 列出全部封存预言，包括没中的（共 11 条），并说明哪条定律因此作废（B 组、K-c）。这在 RL 方法论文里少见，增加了可信度。
3. **有受控的机制检验。** 第 6 节「Synchronizing the score」在固定批次、固定步数下，只换打分规则（宽松打分 −0.59，s_sync +0.22，MAGRPO −0.01），干净地检验了命题 3 的方向预言。
4. **对比协议统一。** 第 5 节和附录 C 让所有方法从同一个 base 出发，用同样的任务、rollout、损失和优化步数，并解释了为什么固定步数（按原论文每批 1 步时，5 个方法里有 4 个停在 base 附近）。
5. **局限写得具体。** Limitations 节写明了实测的封闭读取违背率（22.7%），以及 s_sync 让「黑板上没有答案时」失分的代价。第 6 节也给出了对应数据：q_¬L 从 6/39 降到 0/19。

## 6. 主要问题与严重程度 / Major Concerns

### C014: EM 增益主要来自第 1 波贴出最后一跳，不来自接力
Type / 类型: confirmed_flaw
Severity / 严重程度: critical
Location / 位置: 摘要倒数第二句；引言第 5 段；第 2 节末句「the relay is the part of Pr(L) that reading the board can change」；第 6 节首段；结论
Evidence / 证据: 最后一跳上黑板的题数 = 第 1 波就贴出的题数 + 接力补上的题数（接力填充率 ρ 的分母，正是第 1 波后还缺最后一跳的题数）。按服务器报告的 P(L₁) 和表 1 核对：

| 方法 | 第 1 波贴出 | 接力补上 | 合计 |
| --- | --- | --- | --- |
| 未训练 | 8 | 3 | 11 |
| MAGRPO | 14 | 2 | 16 |
| CCPO | 16 | 5 | 21 |
| SHARP | 17 | 3 | 20 |
| 本方法 | 25 | 6 | 31 |

对未训练的增加中，第 1 波占 +17，接力只占 +3；对 CCPO，第 1 波 +9，接力 +1。
Countercheck / 反证复核:
- 正文第 6 节写了「P(L) 从 0.22 升到 0.62」，但没有拆开两部分。
- 附录 B 的 F1 预言用到了 P(L₁)，说明作者手里有这组数，正文却没给。
- 「被唤醒持有者写精确片段」9/20 对 2/18 是真实的行为变化，但它只换来接力 +1 到 +3 题。
- 问题成立，由独立审稿提出，我用原始计数复核过。
Judgment / 判断:
- 方法确实提高了 EM（对未训练和 MAGRPO 都显著），但起作用的主要是「最后一跳的持有者在第 1 波写出原样的答案别名」。这正是 s_sync 直接奖励的行为，接力的作用很小。
- 摘要、引言和结论围绕「接力」展开的叙述必须改写，否则会被判论断与证据不符。
Criterion / 维度: Evidence, Soundness, Clarity
Resolution / 解决或改判条件:
- 正文给出每个方法的 P(L₁) 和接力补上的题数，并附配对区间。
- 主论断改成实际变化的东西：第 1 波原样别名的贴出率，以及被唤醒持有者写精确片段的比例。
- 「接力」降为次要发现。或者在 3–4 跳题上专门证明接力的增益。
Status / 状态: unresolved

### C001: 最接近的已有工作未引用、未比较
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 第 7 节 Related Work；引言第 4 段「Revert credit needs no replay…」；贡献第 2 条
Evidence / 证据:
- MAS-Gate（Lin et al., arXiv 2610.17613）把执行过程建成 DAG，节点效用 = 带与不带该节点输出时参考答案对数似然之差，一次前向、不重跑，用来训练编排者。这和 s(B) − s(B∖{m}) 几乎同形。
- Ben-Gal & Tong（2604.22785）用路由器概率定义删除贡献，并分析基线与噪声。
- Le et al.（2601.21523）用依赖图限定每个 agent 应加哪些奖励。
- LTS（2609.30734）给「跳过」做反事实记功。
- 单 agent 方向上，用冻结模型对参考答案的似然当奖励已有多篇（CIGAsk 2609.24290、IGPO 2510.14967 等，见项目文献台账）。
- 以上均来自本项目初筛（`lit/O_cone_credit_quickscreen.md`，经 arXiv OAI-PMH 核对过编号），稿中一篇都没有引用。
- 独立审稿另外打开核对了以下几篇（其中三篇已在 references.bib 里，但正文没引用）：
  - IGPO（2510.14967）：每轮回报 = 策略给正确答案的概率的增量。
  - CoSIR（2610.17893，bib 里有）：消息回报 = 团队对正确选项惊讶度的下降。
  - Wrong but Useful（2608.14375，bib 里有）：消息价值 = 拿掉该消息时，固定整合者答对概率的变化。
  - PCCC-RL（2606.05263，bib 里有）：对取证决策做反事实重放记功，而且也在 MuSiQue/HotpotQA 上训练。
  - RLPR（2506.18254，只看了检索结果）：参考答案概率当 RL 回报。
- 其中「拿掉消息时答对概率的变化」（Wrong but Useful）和本文的撤回记功最接近。
Countercheck / 反证复核: 第 7 节讨论了 C3、CCPO、SHARP、COSAC、Wolpert & Tumer、COMA，但没有这几篇。差异确实存在：本文整锥删除；s_sync 只认原样别名；有无偏条件；读者和回答者同时训练。但稿中没有写出这些差异。问题成立。
Judgment / 判断: 审稿人很可能认为「似然差记功」已经有人做过，贡献就缩成「锥 + 同步打分」。不说清差异，新颖性会被判低。
Criterion / 维度: Novelty
Resolution / 解决或改判条件:
- 在相关工作里单独一段比较 MAS-Gate，最好加一个实验臂：只删节点本身（不删锥）、打分用参考答案似然（不同步）。
- 补引 Ben-Gal & Tong、Le et al.、LTS 和「似然当奖励」这一支。
- 贡献句改成「锥撤回 + 与路由同步的打分」的组合，并说明这个组合带来了什么。
Status / 状态: unresolved

### C002: 增益来自空基线还是稠密打分，没有拆开
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 第 3.2 节命题 2 与其后一段；第 6 节「Centered outcome credit is zero for many tasks」；表 2
Evidence / 证据:
- 命题 2 比较的是两种估计：(i) 采样 0/1 结果减策略基线；(ii) 撤回记功配确定性打分。
- (ii) 的信噪比优势有两个来源，稿子只把它归因于撤回：一是空基线；二是「对同一块黑板重打分、没有 Bernoulli 噪声」，这来自 s_sync 是概率。
- 已完成的基线（MAGRPO、CCPO、SHARP）全部用 EM。没有「策略基线 + 稠密打分」（例如组内中心化的 s_sync），也没有「撤回 + 采样 EM」。
- 固定批次实验 B3 只换了打分规则，没换基线结构。
Countercheck / 反证复核: 表 2 的「常数任务」和「正号轮数」说明 EM 组中心化下大量功劳为 0。但这同时符合「换成稠密打分就好」和「换成空基线就好」两种解释。CCPO 也是删除式反事实，但用 EM 并且中心化，所以也分不开。问题成立。
Judgment / 判断:
- 核心卖点「空基线 vs 策略基线」没有被隔离出来。
- 第 6 节「Figure 2 shows the consequence that Proposition 2 predicts」只能说明结果与命题相容。
Criterion / 维度: Soundness, Evidence
Resolution / 解决或改判条件:
- 加等步数消融：
  - (a) MAGRPO 或组中心化配 s_sync 回报；
  - (b) 撤回记功配 0/1 EM；
  - (c) 只按「卡值是否为原样别名」给每张卡 +1（不用锥、不用回答者概率），这是 [C014] 那个机制最简单的解释；
  - (d) MAGRPO 加 DAPO 式动态采样，或每题 8/16 次 rollout。文中引用 DAPO 作为常数组问题的已知解法，但没有跑。
- 或者至少在固定批次上量两种估计的实际信噪比（每类行为功劳之和的均值除以标准差），直接检验命题 2。
- 命题 2 要改成两边用同一个回报（例如中心化 s_sync 对撤回 s_sync），否则是在比较两个不同目标的梯度（独立审稿指出，成立）。
Status / 状态: unresolved

### C003: 「只有本方法修好了接力」只部分成立
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 摘要倒数第二句；第 6 节首段标题「Revert credit is the only rule among those compared that makes the relay work」；结论第 4 句
Evidence / 证据: 用表 1 的计数做双侧 Fisher 精确检验（未配对，我的复算）：

| 指标 | 本方法 | 对比方 | p 值 |
| --- | --- | --- | --- |
| 被唤醒持有者写精确片段 | 9/20 | CCPO 2/18 | 0.03 |
| 被唤醒持有者写精确片段 | 9/20 | MAGRPO 0/18 | 0.001 |
| 接力填充率 | 6/25 | CCPO 5/34 | 0.50 |
| 接力填充率 | 6/25 | MAGRPO 2/36 | 0.054 |
| 接力填充率 | 6/25 | 未训练 3/42 | 0.069 |
| 最后一跳上黑板 | 31/50 | CCPO 21/50 | 0.07 |

对 CCPO 的 EM 差 +0.12 [−0.04, +0.28]，对 SHARP 的 EM 差 +0.10 [−0.04, +0.24]。
Countercheck / 反证复核: 稿中已经写了「50 questions cannot separate」EM，并把论证交给接力指标。但接力填充率本身对 CCPO 也分不开，真正显著的只有「写精确片段」这一项。问题收窄后仍然成立。
Judgment / 判断:
- 「修好接力」这个说法比证据强。
- 有证据支持的是：本方法改变了被唤醒持有者写什么（精确片段而不是整句），这个差异显著；接力完成率和准确率只有方向一致的趋势。
Criterion / 维度: Evidence
Resolution / 解决或改判条件:
- 把论断改成被支持的那一项，或者扩大评测：用 100–200 道开发题或测试集，并加随机种子。
- 表 1 加上对本方法的配对区间，以及计数指标的检验。
Status / 状态: unresolved

### C004: 证据规模与完整性
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 第 5 节「Data and model」；表 1（8 行为「—」）；贡献第 3 条
Evidence / 证据:
- 全部结果来自 1 个底座（Qwen3.5-9B）、1 个任务族（MuSiQue）、50 道题、单一种子。
- 10 个已复现基线只有 3 个有结果；单 agent GRPO 没有结果。
- 摘要说「among those compared」，范围限定是对的。但贡献第 3 条「reimplement ten…」配上只有 3 个结果，审稿人会按缺证据处理。
Countercheck / 反证复核: 范围限定措辞已经存在（摘要、第 6 节）；Limitations 也写了单模型、单任务、50 题。所以问题是证据量，不是论断越界。
Judgment / 判断: 以现在的证据，ACL 主会对「方法普遍更好」的要求很难满足。补齐基线、第二个底座或任务、更多题目，是改判的主要条件。
Criterion / 维度: Evidence, Significance
Resolution / 解决或改判条件:
- 完成其余 7 个基线和 GRPO。
- 至少再加 1 个底座（例如 Gemma）或 1 个任务（数学）。
- 评测扩到 ≥ 150 题，或报告 3 个种子。
Status / 状态: unresolved

### C005: 「达到单 agent 精度、延迟只是零头」拿训练过的 swarm 比未训练的单 agent
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 摘要末句；引言第 5 段末；第 6 节最后一段；表 1 的「One agent」三行
Evidence / 证据:
- 单 agent 三行（直接答、默认思考、长思考）都没有训练。本方法的 swarm 经过 64 步 RL。
- 单 agent GRPO 那一行是「—」。
- 长思考只在 20/50 题上计时。
- 秒数来自不同会话，引擎运行越久越慢。稿中自己写了最多差 2.5 倍，所以只在差距超过 2.5 倍时比较。
Countercheck / 反证复核: 「6 倍和 49 倍」确实超过 2.5 倍，速度结论站得住。但精度对比不公平：等算力训练的单 agent 也可能涨（项目早期单 agent RL 在旧运行时上到过 25/50）。问题成立。
Judgment / 判断: 「同样的模型、同样多的训练」下，swarm 是否比单 agent 更准，目前没有证据。摘要末句会被审稿人挑出来。
Criterion / 维度: Evidence, Soundness
Resolution / 解决或改判条件:
- 补上单 agent GRPO（同样步数），把比较改成「训练后对训练后」。
- 在同一会话用新引擎重测所有计时（即已安排的 A68）。
- 摘要末句在单 agent GRPO 出结果前改成只讲延迟。
Status / 状态: unresolved

### C006: 无偏性的前提在运行时被违背，偏差有多大没有量
Type / 类型: clarification
Severity / 严重程度: major
Location / 位置: 第 3.1 节命题 1 与其后一段；第 4.1 节「A card written by a reader that two cards woke stays in both reverted boards」；第 6 节「Closed reads hold approximately…」
Evidence / 证据:
- 「封闭读取」至少有四处被违背（第三、四处由独立审稿指出，我对照运行时规则核实过）：
  - 拿掉一张卡后，它没唤醒的读者中有 22.7%（508/2,241）在下一波输出改变；
  - 被两张卡同时唤醒的读者会被告知两张卡的值，它的输出依赖 a_m，却留在撤回后的黑板里；
  - 回答者每波之后要读全部卡来决定答还是 MORE，所以后面还有没有波次、锥外的卡存不存在，都依赖 a_m；
  - 重复值检查：锥外读者后来贴出同一个值时会被拒，撤回后的黑板里没有补回这个值，结果高估了「先贴者」的功劳。
- 另外，PPO 每轮过两遍数据，第二遍起是离策略的，严格无偏只对第一步成立。
- 稿中称「unbiased when…」，正文第 3.1 节说「fails in one way」。实际至少四处，训练用估计量的偏差大小和方向都没有报告。
Countercheck / 反证复核: 噪声底检验（100/100 逐字一致）证明 22.7% 是真实读取，不是解码噪声，这使问题更确定而不是消解。Limitations 已经承认。问题成立，属于需要澄清。
Judgment / 判断: 「无偏」是有条件的说法，读者会问实际偏差是否改变功劳的符号。
Criterion / 维度: Soundness
Resolution / 解决或改判条件:
- 在一个子集上用真正的反事实重跑（删卡后、用同样的随机数重新生成下游）作对照，报告撤回记功与重跑记功的偏差、秩相关和符号一致率。
- 撤回时补回被去重拒掉的值。
- 正文把方法称为近似的差分回报，并列全四处违背。
Status / 状态: unresolved

### C015: s_sync 的实现没有加结束符，算的是前缀概率
Type / 类型: confirmed_flaw
Severity / 严重程度: minor
Location / 位置: 式 (ssync)（第 3.3 节）与第 4.2 节「teacher-forced after ANSWER:」；服务器代码 `swarm/ours_a21_response.py` 的 `sync_query` → `ours_a21.candidate`
Evidence / 证据:
- 训练用的 s_sync 对每个别名 teacher-force「ANSWER: alias」时，后面没有接 EOS。另一处代码（`ours_a20.alias_actions`）专门加了 EOS，并注释说是为了让前缀相同的别名成为互斥事件。
- 所以 s_sync 实际是「回答以该别名开头」的概率。若一个别名是另一个的前缀，概率会被重复计入，总和可能超过真实概率。
- 我用 `amend/claude_alias_prefix.py` 量了一下：128 道训练题里有 5 道存在这种别名对，例如 Havana / Havana cigars、Quincy / Quincy Jones、the United States / the United States of America。
- 这一点由独立审稿提出，我读代码核实。
Countercheck / 反证复核: 撤回记功是两个前缀概率之差，系统性偏移会大部分抵消；直接受影响的题只占 4%。
Judgment / 判断: 实现与文字定义不一致，影响有限，但必须修正并在文中写明。
Criterion / 维度: Soundness, Reproducibility
Resolution / 解决或改判条件: 补上 EOS 重算（或在文中如实定义为前缀概率），并报告重算后功劳的符号是否改变。
Status / 状态: unresolved

### C016: 固定批次的方向检验缺随机对照
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 第 6 节「Synchronizing the score turns sentences into exact spans」；附录 B 表 4（B1、B3）
Evidence / 证据:
- 同一固定批次上，随机符号的功劳（B1）也让「精确对整句」移动了 +0.17。
- s_sync 的 +0.22 [+0.06, +0.38] 和这个随机漂移分不开。
- 真正有区分度的是：宽松打分的 −0.59 显著低于随机漂移，MAGRPO 的 −0.01 也低于它。
- 由独立审稿提出，我对照附录 B 核实。
Countercheck / 反证复核: 全程训练里被唤醒持有者写整句的数（本方法 1/20，基线 5–9）支持「同步打分减少整句」。但正文把 +0.22 本身当作命题 3 的证据，这一点站不住。
Judgment / 判断: 有支持的是「宽松打分把方向推向整句」，即命题 3 的负半边；「s_sync 把方向推向精确片段」在固定批次上没有被证明。
Criterion / 维度: Evidence
Resolution / 解决或改判条件: 正文把 B3 和 B1、B4 对照着报告，并改成「相对随机漂移」的说法；或者用多个随机种子重复固定批次实验，给出区间。
Status / 状态: unresolved

### C007: 「理论预测了训练结果」的说法偏强
Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: 引言第 5 段；第 6 节第二段标题「The analysis predicted the training outcomes before the runs」；附录 B
Evidence / 证据:
- 本方法的 7 条注册预言是「把一批数据上测得的 8 步响应逐轮外推，再经式 1 算出」，属于唯象外推，不是由命题 1–3 推出来的。
- 区间较宽：EM 21–30，在 50 题上约等于配对区间的宽度。
- 全部训练结果类预言 36 条中了 25 条。另有一组「分心定律」8 条中了 4 条，这条定律正文里没有。
- 固定批次组中 B1、B2、B2′、B4、B5 失败，对应的「份额律」已被放弃。
- 「分心定律」那组（R1–R8）是在本方法第 4 轮评测之后、第 8 轮评测之前封存的。这与第 5 节和摘要说的「每次训练前封存」不符（独立审稿指出）。
- 正文「The remaining three concern the size of… credit」不准确：F5 是符号轮数，V2 是功劳占比，V8 是行为比例。
Countercheck / 反证复核: 附录 B 如实列出全部预言，第 6 节也说明了 11 条失败的分布。但标题和引言把它写成「分析预测了结果」，读者会理解成命题在定量上成立。问题收窄后成立。
Judgment / 判断: 有证据的是方向性预言（命题 3 的 B3、基线接力保持关闭），不是定量的训练轨迹。
Criterion / 维度: Evidence, Clarity
Resolution / 解决或改判条件:
- 把预言分成「由命题直接推出的方向预言」和「唯象外推的数值预言」两类，分别报告命中率。
- 把标题降到方向层面。
- 正文给每类一个与随机基准比较的命中率（例如区间宽度对应的随机命中率）。
Status / 状态: unresolved

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C008: 两种「精确片段比例」容易混
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 表 1 的「Woken: exact」；图 2 与表 2 的「Exact share」
Evidence / 证据: 表 1 统计的是评测时被唤醒的持有者（接力情形）；图 2 和表 2 统计的是训练 rollout 里第 1 波的持有者。两者都叫 exact，正文没有点明区别。
Countercheck / 反证复核: not needed（图注写了 wave-1，但正文第 6 节第三段说的是「holders」）。
Judgment / 判断: 读者可能把训练比例和评测比例混在一起比较。
Criterion / 维度: Clarity
Resolution / 解决或改判条件: 给两个量起不同的名字（例如 wake-time exact 与 wave-1 exact）。
Status / 状态: unresolved

### C009: 命题 2 只考虑「一类卡对空」两类
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 第 3.2 节
Evidence / 证据: 实际的输出类别有精确片段、整句、回声、其他值、NONE 五类。命题 2 只处理 c 对 ∅；整句和回声的 Q 不等于 Q_∅，推广方式没有说明。
Countercheck / 反证复核: 附录 A 的证明在两类设定下正确。问题限于适用范围。
Judgment / 判断: 结论方向不太可能改变，但需要一句话交代多类情形。
Criterion / 维度: Soundness, Clarity
Resolution / 解决或改判条件: 补一句多类推广（类对数几率梯度仍是 Cov(R, 1[c])，噪声项按类求和），或在附录给出。
Status / 状态: unresolved

### C010: 命题 3 用表格 softmax，训练用的是共享 LoRA
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 第 3.3 节；第 6 节耦合检验段
Evidence / 证据: 命题 3 假设表格 softmax；耦合检验（只给持有者功劳也能推动非持有者 +1.08）说明参数共享会把功劳传到别的决定上。这和表格模型的假设相反，稿中没有讨论两者的关系。
Countercheck / 反证复核: B3 的方向预言在 LoRA 上成立，说明结论能迁移，但机制不同。
Judgment / 判断: 需要一句话说明命题 3 只给方向，不给大小。
Criterion / 维度: Soundness
Resolution / 解决或改判条件:
- 在命题 3 后加适用范围说明，并引用耦合检验。
- 独立审稿补充了一点（成立）：在 25 道两跳题里，被唤醒的持有者一定是最后一跳。所以单看最后一跳时，「偏向整句」只是 softmax 偏爱概率较大动作的普通效应，用不到混同。混同的关键在于这种偏好是否溢出到中间跳，而这一点没有单独测过。
- 应在 3–4 跳题上把持有者统计按「中间跳 / 最后一跳」分开报告。
Status / 状态: unresolved

### C011: 表 1 缺对本方法的配对区间
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 表 1；第 6 节首段
Evidence / 证据: 表中只给了相对未训练 swarm 的 ΔEM；正文引用的「对 CCPO +0.12 [−0.04, +0.28]」「对 SHARP +0.10 [−0.04, +0.24]」不在表里。
Countercheck / 反证复核: not needed。
Judgment / 判断: 读者要在正文里找数字。
Criterion / 维度: Clarity
Resolution / 解决或改判条件: 加一列「ΔEM vs ours」或写进表注。
Status / 状态: unresolved

### C012: SHARP 对比用的是第 4 轮，本方法是第 8 轮
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 表 1 的 SHARP 行与脚注
Evidence / 证据: SHARP 跑到 4 GPU 小时上限时只完成 6 轮，最后一次评测在第 4 轮。等算力上限对它是公平的，但「等步数」并不成立。
Countercheck / 反证复核: 脚注已经说明。
Judgment / 判断: 可能有审稿人认为 SHARP 被截断了。
Criterion / 维度: Evidence
Resolution / 解决或改判条件: 同时报告本方法第 4 轮（EM 0.44），或者给 SHARP 补跑到第 8 轮。
Status / 状态: unresolved

### C013: Figure 1 是占位框
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 第 2 节开头
Evidence / 证据: 只有框和图注。
Countercheck / 反证复核: not needed。
Judgment / 判断: 运行时（读者、路由、锥、撤回）全靠文字描述，读者负担重。
Criterion / 维度: Clarity
Resolution / 解决或改判条件: 补框架图，最好画一个真实的两跳例子。
Status / 状态: unresolved

### C017: 次要表述与定义问题（合并记录）
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 见下
Evidence / 证据:
- 第 3.3 节「s_sync ≤ EM」比的是一个概率和一个 0/1 结果，应写成期望下的 J_sync ≤ J。
- 「sentence」（表 1）与「a longer value containing it」（第 2、5 节）指的是同一类，名字不统一。
- 「s / question」没有定义：是单题延迟，还是总时间除以题数？题与题之间有没有并批？
- 总 token 数（含 16 个读者 × 最多 4 波的预填充）没有报告，只报了 133 个生成 token。
- 正文没有定义 L₁；「distraction law」「linear credit-share law」只出现在附录。
- 缺复现细节：评测时的解码温度、20 段证据怎样分给 16 个读者（两跳会不会落在同一读者手里）、别名的归一化规则。
- 图 2 中本方法第 8 轮回落到 0.34，只用一句「the eighth batch is harder」解释。所有方法在这一批都低，这个解释可以成立，但最好给出该批的题目难度证据。
Countercheck / 反证复核: not needed（都是局部表述问题）。
Judgment / 判断: 都不影响结论，但审稿人会逐条问。
Criterion / 维度: Clarity, Reproducibility
Resolution / 解决或改判条件: 逐条补定义，并在附录补齐提示词与解码设置。
Status / 状态: unresolved

### C018: 「单卡」的框定和问题的来源
Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: 标题；贡献第 1 条；第 2 节
Evidence / 证据:
- 分析本身不依赖「一张 GPU」，正文也没有系统层面的测量（吞吐、显存、缓存命中）。
- 混同问题的成因之一是路由只认精确子串。卡里本来就带着原句，换一个更宽松的路由（按卡内实体唤醒）或约束解码，可能不需要 s_sync 就能消掉混同（独立审稿指出）。
Countercheck / 反证复核: 路由规则是运行时的一部分，作者可以把它当作给定条件；但审稿人会问为什么不改路由。
Judgment / 判断: 意义部分的说服力受影响。
Criterion / 维度: Significance
Resolution / 解决或改判条件: 或者补单卡系统测量，或者把框定改成「共享策略的并发 swarm」；并说明为什么选择改记功而不改路由，或者补一个宽松路由的对照。
Status / 状态: unresolved

## 8. 新颖性与相关工作 / Novelty And Positioning

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| MAS-Gate, 2610.17613（searched，读过 HTML 正文） | DAG 节点效用 = 有/无节点时参考答案对数似然之差；一次前向、不重跑；用于训练编排者 | 重合：似然差、免重跑。差异：本文删整个因果锥，打分只认原样别名（s_sync），给出无偏条件，并训练全部读者和回答者 | [C001] |
| C3, 2603.06859（searched） | 在共享轨迹上从某条消息分叉续跑，给出精确的反事实功劳 | 重合：反事实记功。差异：本文不重跑，靠路由确定锥 | 稿中已讨论 |
| CCPO 2603.21563、SHARP 2602.08335（searched，已复现为基线） | 删 agent 重跑、Shapley 式组合 | 重合：删除式反事实。差异：它们用 EM 并组内中心化；本文用空基线和稠密打分 | [C002] |
| Ben-Gal & Tong, 2604.22785（searched） | 用路由器概率定义删除贡献；基线不变性与噪声分解 | 与命题 2 的噪声分析部分重合 | [C001] |
| Le et al., 2601.21523（searched） | 依赖图决定每个 agent 要加哪些奖励，图越稀疏样本复杂度越好 | 与「锥 = 依赖」思路相近；差异：本文的图来自运行时读规则，不来自环境 | [C001] |
| Wolpert & Tumer 2001；COMA 1705.08926（cited） | 钳到空动作的差分回报；按策略边缘化的基线 | 稿中已明确：本文是空基线一族 | 无 |
| 用似然当奖励的单 agent 工作（IGPO 2510.14967，独立审稿打开核对；RLPR 2506.18254，只看了检索结果；CIGAsk 2609.24290，来自项目台账） | 策略或冻结模型对参考答案的概率或其增量当回报 | 与 s_sync 的打分形式相近；差异：多 agent、只认原样别名 | [C001] |
| Wrong but Useful, 2608.14375（独立审稿打开核对；bib 里有，正文没引） | 消息价值 = 拿掉该消息时，固定整合者答对概率的变化 | 与撤回记功最接近；差异：本文删整个锥、只认原样别名，并且用于 RL 训练 | [C001] |
| CoSIR, 2610.17893（独立审稿打开核对；bib 里有，正文没引） | 消息回报 = 团队对正确选项惊讶度的下降 | 同属「用对正确答案的概率给消息记功」；差异同上 | [C001] |
| PCCC-RL, 2606.05263（独立审稿打开核对；bib 里有，正文没引） | 对取证决策做校准的反事实重放记功，数据集也是 MuSiQue/HotpotQA | 同一数据集上的反事实记功；差异：本文不重放、多 agent | [C001] |

结论：初筛判定为「部分有人做过」。站得住的新部分是：锥撤回在「读取封闭 + 按内容唤醒」条件下的精确性，与路由同步的打分（训练回报和运行规则用同一条接受规则），以及两条机制分析加封存预言。稿子需要把这三点明确写成贡献边界。

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| 命题 1：封闭读取下撤回记功无偏（§3.1，附录 A） | 证明正确：B∖C(i) 与 a_i 独立，所以基线项期望为 0 | 在假设下成立；运行时违背 22.7%，偏差未量 | [C006] |
| 命题 2：中心化结果功劳的信噪比塌缩（§3.2） | 两类设定下推导正确（我复核了方差下界和 (ii) 的闭式） | 推导对；但「撤回」和「稠密打分」两个因素绑在一起 | [C002]、[C009] |
| 命题 3：混同导致整句漂移（§3.3） | 表格 softmax 下梯度流推导正确；B3 在 LoRA 上验证了方向 | 方向得到支持；大小没有 | [C010] |
| 「只有本方法修好接力」（摘要、§6、结论） | 表 1 计数、我的 Fisher 复算、P(L₁) 拆分 | 只有「写精确片段」显著；填充率和 EM 不显著；增益主要来自第 1 波 | [C003]、[C014] |
| s_sync 的定义（§3.3、§4.2）与实现 | 服务器代码 | 实现没有加 EOS，算的是前缀概率；5/128 题有重复计数 | [C015] |
| 同步打分把方向推向精确片段（§6） | 附录 B 的 B1、B3 | 和随机漂移（+0.17）分不开；只有宽松打分推向整句（−0.59）这一半成立 | [C016] |
| 「达到单 agent 精度，延迟只是零头」（摘要、§6） | 表 1 单 agent 三行；计时条件 | 延迟成立；精度对比不公平（训练过对没训练） | [C005] |
| 「分析在训练前预测了结果」（引言、§6） | 附录 B 表 3、表 4 | 方向预言成立；数值预言是外推，命中 25/36 | [C007] |
| 黄金标注不进训练（§4、§5） | 方法节和代码设定：s_sync 只用答案别名，跳标注只用于测量 | 成立，没有泄漏 | 无 |

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

- **决定性的对比**：等优化步数（每轮 8 步、8 轮）、同一组任务和种子、同一损失（PPO 截断 0.2、AdamW 2e-5、LoRA r16）。这对主张是合适的。
- **缺口**：
  - 基线的超参都沿用本方法的学习率，没有各自调过；论文协议里说明了，但审稿人会问。
  - 本方法每张贴出的卡多花一次预填充，C3 要续跑。等步数不等于等算力，应报告每种方法的 GPU 秒（服务器报告里有，正文没写）。
  - 统计：50 题的配对 bootstrap 合适；计数指标缺检验（[C003]）；只有单一种子（[C004]）。
- **可复核性**：
  - 推理部分：运行时规则（读者上限 32 token、回答者 16 token、最多 4 波、唤醒规则、重复值检查）都写清了。
  - 训练部分：超参齐全；附录 C 写明了基线怎样映射到 swarm。
  - 代码和数据发布：稿中没有说明（ARR 可以匿名链接）。
- **证明**：附录 A 三个证明简短、正确。命题 1 的证明依赖「锥外读者是否被唤醒与 a_i 无关」，这一点在「两张卡同时唤醒」时不成立，见 [C006]。

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

**实际做了什么。**
- 主审由执笔者本人完成，初评 5/10。
- 另起一个全新上下文的 Claude 代理做独立审稿。它只拿到论文源文件和审稿要求，看不到主审结论；也不是 GPT-6，不是真人审稿人。
- 独立审稿读了全部 LaTeX 和附录，查文献时打开了 6 篇 arXiv，给出 3/10，置信度 4/5。
- 两份结论都按「先找最强反证」逐条核过才合并进来。

**独立审稿提出、经核实后采纳的：**
- [C014] 增益主要来自第 1 波。我用 P(L₁) 原始计数复核，成立，定为 critical。
- [C002] 补充：两个消融（逐卡别名匹配回报，DAPO 式动态采样），以及命题 2 两边不是同一回报。
- [C006] 补充：两处新的封闭读取违背（回答者的停止决定、去重），外加 PPO 多遍的离策略问题。
- [C015] s_sync 没加 EOS。我读服务器代码核实，并量出 5/128 题受影响。
- [C016] B3 和随机漂移分不开。对照附录 B 核实。
- [C007] 补充：R 组是在第 4 轮评测之后封存的；「size of credit」的说法不准。
- [C001] 补充：IGPO、CoSIR、Wrong but Useful、PCCC-RL、RLPR。
- [C010]、[C017]、[C018] 中标明「独立审稿指出」的条目。

**核实后撤回的：**
- 「本方法对未训练和对 MAGRPO 的配对区间完全相同 [+0.02, +0.30]，只可能是 MAGRPO 答对的恰好就是那 17 题」。核对胜负数：对未训练是 12 胜 4 负，对 MAGRPO 是 11 胜 3 负，两个向量不同。均值都是 +0.16，bootstrap 用同一随机种子，分位数又按 0.02 取整，于是碰巧相同。撤回。
- 「D-a 的 +0.10 和正文 0.77 → 0.88 对不上」。0.773 → 0.875 正是 +0.102，差别来自取整。撤回。

**按用户既定裁定不列入的：**
- 独立审稿还提到开发集与测试集的使用方式。按用户 2026-10-19 的裁定，这一点不作为缺点或待办列出。

| View | Decisive basis / concern IDs | Stance | What would change it |
| --- | --- | --- | --- |
| Best-supported assessment | 方法确实把 EM 从 0.34 提到 0.50，对未训练和 MAGRPO 显著；但增益主要来自第 1 波贴出原样别名 [C014]，与「修好接力」的叙述不符；没有消融说明增益来自撤回还是来自稠密的别名打分 [C002]；最接近的工作没引 [C001]；证据只有 50 题、单种子、3 个基线 [C004] | 偏拒（4/10） | 正文改成实际起作用的机制，并补 [C002] 的消融 |
| Strongest favorable reading | 便宜（每卡一次预填充、无 critic、无续跑）、可复现的记功规则，在等步数下显著胜过 MAGRPO；机制测量和封存预言在这个方向少见；被唤醒持有者写精确片段的变化显著 | 边界（5/10） | 依赖 [C002] 消融证明「撤回 + 同步」不只是稠密的别名奖励 |
| Strongest critical reading（独立审稿） | 增益可由「对原样别名给稠密奖励」解释，与撤回无关；命题 1–2 是标准的基线与方差论证；无偏性至少有四处被违背；预言的修辞分量大于证据分量；单 agent 对比不公平 | 拒（3/10） | [C014]、[C002]、[C004]、[C005] 都得到回应 |

**综合：**决定结论的是 [C014] 和 [C002]。方法有效这一点有证据，但「为什么有效」现在讲错了：真正起作用的很可能是「最后一跳持有者在第 1 波写原样别名」，而这正是 s_sync 直接奖励的行为。现稿 4/10。如果改写叙述并补 [C002] 的消融（尤其是逐卡别名匹配回报），撤回仍然明显更好时，可到 5–6；补齐基线、扩大评测后更高。

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
|:---|:---:|:---:|:---|:---|
| Novelty / 新颖性 | 2 | 4 | §7；初筛台账；独立审稿打开的 6 篇 | 「拿掉消息看答对概率变化」已有（Wrong but Useful、MAS-Gate），且 bib 里有的三篇没引 [C001]；写清锥 + 只认原样别名的差异，并加对照，可到 3 |
| Soundness / 正确性 | 2 | 4 | 附录 A；§3；服务器代码 | 命题 2 两边不是同一回报 [C002]；封闭读取至少四处违背且偏差未量 [C006]；s_sync 实现缺 EOS [C015]；补消融、重跑对照和 EOS 后可到 3 |
| Evidence / 证据 | 2 | 4 | 表 1、表 2、附录 B；Fisher 复算；P(L₁) 拆分 | 增益来源与论断不符 [C014]；只有 3 个基线、50 题、单种子 [C004]；接力只在一项上显著 [C003]；B3 缺随机对照 [C016]；单 agent 对比不公平 [C005] |
| Significance / 意义 | 3 | 3 | 引言；§6 速度段 | 单卡 swarm 的训练问题有价值，延迟优势成立；只有一个任务，问题部分源于路由设计 [C018] |
| Clarity / 清晰度 | 3 | 4 | 全文；附录 B | 结构清楚，但主叙述与增益来源不一致 [C014]；术语和定义有缺口 [C008]、[C017]；Figure 1 缺 [C013] |
| Reproducibility / 可复核性 | 3 | 4 | §4、§5、附录 C；服务器代码 | 超参齐全；s_sync 实现与定义不一致 [C015]；缺解码温度、分段规则、提示词、GPU 秒 [C017] |
| Ethics / Limitations / 伦理与局限 | 4 | 4 | Limitations | 局限具体；封闭读取违背只列了一处 [C006]；Responsible NLP 清单不在稿内（not assessed） |

**Overall:** 4（ARR 约 2–2.5） | **Scholarly Confidence:** 4

**Recommendation:** weak-reject

**Verdict:**
- 方法的增益是真实的：对未训练和 MAGRPO，EM 差显著。
- 但论文对增益原因的解释（修好接力、空基线的信噪比）没有被证据支持：增益主要来自第 1 波贴出原样别名，又缺少区分「撤回」和「稠密别名奖励」的消融。
- 改判的条件：
  - 正文改写成实际起作用的机制 [C014]；
  - 补 [C002] 的 (a)–(c) 消融；
  - 引用并比较 Wrong but Useful、MAS-Gate 等 [C001]；
  - 完成全部基线和单 agent GRPO [C004]、[C005]。

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | 消融显示逐卡别名匹配回报和中心化 s_sync 都明显不如撤回记功 | Soundness、Evidence、Novelty | 可能到 5–6 |
| Raise score | 正文按 [C014] 改写，主论断与 P(L₁) 拆分一致 | Clarity、Evidence | 可能到 5 |
| Raise score | 补齐基线和 GRPO 后仍领先，且评测扩大后 EM 差显著 | Evidence、Significance | 可能再升一档 |
| Lower score | 逐卡别名匹配回报与本方法持平 | Novelty、Soundness | 可能到 3 |
| No quick change | 第二个任务或底座、3 个以上种子 | Significance、Evidence | 投稿前未必来得及 |

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. 每个方法的 EM 增益里，有多少来自第 1 波就贴出最后一跳的题？请给配对计数。（[C014]）
2. 「逐卡别名匹配回报」和「组内中心化的 s_sync 回报」在等步数下效果如何？（[C002]，决定是撤回本身有用还是稠密别名奖励有用）
3. 和 MAS-Gate、Wrong but Useful 相比，整锥撤回和只认原样别名各带来多少差别？（[C001]）
4. 在一个子集上，撤回记功与真正重跑下游的反事实记功之间，偏差和符号一致率各是多少？去重拒掉的值和回答者的停止决定怎么处理？（[C006]）
5. 补上 EOS 后，s_sync 和各张卡的功劳符号有没有变化？（[C015]）
6. 单 agent GRPO 用同样步数训练后的 EM 是多少？（[C005]）
7. 固定批次实验用多个种子重复后，s_sync 与随机符号的差异是否显著？（[C016]）
8. 「s / question」是单题延迟还是吞吐？题与题之间有没有并批？评测的解码温度是多少？（[C017]）

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| [C014] | P0 / critical | 正文给出 P(L₁) 与接力补上的拆分；主论断改成第 1 波原样别名的贴出率和被唤醒持有者的写法；「接力」降为次要发现 | 现在的叙述与增益来源不符 | unresolved / v3 |
| [C002] | P0 / major | 等步数消融：中心化 s_sync、撤回 + EM、逐卡别名匹配回报、MAGRPO + 动态采样；命题 2 改成两边同一回报 | 决定「为什么有效」 | unresolved / v3 |
| [C001] | P0 / major | 相关工作单独比较 Wrong but Useful、MAS-Gate；补引 Ben-Gal & Tong、Le et al.、LTS、IGPO、CoSIR、PCCC-RL、RLPR；贡献句写清锥 + 只认原样别名 | 新颖性判断的关键 | unresolved / v3 |
| [C004] | P0 / major | 完成 7 个基线和 GRPO；扩大评测或加种子 | 证据量 | unresolved / v3（实验在跑） |
| [C015] | P1 / minor | s_sync 补 EOS，或如实定义为前缀概率；报告重算后符号变化 | 实现与定义一致 | unresolved / v3 |
| [C006] | P1 / major | 列全四处违背；子集上做撤回对重跑的偏差和符号一致率；撤回时补回去重拒掉的值 | 无偏性的实际程度 | unresolved / v3 |
| [C005] | P1 / major | 单 agent GRPO 出结果前，摘要末句只讲延迟；补 A68 同一时段计时 | 避免不公平对比 | unresolved / v3 |
| [C003]、[C016] | P1 / major | 「修好接力」改成被证据支持的说法；B3 与 B1、B4 对照报告，或多种子重复 | 论断与证据对齐 | unresolved / v3 |
| [C007] | P1 / major | 预言分成方向预言和外推数值预言；R 组的封存时间如实写；改正「size of credit」的说法 | 避免读者误解理论的定量能力 | unresolved / v3 |
| [C010] | P2 / minor | 3–4 跳题按中间跳和最后一跳分开报告持有者统计 | 检验混同是否溢出到中间跳 | unresolved / v3 |
| [C011]、[C012] | P2 / minor | 表 1 加「对本方法」的区间；报告本方法第 4 轮 | 对比口径一致 | unresolved / v3 |
| [C017]、[C018] | P2 / minor | 补定义与复现细节；说明为什么改记功而不改路由，或调整「单卡」框定 | 清晰度与意义 | unresolved / v3 |
| [C008]、[C009]、[C013] | P3 / minor | 两种 exact 分开命名；命题 2 补多类推广；补 Figure 1 | 清晰度 | unresolved / v3 |
