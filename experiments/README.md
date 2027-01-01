# Experiment sources

Use the [quick start](../README.md) for the current release. The [reproduction guide](../REPRODUCE.md) connects the source tree to the software attachment.

| Directory | Contents |
| --- | --- |
| [analysis](analysis/) | All Python and shell sources from the submitted software, preserving paths and file contents |
| [checks](checks/) | Finite graph tests, pooled statistical tests and a reply-set check for holders of the private evaluation records |
| [extend46](extend46/) | Later experimental code for erasure depth, alternate rewards, transfer, relay tasks and diagnostics |
| [cross35](cross35/) | Earlier development versions of the transfer and allocation experiments |

The later working scripts retain their original relative paths and environment requirements. They include pilots and checks outside the paper. Use the release runner for the reported numerical analyses. The archive below describes the earlier development snapshots.

---

## December 2026 development notes

2026-12-29 实验源码快照。早期论文仍在仓库的 `paper/` 目录。这里记录的是论文实验程序，包含正在运行的跨数据集扩展。代码入库不代表所有结果已经完成或通过独立复跑。

## 入口

| 实验 | 目录（相对仓库根目录） | 读代码的起点 |
| --- | --- | --- |
| MuSiQue 训练和答题 | [clean_qa_20261221](../server/rounds/clean_qa_20261221/) | `split/build.py`、`code/swarm/clean_train.py`、`train/verify_train.py`、`eval/run_eval.py`、`eval/score_eval.py` |
| 单模型、换板与干预对照 | [acl_interventions_20261224](../server/rounds/acl_interventions_20261224/) | `solo/`、`relay/`、`gate/`、`residual/`、`mechanism/` |
| 重复候选与双报告路由 | [coop_20261226](../server/rounds/coop_20261226/) | 分别见 `qa/PLAN.md` 与 `game/PLAN.md` |
| 白板记忆规则 | [memory_20261227](../server/rounds/memory_20261227/) | `PLAN.md` |
| 等卡数重放 | [replay34](../server/rounds/replay34/) | `selection.py`、`replay.py`、`analyze.py`、`crosscheck.py` |
| HotpotQA、2WikiMultiHopQA 冻结迁移 | [cross35](../server/rounds/cross35/) | `PLAN.md`、`public_inputs.py`、`run.py`、`follow.py`、`robust.py` |
| 两个数据集分别再训练 | [qa36](../server/rounds/cross35/qa36/) | `TRAIN.md`、`stratify.py`、`install.py`、`train.sh`、`evaluate.sh`、`compare.py` |
| Deal or No Deal 协作分配 | [本地构造和审计](cross35/team/) 与 [推理](../server/rounds/cross35/) | `team/build.py`、服务器 `allocation.py`、本地 `qa/score_team.py` |
| 论文统计及复核 | [analysis](analysis/) | 从匿名软件包中抽取的源码与依赖版本。包括 `posthoc/`、`matched/`、`interventions/` 等 |

各实验目录中的同名模块按运行时版本保留。请从相应轮次加载代码。服务器的 `cross35/` 和本机的 `experiments/cross35/` 目录结构不同，前者按推理和训练程序的工作目录组织，后者保留评分、统计和审计脚本的相对路径。S 表示 EWR（Erase whiteboard Agentic RL，表中标为 Ours），F-CS 表示 Card only，F-GS 表示 Group。域内实验的计划是两个数据集各三个方法、三个种子。

## 本地检查

在仓库根目录用 Python 3.10 或更高版本运行下列命令。统计测试需要 NumPy，使用合成样本，不请求模型服务。

```bash
python -B experiments/verify_sources.py
python -B experiments/cross35/qa/test_stats.py
python -B experiments/cross35/infer36/test_compare.py
python -B server/rounds/replay34/test_analysis.py
```

`SOURCES.sha256` 记录本次同步文件的内容摘要。服务器原始快照涉及 1,823 个路径，包括已在旧仓库中的 179 个文件。其余条目来自本地检查、实验计划、匿名软件包和仓库说明。请先核对文件，再运行会加载模型或写入结果的程序。

## 数据、环境与复跑边界

- 原始数据、样本级标签及预测、模型、适配器、训练轨迹、外部排队工具和凭据均未加入这次提交。匿名软件包中的数值记录也需另备，依赖它们的汇总程序无法仅用源码重建论文数值。原软件包 SHA-256 为 `4708880b79f09f31beaedce4c86110fe4fa25a9c878b8b88f19f8ace02c02d72`。
- 冻结迁移的两个索引只含选择位置、分组信息、统计与摘要。取得相同版本的验证集 Parquet 后，可用 `python -B server/rounds/cross35/public_inputs.py HOTPOT.parquet WIKI.parquet --dest OUT` 重建可见输入并核对摘要，需安装 PyArrow。分配任务使用的外部数据版本、许可和构造步骤见 [team/README.md](cross35/team/README.md)。
- GPU 脚本按原 Linux 机器的目录、共享显存任务调度、离线权重缓存和 Python 环境编写。需自行配置共享环境脚本 `env.sh`、调度器 `fetch_then_run.sh` 或对应本地入口，以及数据和先前运行的工件。域内训练由 `qa36/install.py` 在共享内存构建工作树，还需资格探测记录 `results/adapter_a42/qwen35_9b/summary.json` 和已核验的分割文件。
- 各轮次的独立 `*.sha256` 会检查代码和生成物，包含需要单独准备的数据文件。不要跳过这些检查。推理过程与本地评分按原来的文件边界分离，必须先固定预测，再加载评分标签。
