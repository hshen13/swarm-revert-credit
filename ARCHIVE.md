# Historical snapshot · December 2026

Revert Credit: Reinforcement Learning for a Language-Model Swarm on One GPU（ARR 投稿）的历史备份。快照时间 2026-12-13。

## 2026-12-29 实验代码更新

[Do Agent Swarms Know How to Erase the Whiteboard? 的源码、检查命令和复跑依赖](experiments/README.md)

本次同步覆盖 MuSiQue 训练、单模型对照、白板重放、路由任务和正在进行的跨数据集实验。各轮实际运行的程序保留在 `server/rounds/`，本地分析与测试见 `experiments/`。下方目录说明和 `paper/` 中的论文仍对应 12 月 13 日的历史快照。

## 目录

| 目录 | 内容 | 来源 |
|---|---|---|
| `paper/` | 论文源文件（`main.tex`、`sections/`、`figs/`、`references.bib`）、编译稿 `main_draft_v3.pdf`、审稿意见、`STORY.md`、实验量对比，以及两份旧稿 `_old_20261127`、`_old_20261129` | 本地 `FastCodeGeass/paper_swarm` |
| `ideas/` | 推导 v1–v17（md 和 pdf）、机制笔记、评分设计、研究计划、codex 任务书与规则（`COMMON.md`、`CODEX_GOAL_phase1.md`）、修正案草稿、推导核验脚本、文献筛选笔记 | 本地 `FastCodeGeass` |
| `repro_similar/` | 相近论文复现的笔记和脚本 | 本地 `FastCodeGeass/repro_similar` |
| `server/` | 服务器工作区的代码（`code/`）、已登记修正案 A1–A35（`amend/`）、各份报告、`STATE.md`、`QUESTIONS.md`、`ANSWERS.md`、计划、队列脚本、每轮 codex 指令（`rounds/`） | 服务器 `/workspace/arr_swarm` |

## 不在这里的

- 实验结果、训练好的 LoRA 适配器和数据：在 Google Drive `ARR_experiments_20261016/arr_swarm_20261213/` 下，分 `arr_swarm_core.tar.zst` 和 `arr_swarm_adapters.tar.zst` 两个包，说明见同目录 `manifests/README.md`。
- 服务器上的 Python 环境：包列表在 Drive 的 `manifests/code_venv_packages.txt`。
- BrowseComp-Plus 原文只留在服务器上，两处备份都不含。
- 下载的第三方论文全文、渲染的页面图、缓存、超过 3 MB 的文件。

## 还原代码

```
cd server/code
uv venv .venv && uv pip install -r <Drive 上的 code_venv_packages.txt 去掉第一行>
```

代码按服务器上的路径 `/workspace/arr_swarm` 写死；还原时把仓库的 `server/` 放到这个路径，或者建软链接。
