# Reproduction card — MAS-Gate (arXiv 2610.17613v2)

Card written 2026-12-02. Nothing was run, downloaded or cloned to produce this card; only web pages and GitHub file views were read.

**Sources read**

| source | what was used | note |
|---|---|---|
| https://arxiv.org/html/2610.17613v2 | full text, every table (cells read from the HTML table DOM, incl. bold marks), Algorithm 1, Appendix A–F | primary source for every number below |
| https://arxiv.org/html/2610.17613v2/who_when_top2_top10_qwen_llama.svg | Figure 2 data labels (printed on the plot) | read from the vector figure |
| https://arxiv.org/html/2610.17613v2/background.png | Figure 1 node-impact values | read at native resolution (1594x557) |
| https://arxiv.org/abs/2610.17613v2 | version history, licence | v1 and v2 are both 304 KB |
| PDF (https://arxiv.org/pdf/2610.17613v2) | not text-extractable with the tools available here (compressed streams, no poppler). HTML v2 is generated from the same TeX source, so the numbers are taken from it. **TODO: one visual pass over the PDF tables before the first alignment.** | |
| https://github.com/linhh29/MAS_Gate (main, 3 commits, 728 files) | READMEs, every exp1/exp2/exp3 script cited below | Apache-2.0 |
| https://linhh29.github.io/blog/MAS-Gate/ | project page | repeats the paper's numbers; no extra results; says trained policies are not part of the release |

Captions are condensed paraphrases, because the paper is under the arXiv non-exclusive licence, not CC-BY. All numbers, equations and hyperparameters are transcribed exactly. Prompts are referenced by location, not copied.

---

## 1. Paper identity and method

| field | value |
|---|---|
| Title | MAS-Gate: Unlocking Multi-Agent System Lifecycle via Node-Centric Quantification |
| arXiv id | 2610.17613 (cs.AI; cs.MA) |
| Version used | v2, submitted Tue 3 Nov 2026 13:33:12 UTC (v1: Tue 13 Oct 2026 02:33:28 UTC) |
| Authors | Hehai Lin*, Zixuan Wang*, Ming Yan*, Peidong Wang, Shilei Cao, Minzhi Li, Bosheng Ding, Juepeng Zheng, Chengwei Qin† (HKUST-GZ, SYSU, I2R A*STAR, NUS, NTU) |
| Code | https://github.com/linhh29/MAS_Gate (exp1 = design-time, exp2 = runtime, exp3 = post-hoc) |
| Project / demo | https://linhh29.github.io/blog/MAS-Gate/index.html , https://mas-gate-demo.hehailin.life/ |
| RL framework (paper) | verl; 8 x H100 (Table 5) |

**Summary.** MAS-Gate represents one multi-agent execution as a DAG. Each node is a sub-agent output o_i; an edge (i,j) means o_i is visible to j. Each node gets a score built from two parts:
- **Within-node utility U_i**: how much adding o_i to its ancestors' outputs raises the mean log-likelihood of the reference answer y. It is computed by teacher forcing with the frozen sub-agent LLM (Qwen3-30B-A3B-Instruct-2507), normalised by the task-only likelihood |J_0| and squashed with tanh.
- **Inter-node strength K_i**: a sum over children j of the NLI entailment probability R_ij (bge-m3-zeroshot-v2.0, premise o_i, hypothesis o_j), each weighted by (1 + G_j). G_j is j's descendant count divided by the largest descendant count in the graph.

Node impact is I_i = U_i(1 + K_i). The same score is used in three phases:
1. **Design time**: the mean impact is added to terminal correctness as a dense GRPO reward that trains a Qwen3-8B Orchestrator. The Orchestrator emits an XML workflow, which frozen Qwen3-30B sub-agents execute.
2. **Runtime**: a Qwen3-8B LoRA Editor is trained with GRPO. At each completed node it picks one of 6 actions, with at most one non-Keep edit per run. Its reward compares the edited execution against a cached no-edit execution, using correctness plus 0.1 x the change in mean impact, minus an action cost.
3. **Post-hoc**: a trajectory is treated as a chronological chain. The risk max(0, -I_i) ranks the top-k steps (Who&When) or agents (AEGIS, max over each agent's steps). The ranking is appended to an LLM localizer prompt.

**Equations (numbering as in the paper)**

- (1) τ = (x, y, 𝒢, {o_i}_{i∈V}, o_final)
- (2) J_φ(C, y) = (1/|y|) Σ_{t=1}^{|y|} log p_φ(y_t | C, y_{<t})
- (3) PPL_φ(y | C) = exp(−J_φ(C, y))
- (4) C_i^− = Concat(x, {o_a : a ∈ Anc(i)})
- (5) C_i^+ = Concat(x, {o_a : a ∈ Anc(i)}, o_i)
- (unnumbered) J_0 = J_φ(x, y)
- **(6) U_i = tanh( ( J_φ(C_i^+, y) − J_φ(C_i^−, y) ) / |J_0| )**
- **(7) R_ij = p_NLI(entailment | o_i, o_j), R_ij ∈ [0, 1]**
- **(8) G_j = |Desc(j)| / max_{v∈V} |Desc(v)|** (the denominator is > 0 because every graph has at least one edge; terminal nodes have G = 0)
- **(9) K_i = Σ_{j∈Ch(i)} R_ij (1 + G_j)**
- **(unnumbered, §3.3) I_i = U_i (1 + K_i)**
- **(10) r(τ) = (1/|V|) Σ_{i∈V} I_i + c(τ)**, c(τ) ∈ {0,1} (design-time GRPO reward)
- (unnumbered, §4.2.1) Ī(τ) = |V_τ|^{−1} Σ_{i∈V_τ} I_i
- **(11) r(a) = c(τ^a) − c(τ^0) + β[Ī(τ^a) − Ī(τ^0)] − λ C(a)**. Paper values: β = 0.1, λ = 1.0. Costs C(a): annotation 0.03, child guidance 0.03, retry 0.08, insertion 0.10, backtracking 0.12. A Keep decision gets 0; an invalid action gets −0.25 (App. C.3.2, Algorithm 1 line 27).
- **(12) s_i^risk = max(0, −I_i) = max(0, −U_i)(1 + K_i)**. Agent level (Algorithm 1 line 34): s_a^risk = max_{i∈𝒱_a^elig} s_i^risk.
- (13) r_acc(τ) = c(τ) (ablation)
- (14) r_dense+acc(τ) = (1/|V|) Σ_{i∈V} I_i + c(τ) (same as Eq. 10)
- Additive ablation (App. D.1.1): I_i = U_i + (1 + K_i)

Algorithm 1 (App. B) uses only these equations plus the runtime constants above. Two parts of it are runtime protocol rather than equations: "Sample π_θ on public execution prefixes; allow at most one non-Keep edit", and "return turn-local rewards {r_t} for GRPO".

---

## 2. Inventory: every table and figure

Abbreviations: ALFW = ALFWorld, SciW = SciWorld, VITA = VitaBench, BCP = BrowseComp-Plus, GPQA = GPQA-Diamond, OOT = out-of-task.

Default protocol for Tables 1, 2 and 6 (paper + code):
- Each column group is a separate model trained on its source task:
  - "Train: ALFW" → evaluated on ALFW, SciW, VITA
  - "Train: HotpotQA" → evaluated on HotpotQA, BCP
  - "Train: DeepScaler" → evaluated on AIME, GPQA
- Every cell is a single run; no seeds or variance are reported.
- Orchestrator decoding at evaluation (`evaluate_orchestra.py`): temperature 0.6, max 4096 tokens, thinking off, up to 3 design attempts and 2 execution attempts (retried only on infrastructure or MAS failure).
- Sub-agents: Qwen3-30B-A3B-Instruct-2507, temperature 1.0 (`exp1/building/skill_mas/model_config.json`), max 8192 output tokens, max_model_len 32768, thinking off.
- Judge (HotpotQA, BCP): Qwen3-30B-A3B-Instruct-2507, temperature 0.0.

### Figure 1 (§1)

**Caption (condensed).** Overview of MAS-Gate: (a) unified node-centric quantification (within-node utility + inter-node strength → node impact) across the lifecycle; (b) one HotpotQA trace whose node-impact scores separate a useful contribution from erroneous reasoning.

**Panel (a)** is a schematic. It shows a 4-node example with edges n1→n2, n1→n3, n2→n4 and n3→n4, labelled R12&G2, R13&G3, R24&G4 and R34&G4, together with Eq. 6, Eq. 9 and I_i = U_i(K_i + 1). It contains no data.

**Panel (b)** is a failed run.
- Task: the song "Medicine" by The 1975 appears in a film directed by which Danish filmmaker. Label: Nicolas Winding Refn; the run's answer is wrong.
- Graph edges: n1→n2, n1→n3, n2→n4, n3→n4, n4→n5, n5→n6.

| node | I_i (printed) | annotation in figure |
|---|---|---|
| n1 | 0.6920 | correctly finds the song |
| n2 | −0.8675 | finds other unmatched films |
| n3 | −0.2880 | finds other directors |
| n4 | −0.8869 | builds a connection but misses the right film/director |
| n5 | −0.8369 | verifies but no match |
| n6 | −0.2370 | no match |

Models: Qwen3-30B-A3B-Instruct-2507 (J), bge-m3-zeroshot-v2.0 (R). The trace itself is not released, so panel (b) can only be checked if the authors provide the trace JSON.

### Table 1 (§4.1.2) — design-time orchestration

**Caption (condensed).** MAS-Gate vs baselines on design-time orchestration; abbreviations as above; bold = best.

All MAS-Gate cells are bold. Ties among baselines: CoT and Skill-MAS on GPQA (48.99); AFlow and AOrchestra on BCP (12.50); CoT and MAS-GPT on BCP (11.31).

| Category | Method | ALFW | SciW (OOT) | VITA (OOT) | HotpotQA | BCP (OOT) | AIME | GPQA (OOT) | Avg |
|---|---|---|---|---|---|---|---|---|---|
| General | CoT | 37.18 | 1.26 | 29.19 | 50.00 | 11.31 | 28.07 | 48.99 | 29.43 |
| General | CoT-SC | 32.05 | 1.07 | 28.23 | 54.00 | 8.33 | 29.82 | 52.02 | 29.36 |
| Inference-time | AFlow | 31.09 | 3.90 | 23.54 | 46.50 | 12.50 | 15.79 | 33.84 | 23.88 |
| Inference-time | AOrchestra | 57.05 | 8.93 | 9.18 | 48.00 | 12.50 | 40.35 | 57.07 | 33.30 |
| Inference-time | Skill-MAS | 28.21 | 5.25 | 13.55 | 54.00 | 8.93 | 19.30 | 48.99 | 25.46 |
| Training-time | MAS-GPT | 53.53 | 14.81 | 7.52 | 51.00 | 11.31 | 24.56 | 54.04 | 30.97 |
| Training-time | ToolOrchestra | 37.50 | 7.69 | 10.98 | 37.50 | 3.57 | 12.28 | 36.36 | 20.84 |
| Training-time | MAS-Orchestra | 14.42 | 2.33 | 22.22 | 51.00 | 9.52 | 21.05 | 41.41 | 23.14 |
| MAS-Gate | Orchestrator | **57.69** | **18.27** | **45.29** | **69.50** | **13.69** | **47.37** | **61.11** | **44.70** |

Header grouping: Train: ALFW = {ALFW, SciW, VITA}; Train: HotpotQA = {HotpotQA, BCP}; Train: DeepScaler = {AIME, GPQA}.

- **What it measures.** Task accuracy (%) of the MAS built by each design method. The sub-agents (Qwen3-30B-A3B-Instruct-2507) are the same for every method. The MAS-Gate Orchestrator is Qwen3-8B trained with GRPO on Eq. 10.
- **Avg check.** Avg is the plain mean of the 7 cells; it matches every row to within 0.005.
- **Implied counts** (value × n / 100):

| column (n) | counts, rows in table order (CoT … MAS-Gate) |
|---|---|
| ALFW (312) | 116, 100, 97, 178, 88, 167, 117, 45, 180 |
| HotpotQA (200) | 100, 108, 93, 96, 108, 102, 75, 102, 139 |
| BCP (168) | 19, 14, 21, 21, 15, 19, 6, 16, 23 |
| AIME (57) | 16, 17, 9, 23, 11, 14, 7, 12, 27 |
| GPQA (198) | 97, 103, 67, 113, 97, 107, 72, 82, 121 |

  **SciW and VITA cells are not integers over n = 300 / 100** (e.g. CoT SciW 1.26 → 3.78/300). In Table 1 these two columns are therefore a mean score, not a success count (see §8).
- **Metrics (code).**
  - ALFW: environment `won` (training also logs `goal_condition_success_rate`).
  - HotpotQA: Qwen3-30B semantic LLM judge; EM/F1 are kept only as diagnostics.
  - BCP: Qwen3-30B-A3B-Instruct-2507 judge with a project-local BrowseComp-Plus grader template.
  - AIME: boxed answer / math equivalence.
  - GPQA: strict final-option exact match.
  - SciW, VITA: not specified (VITA uses the Figure 7 rubric LLM-judge).
- **Splits.** Table 4 below.
- **Text claims to align.** "44.70 against 33.30 for the strongest competing MAS method"; on VITA, "45.29%, surpassing the strongest MAS baseline by 21.75%" (45.29 − 23.54 = 21.75).

### Table 2 (§4.2.2) — runtime intervention

**Caption (condensed).** MAS-Gate vs baselines on runtime intervention; ALFW/SciW/BCP/GPQA abbreviations; bold = best.

All Editor cells are bold.

| Category | Method | ALFW | SciW (OOT) | HotpotQA | BCP (OOT) | AIME | GPQA (OOT) | Avg |
|---|---|---|---|---|---|---|---|---|
| LLM Editors | DeepSeek-V4-Flash | 34.94 | 7.33 | 62.00 | 11.31 | 31.58 | 54.04 | 33.53 |
| LLM Editors | GPT-5.4-Mini | 37.50 | 5.67 | 57.50 | 9.52 | 35.09 | 59.09 | 34.06 |
| Output Correction | Self-Refine | 48.40 | 13.67 | 58.00 | 5.36 | 38.60 | 55.05 | 36.51 |
| Output Correction | AgentDropoutV2 | 53.21 | 17.00 | 69.00 | 9.52 | 42.11 | 63.64 | 42.41 |
| Structural Adaptation | DyLAN | 55.77 | 16.67 | 72.50 | 12.50 | 43.86 | 63.64 | 44.16 |
| Structural Adaptation | AgentPrune | 51.28 | 9.34 | 70.00 | 10.12 | 31.58 | 61.11 | 38.91 |
| MAS-Gate | Editor | **59.62** | **22.33** | **75.50** | **15.48** | **49.12** | **65.15** | **47.87** |

- **What it measures.** Accuracy of the same frozen MAS with each runtime intervention method. Per App. C.3.2 the frozen Orchestrator is the original, untrained Qwen3-8B, and the sub-agents are Qwen3-30B-A3B-Instruct-2507. The Editor is Qwen3-8B with a LoRA adapter (r = 64, α = 32, dropout 0), trained with GRPO on Eq. 11. There is one Editor per source task. VitaBench is excluded.
- **Editor decoding.** Training: temperature 1.0 sampling. Prediction (`exp2/gate_main/predict.py`): greedy. LLM-editor baselines (`strong_llm_editor.py`): temperature 0.0.
- **Avg** matches the 6-cell mean to within 0.005.
- **Implied counts** (rows in table order):

| column (n) | counts |
|---|---|
| ALFW (312) | 109, 117, 151, 166, 174, 160, 186 |
| SciW (300) | 22, 17, 41, 51, 50, 28*, 67 |
| HotpotQA (200) | 124, 115, 116, 138, 145, 140, 151 |
| BCP (168) | 19, 16, 9, 16, 21, 17, 26 |
| AIME (57) | 18, 20, 22, 24, 25, 18, 28 |
| GPQA (198) | 107, 117, 109, 126, 126, 121, 129 |

  \*AgentPrune SciW 9.34 does not match any k/300; 28/300 = 9.33.

  In Table 2, SciW is a count over 300; in Table 1 it is not (see §8).
- **Text claims to align.** Editor average 47.87 vs 44.16 for the strongest baseline. The Editor beats the Table 1 Orchestrator on all six shared columns (59.62 > 57.69, 22.33 > 18.27, 75.50 > 69.50, 15.48 > 13.69, 49.12 > 47.37, 65.15 > 61.11).

### Table 3 (§4.3.2) — post-hoc attribution

**Caption (condensed).** MAS-Gate vs Direct LLM for post-hoc error attribution: step-level accuracy on Who&When and agent-level accuracy on the single-target AEGIS subset (%). Δ = change in percentage points. Bold = better of each pair.

| Localizer | WW Direct LLM | WW + MAS-Gate | WW Δ | AEGIS Direct LLM | AEGIS + MAS-Gate | AEGIS Δ |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 33.70 | **37.50** | +3.80 | 43.07 | **43.80** | +0.73 |
| Qwen3.5-4B | 34.24 | **35.87** | +1.63 | 34.31 | **40.15** | +5.84 |
| Qwen3.6-27B | **40.76** | 39.67 | −1.09 | 52.55 | **54.01** | +1.46 |
| Mistral-Small-3.2-24B | 30.98 | **32.07** | +1.09 | 50.36 | **51.82** | +1.46 |
| Llama-3.1-8B | 21.20 | **26.63** | +5.43 | 38.69 | **40.15** | +1.46 |

Who&When uses k = 8; AEGIS uses k = 4.

- **Implied counts.**

| localizer | WW (n = 184), Direct / MAS-Gate | AEGIS (n = 137), Direct / MAS-Gate |
|---|---|---|
| Qwen3-30B-A3B | 62 / 69 | 59 / 60 |
| Qwen3.5-4B | 63 / 66 | 47 / 55 |
| Qwen3.6-27B | 75 / 73 | 72 / 74 |
| Mistral-Small-3.2-24B | 57 / 59 | 69 / 71 |
| Llama-3.1-8B | 39 / 49 | 53 / 55 |

- **Models.**
  - Risk scores are computed once with Qwen3-30B-A3B-Instruct-2507 (J) and bge-m3-zeroshot-v2.0 (R) on a chronological chain, then reused for every localizer.
  - Localizers: Qwen3-30B-A3B-Instruct-2507, Qwen3.5-4B, Qwen3.6-27B, Mistral-Small-3.2-24B-Instruct-2506, Llama-3.1-8B-Instruct.
- **Decoding.** vLLM, temperature 0, max output 256 tokens, 81,920-token context, thinking disabled.
  - Code (`exp3/mas_gate/models.py`): TP = 1, max_num_seqs = 1, enforce_eager, max_num_batched_tokens 2048; no truncation, so an over-length prompt is an error.
  - Seeds: engine_seed 0; control_seed 20260923 (used only by the random and shuffled arms).
- **Data.**
  - Who&When: all 184 (126 algorithm-generated + 58 hand-crafted). Steps are zero-based; exact step match.
  - AEGIS: from the 600-example test split, the 137 examples with exactly one distinct injected agent. User and System turns are context only.
- **Guidance format.** Who&When gets ranked step indices; AEGIS gets ranked agent names. No numeric risk scores appear in the prompts.
- **Text claims.** MAS-Gate improves 4/5 localizers on Who&When and 5/5 on AEGIS. The largest gains are Llama-3.1-8B +5.43 on Who&When and Qwen3.5-4B +5.84 on AEGIS.

### Figure 2 (§4.3.2) — effect of k on Who&When

**Caption (condensed).** Effect of k on Who&When; solid lines = MAS-Gate-guided localization, dashed lines = Direct LLM.

Values below are the data labels printed in the SVG. The vertical marker sits at k = 8.

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B + MAS-Gate | 34.78 | 34.24 | 34.24 | 35.87 | 34.78 | 36.41 | 37.50 | 37.50 | 37.50 |
| Llama-3.1-8B + MAS-Gate | 23.91 | 25.54 | 26.09 | 26.63 | 25.00 | 25.00 | 26.63 | 27.17 | 28.26 |

Direct LLM baselines: 33.70 (Qwen3-30B-A3B) and 21.20 (Llama-3.1-8B).

- Implied counts (/184): Qwen 64, 63, 63, 66, 64, 67, 69, 69, 69; Llama 44, 47, 48, 49, 46, 46, 49, 50, 52.
- Axes: x = number of ranked steps (k); y = step-level accuracy (%), 20–40.
- Settings are as in Table 3.
- Text claims: both localizers beat Direct LLM at every k from 2 to 10; Qwen plateaus at k = 8; Llama improves from k = 8 to k = 10.

### Table 4 (App. C.1) — benchmark roles and split statistics

**Caption (condensed).** Benchmark roles and split sizes. OOT means the benchmark is never used to update **or select** the Orchestra trained on the paired source task.

| Task family | Benchmark | Role | Train size | Test size | Task characteristic |
|---|---|---|---|---|---|
| Interactive environments | ALFWorld | Train / In-task test | 4032 | 312 | Language-grounded household interaction |
| | SciWorld | OOT test only | - | 300 | Interactive scientific environments |
| | VitaBench | OOT test only | - | 100 | Multi-domain tool-use interaction |
| Multi-hop QA | HotpotQA | Train / in-task test | 10000 | 200 | Multi-document evidence composition |
| | BrowseComp-Plus | OOT test only | - | 168 | Hard information aggregation |
| General reasoning | DeepScaleR | Train only | 10000 | - | Complex mathematical reasoning |
| | AIME | In-task test only | - | 57 | Competition mathematics (Year 24&25) |
| | GPQA-Diamond | OOT test only | - | 198 | Graduate-level science questions |
| Failure attribution | Who&When | Evaluation only | - | 184 | Exact step-level attribution |
| | AEGIS | Evaluation only | - | 137 | Single-target agent-level attribution |

Extra split facts from App. C.1:
- Who&When: algorithm-generated trajectories have 5–10 steps (mean 8.72); hand-crafted have 5–130 (mean 51.60).
- AEGIS subset: covers GAIA, GSM8K, SciBench, HumanEval and MMLU-Pro; 3–43 steps (mean 13.83).

### Table 5 (App. C.3) — key hyperparameters

| Hyperparameter | Value |
|---|---|
| RL framework | verl |
| GPU | 8 × H100 |
| Train batch size | 256 |
| Rollout group size | 16 |
| PPO mini-batch size | 256 |
| PPO micro-batch size per GPU | 2 |
| Log-probability micro-batch size per GPU | 4 |
| Maximum prompt length | 15,000 |
| Maximum response length | 8,192 |
| Actor learning rate | 1 × 10^−6 |
| PPO epochs | 1 |
| PPO clipping ratio | 0.2 |
| KL coefficient | 0.001 |
| Gradient clipping norm | 1.0 |
| Maximum concurrency | 1,024 |

The paper also gives Editor-specific values in App. C.3.2: LoRA r = 64, α = 32, dropout 0, all linear layers; at most 4 extra node executions per episode; β = 0.1, λ = 1.0, the action costs listed in §1, and an invalid-action reward of −0.25.

### Table 6 (App. D.1) — design-time ablations

**Caption (condensed).** Ablations of node-impact composition and of the design-time reward. BCP is the OOT BrowseComp-Plus evaluation. Accuracy (%).

| Training variant | HotpotQA | BCP (OOT) |
|---|---|---|
| Full MAS-Gate | **69.50** | **13.69** |
| Additive impact | 66.50 | 11.90 |
| Accuracy-only reward | 64.50 | 9.52 |

- Implied counts: HotpotQA 139 / 133 / 129 out of 200; BCP 23 / 20 / 16 out of 168.
- "Full MAS-Gate" is the same run as Table 1's HotpotQA-trained Orchestrator.
- Variants: additive impact uses I_i = U_i + (1 + K_i); accuracy-only uses Eq. 13.
- Text claims to align:
  - the fused reward adds 5.00 points on HotpotQA and 4.17 on BCP (4.59 on average);
  - accuracy-only on BCP (9.52) falls below CoT (11.31, Table 1).
- The paper says the ablations use "the same initialization, rollout groups, optimization budget". The shipped launchers differ; see §4.3.

### Table 7 (App. D.2.1) — guidance ablation

**Caption (condensed).** Ablation of risk-based guidance on Who&When; Qwen3-30B-A3B localizer, k = 8. Random Top-8 gives randomly chosen steps; MAS-Gate (shuffled) gives the MAS-Gate candidates in random order. Exact step accuracy (%).

| Method | Accuracy (%) |
|---|---|
| Direct LLM | 33.70 |
| + Random Top-8 | 34.78 |
| + MAS-Gate (shuffled) | 35.33 |
| + MAS-Gate | **37.50** |

Implied counts (/184): 62, 64, 65, 69. The random and shuffled arms use control_seed 20260923 and a SHA-256 key (`exp3/mas_gate/attribution.py::rank_candidates`).

### Figures 3–7 (App. F) — prompts (no numbers)

| Figure | content | location of the full text |
|---|---|---|
| 3 | Orchestrator XML prompt | paper Fig. 3; code `exp1/verl/mas_gate_rl/xml_policy.py` (`ORCHESTRA_XML_SYSTEM_PROMPT`, `build_orchestra_user_prompt`: "use 2-6 agents" plus dataset-specific constraints) |
| 4 | Runtime Editor prompt (excerpts) | paper Fig. 4 (excerpt only; milestone checks and examples omitted); code `exp2/gate_main/prompts.py` (`EDITOR_SYSTEM`, `ACTION_GUIDE`); the wording differs from Fig. 4 |
| 5 | Who&When attribution prompt (direct, plus the MAS-Gate suffix) | paper Fig. 5; code `exp3/mas_gate/attribution.py` (`_WW_SYSTEM`, `build_messages`) |
| 6 | AEGIS attribution prompt | paper Fig. 6; code `exp3/mas_gate/attribution.py` (`_AEGIS_SYSTEM`) |
| 7 | VitaBench LLM-as-judge prompt (sliding window of 10 turns, 2 overlapping, rubric-state update) | paper Fig. 7 only. Not in the repo, and the judge model is not stated. |

### Appendix E case studies (checkable qualitative facts)

- **E.1** HotpotQA task 5ac175635542994ab5c67d4b. Gold answer Martin O'Neill. Skill-MAS answers "None" with 5 nodes; MAS-Gate answers correctly with 4 nodes (Bridge Resolver → Successor Finder → Timeline Verifier → Answer Synthesizer).
- **E.2** HotpotQA task 5ab5cd0d554299488d4d9a30. Gold answer "The State of Nevada". The no-edit run answers FTA. The Editor emits `{"action":"RETRY_CURRENT","target":"agent_0","payload":{}}` and the edited run is correct; correctness is judged semantically.
- **E.3** Who&When Algorithm-Generated/4 with the Qwen3-30B-A3B localizer and k = 8. Direct LLM picks step 4; MAS-Gate picks step 2, which matches the annotation (HawaiiRealEstate_Expert).

---

## 3. Experimental settings

### 3.1 Datasets

| benchmark | paper split | source (official) | how the code builds it | status |
|---|---|---|---|---|
| ALFWorld | train 4032 / test 312 | github.com/alfworld/alfworld (`alfworld-download`, json_2.1.1). Official splits: train 3,553, valid_seen 140, valid_unseen 134. | `datasets/alfworld/data/alfworld_train.jsonl` (the launcher asserts 4032 rows; fields task_descriptions, expert_actions, game_file, env_step_limit, …). Simulator root `../json_2.1.1`; 4 actions per node; 12 recovery rounds. | **manifests missing; 4032/312 do not match the official counts** |
| SciWorld | test 300 | github.com/allenai/ScienceWorld (pip `scienceworld`, Java ≥ 1.8) | interactive_env adapter missing | which 300 variations is unknown |
| VitaBench | test 100 | github.com/meituan-longcat/vitabench, HF `meituan-longcat/VitaBench` (100 each for delivery / instore / ota / cross-domain) | not in repo | which 100 is unknown; user-simulator and judge LLMs unknown |
| HotpotQA | train 10000 / test 200 | HF `hotpotqa/hotpot_qa` (train 90,447 / dev 7,405) | `datasets/BrowseComp-Plus/hotpotqa/data/hotpotqa_{train,test}.jsonl`; the launcher asserts a "seed=0 10k train subset"; BM25 index at `.../hotpotqa/indexes/bm25` | **subset, test source and BM25 corpus unknown** |
| BrowseComp-Plus | test 168 | HF `Tevatron/browsecomp-plus` (830 queries, encrypted), `Tevatron/browsecomp-plus-corpus` (100,195 docs), `Tevatron/browsecomp-plus-indexes` (bm25); github.com/texttron/BrowseComp-Plus | `datasets/BrowseComp-Plus/data/browsecomp_plus_test.jsonl` (plus a `_train.jsonl`, which implies a train/test split of the 830); BM25 top-5, 512 tokens/doc, ≤ 5 retrieval rounds | **which 168 is unknown** |
| DeepScaleR | train 10000 | HF `agentica-org/DeepScaleR-Preview-Dataset` (40,315 rows) | `datasets/DeepScaleR/deepscaler_train.json`; padded to a multiple of 256 | which 10,000 is unknown |
| AIME | test 57 ("Year 24&25") | e.g. `HuggingFaceH4/aime_2024` (30) + `opencompass/AIME2025` (15 + 15) = 60 | `datasets/aime/data/aime_test.jsonl` | **which 3 of 60 were dropped is unknown** |
| GPQA-Diamond | test 198 | HF `Idavidrein/gpqa` (gated; diamond = 198) | `datasets/aime/gpqa/data/gpqa_diamond_test.jsonl` | option order / shuffle seed unknown |
| Who&When | 184 | HF `Kevin355/Who_and_When` (126 + 58) | loaded directly by `exp3/mas_gate/attribution.py::load_who_when` | complete |
| AEGIS | 137 of the 600-example test split | HF `Fancylalala/AEGIS`; github.com/kfq20/AEGIS | `load_aegis` asserts 600 / 137 | complete |

### 3.2 Models

| role | model (HF id) | params | used in |
|---|---|---|---|
| Orchestrator (trainable) | `Qwen/Qwen3-8B` | 8.19B | Table 1, Table 6 (full fine-tune: `lora_rank=0` in the launcher) |
| Frozen Orchestrator for the Editor study | `Qwen/Qwen3-8B` (untrained) | 8.19B | Table 2 |
| Editor (trainable, LoRA) | `Qwen/Qwen3-8B` | 8.19B | Table 2 |
| Sub-agents, J scorer, HotpotQA/BCP judge | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 30.53B (MoE, 3B active) | Tables 1, 2, 3, 6, 7, Fig. 1, Fig. 2 |
| NLI for R_ij | `MoritzLaurer/bge-m3-zeroshot-v2.0` (id2label {0: entailment, 1: not_entailment}) | 568M | all |
| Localizers | `Qwen/Qwen3-30B-A3B-Instruct-2507`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.6-27B`, `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `meta-llama/Llama-3.1-8B-Instruct` | 30.5B / 4.66B / 27.8B dense / 24.0B / 8.03B | Table 3, Fig. 2, Table 7 |
| LLM Editor baselines | DeepSeek-V4-Flash (open weights 284B MoE, ~160 GB; the API alias now serves V4.1-Flash-1017), GPT-5.4-Mini (API only) | — | Table 2 rows 1–2 |
| Not in paper, present in code | `Skywork/Skywork-Reward-V2-Qwen3-8B` (an opt-in "SKYWORK_REWARD_U" ablation); Qwen3.6-35B-A3B (mentioned in `exp1/quantification/requirements.txt` and `model_config.json`) | — | not reported; ignore |

### 3.3 Hyperparameters beyond Table 5 (from code; file:line-level source)

**Design-time RL** (`exp1/verl/mas_gate_rl/run_*_train.sh`, `run_hotpotqa_acc_ablation_train.sh` — the only launcher with a full hydra command)
- Algorithm and loss: adv_estimator = grpo; use_kl_in_reward = False; use_kl_loss = True with kl_loss_coef 0.001; entropy_coeff 0; clip_ratio 0.2; ppo_epochs 1; lr 1e-6.
- Batching: ppo_mini_batch 256; ppo_micro_batch/GPU 2 (8 for ALFWorld, 1 for DeepScaleR); log_prob micro-batch 4 (8 for ALFWorld); use_dynamic_bsz = True; ppo_max_token_len_per_gpu 32768.
- Lengths: max_prompt 15000, max_response 8192, `enable_thinking=False`, filter_overlong_prompts, truncation = error.
- Rollout: vLLM, TP 1, n = 16, gpu_memory_utilization 0.25 (acc-only) / 0.86 (DeepScaleR), enforce_eager, max_model_len 24576, no prefix caching.
- Model: lora_rank 0 (full fine-tune); gradient checkpointing; remove padding. ALFWorld: actor param and optimizer offload.
- Data: TRAIN_BATCH_SIZE 256; DATA_PAD_TO_MULTIPLE 256 (padding duplicates rows); TOTAL_EPOCHS 1.
- Steps:

| dataset | rows | after padding | steps |
|---|---|---|---|
| HotpotQA | 10000 | 10240 | 40 |
| DeepScaleR | 10000 | 10240 | 40 |
| ALFWorld | 4032 | 4096 | 16 |

- Checkpoints: CHECKPOINT_INTERMEDIATE_COUNT = 10, plus the final step, giving 11 checkpoints (`checkpoint_policy.py`).
- Reward actually optimised: **group_z(mean_impact) + 1.0·group_z(correctness)**, with a sample z-score (unbiased std) per prompt group (`reward_fusion.py`); verl's GRPO std-normalisation is then applied again.
- Correctness signal: HotpotQA uses the Qwen3-30B semantic judge; ALFWorld uses environment success; DeepScaleR uses strict source-answer correctness.

**Quantification** (`exp1/quantification/*`)
- J = mean NLL of the answer tokens. Chat template: system "Reply with only the exact answer string, no extra words.", user = "{context}\nAnswer:", assistant = answer. Uses vLLM echo prompt-logprobs.
- Context = question + ancestor outputs joined with "\n". Ancestors are sorted by node id (not topologically). Context capped at 8000 chars and an 8192-token scorer max_model_len.
- K mode `unified_baseline`: K_code = 1 + Σ R(1 + G), and impact = U·K_code. This equals the paper's U(1 + K).
- NLI: premise = parent output, hypothesis = child output; max_length 8192.

**Runtime Editor** (`exp2/config.example.json`, `exp2/gate_main/training.py`)
- Sampling and optimisation: seed 42; temperature 1.0; max_action_tokens 512; max_prompt_tokens 15000; AdamW lr 1e-6; clip 0.2; KL 0.001 (k3 estimator vs the adapter-disabled base); grad norm 1.0.
- Advantages: GRPO per gate ordinal; a KEEP turn gets 0; invalid actions get −0.25.
- Data and checkpoints:

| dataset | tasks | consumed | steps | checkpoints |
|---|---|---|---|---|
| HotpotQA | 10000 | 9984 | 39 | 4, 8, …, 36, 39 |
| DeepScaleR | 10000 | 9984 | 39 | 4, 8, …, 36, 39 |
| ALFWorld | 4032 | 3840 | 15 | 2, 3, 5, 6, 8, 9, 11, 12, 14, 15 |

  Batch 256 tasks; 16 rollouts per gate.
- Worker temperature: 0.7 in the example config.

**Post-hoc** (`exp3/mas_gate/*`): as listed under Table 3. The J template here is different again: system "Answer the original question using the provided information. Return only the answer.", with a generation prompt, thinking off and no truncation.

### 3.4 Prompts location
See the Figures 3–7 rows above. Also:
- Dataset-specific workflow hints for ALFWorld, ScienceWorld and VitaBench (e.g. "VitaBench grading contract", "ScienceWorld procedure hints"): `exp1/building/skill_mas/build.py`.
- GPQA/AIME canonical role texts: `exp1/verl/mas_gate_rl/xml_policy.py`.

### 3.5 Compute reported
- Paper: verl on 8 × H100 (Table 5). No GPU-hours are reported.
- Code comments mention H800 memory limits, a "PPU/vLLM 0.10 stack" (Qwen3-MoE weight corruption after sleep/wake), and BCP evaluation on "four GPUs". The hardware may have been mixed.

---

## 4. Code audit

### 4.1 Map: result → scripts

| result | training / producing scripts | evaluation scripts | runnable as shipped? |
|---|---|---|---|
| Fig. 1(b) | `exp1/quantification/scripts/unified_quantify.py`, `exp1/quantification/unified.py::quantify_from_j_state`, `metrics.py` | — | quantifier yes; **trace not released** |
| Table 1, MAS-Gate row | `exp1/verl/mas_gate_rl/run_{alfworld,hotpotqa,deepscaler}_train.sh` → `run_mas_gate_grpo.sh` → `verl.trainer.main_ppo`. The patched `exp1/verl/verl/trainer/ppo/ray_trainer.py` adds reward fusion (line ~2088), the 11-checkpoint policy and sleep/wake hooks. Reward: `reward.py` (wrapper) + `reward_fusion.py` + `exp1/quantification/*`. Data: `data_preprocess.py`, `xml_policy.py`. | `eval_checkpoint_sweep.py` (base + all checkpoints) → `run_orchestra_eval.sh` → `run_orchestra_eval_fresh_phases.sh` → `evaluate_orchestra.py` (datasets bcp/hotpotqa/aime/gpqa **only**) | **No** (missing pyc, datasets/, hydra args, interactive evaluation) |
| Table 1, Skill-MAS row | `exp1/building/skill_mas/build.py` + `exp1/building/{init_skill,bad_skill,optimized_skill/*.md}`; full repo github.com/linhh29/Skill_MAS | same harness | partially |
| Table 1, other baselines (CoT, CoT-SC, AFlow, AOrchestra, MAS-GPT, ToolOrchestra, MAS-Orchestra) | **absent** | absent | No |
| Table 2, Editor | `exp2/gate_main/plan.py` → `prepare.py` → `train.py` (reward `training.py`, `quality.py`; actions `editor.py`, `runtime.py`; prompt `prompts.py`; episode `episode.py`) | `predict.py` (predictions only, no metrics) | text-only demo only; see §4.2 |
| Table 2, baselines | `exp2/gate_baselines/strong_llm_editor.py` (LLM editors), `output_repair.py` (Self-Refine, AgentDropoutV2-style), `graph_methods.py` (DyLAN, AgentPrune with REINFORCE training), `protocol.py` | none (caller supplies the harness) | No |
| Table 3 | `python -m mas_gate utility` → `risk` → `localize --profile … --arms direct mas_gate --k 8` (WW) / `--k 4` (AEGIS) → `summarize` (`exp3/mas_gate/{__main__,attribution,quantification,models}.py`) | `summarize` prints accuracy with the full denominator | **Yes** (needs data and weights only) |
| Table 7 | `localize --profile qwen30 --arms direct mas_gate random shuffled --k 8` on who_when | same | Yes |
| Fig. 2 | `localize --profile {qwen30,llama8} --arms direct mas_gate --k 2 3 4 5 6 7 8 9 10` on who_when | plotting script absent (trivial) | Yes |
| Table 6, Full | the Table 1 HotpotQA run | `evaluate_orchestra.py` hotpotqa + bcp | No |
| Table 6, Additive | `run_hotpotqa_additive_ablation_train.sh` (online; `ablation_reward.py`, I = mean_U + (1 + mean_K)) **or** `build_hotpotqa_offline_additive_replay.py` + `offline_additive_replay.py` (off-policy replay of 16 stored rollouts per prompt) | same | No |
| Table 6, Accuracy-only | `run_hotpotqa_acc_ablation_train.sh` (full hydra command; CPU normalised containment-EM reward; 20 steps) | same | No (needs the pyc for the sub-agent phase) |
| Tables 4 / 5 | settings only | — | — |

### 4.2 Missing pieces (must be recovered or rewritten)

1. **`exp1/verl/mas_gate_rl/_reward_impl.cpython-312.pyc`** (the README says it is absent). `reward.py` and `evaluate_orchestra.py` import these names from it: `_compute_score_async`, `_judge_score`, `_make_retrieval_tool_call_fn`, `_collect_usage_totals`, `_extract_sub_agent_logs`, `_is_bcp_dataset`, `_is_hotpotqa_dataset`, `_is_alfworld_dataset`, `_reward_phase`, `_write_execution_sidecar`, `MAS_GATE_ROOT`. Without it, neither exp1 training nor exp1 evaluation can start. **Rewrite**, phase by phase:
   - orchestrator XML → `graph_from_rollout_xml` → `compile_graph_to_code` → `run_generated_workflow_with_retries` with Qwen3-30B;
   - correctness (judge / env / math);
   - trace JSON → `quantify_from_j_state`;
   - return {score = mean_impact, judge_score} so that `reward_fusion.py` can fuse them.
2. **The whole `datasets/` tree**:
   - `BrowseComp-Plus/judge.py` (`grader_template_for`, `judge_answer`), BCP train/test jsonl, BM25 indexes, corpus;
   - `hotpotqa/` jsonl + BM25 index + `hotpotqa_score.py::answer_metrics`;
   - `aime/` (`aime_test.jsonl`, `AIMEScorer`, `gpqa/gpqa_score.py::GPQAScorer`, `gpqa_diamond_test.jsonl`);
   - `DeepScaleR/deepscaler_train.json`; `alfworld/data/alfworld_train.jsonl` and the test manifest;
   - `interactive_env` (ALFWorld/SciWorld adapters); `run_eval_*_orchestra.sh`.
   - Also `quantification/vllm_patches` (it is on the acc-ablation PYTHONPATH).
3. **Main-run hydra overrides.** `run_mas_gate_grpo.sh` is just `python3 -m verl.trainer.main_ppo "$@"`, and the per-dataset launchers only export env vars. Reconstruct the override list from `run_hotpotqa_acc_ablation_train.sh`.
4. **Evaluation for ALFWorld, SciWorld and VitaBench.** `evaluate_orchestra.py` accepts only bcp/hotpotqa/aime/gpqa. VitaBench also needs a user simulator and the Fig. 7 judge.
5. **All Table 1 baselines except Skill-MAS.**
6. **exp2 at paper scale.**
   - The shipped trainer samples with HF `generate`, one process, sequentially. The README says larger runs "may replace this training backend". It needs a vLLM-backed sampler with LoRA hot-swap.
   - The shipped planner is a generic "Plan a small DAG" prompt, not the exp1 XML Orchestrator. To match C.3.2 (original Qwen3-8B as Orchestrator) the exp1 prompt is needed via `planner.adapter`.
   - The shipped worker is text-only. Retrieval tools (HotpotQA/BCP) and replay-safe ALFWorld/SciWorld workers are missing.
   - Benchmark scorers (`correctness_adapter`) are missing, and there is no metrics script.
7. **Table 2 baseline harness**: AgentDropoutV2 failure-indicator pool, AgentPrune training examples, LLM-editor driver loop.
8. **No trained checkpoints** (Orchestrators, Editors) are released.

### 4.3 Discrepancies between code and paper

| # | paper | code | impact |
|---|---|---|---|
| D1 | Eq. 10: r = mean I + c (raw sum) | `reward_fusion.py`: z(mean I) + 1.0·z(c) within each prompt group; then GRPO normalises again | different advantage scale and weighting; **follow the code** to match the numbers |
| D2 | c(τ) ∈ {0,1} binary | HotpotQA: Qwen3-30B semantic LLM judge; ALFWorld: env success (`won`; `goal_condition_success_rate` is also extracted) | the judge matters |
| D3 | App. C.3.1: ALFWorld y = "abstract representation of the final state" | `data_preprocess.py::_make_alfworld_row`: y = expert action list joined by "\n" | changes U for ALFWorld |
| D4 | Eq. 6 is the same for every node | `utility.py::compute_unified_u_i` flips the sign of the terminal node's U by correctness (score·tanh δ + (1−score)·tanh(−δ)); `unified.py` (canonical path) does not | which one the missing pyc used is unknown |
| D5 | GPQA OOT cell = Orchestrator design | `xml_policy.py::_normalize_dataset_orchestration` replaces **every** GPQA graph with a fixed 4-role canonical graph (two root solvers → evidence gate → option mapper). `_canonical_aime_graph` is defined but not called. | the GPQA column does not depend on the learned design; unclear whether baselines got the same override |
| D6 | Table 6: "same … optimization budget" | acc-only launcher: TOTAL_TRAINING_STEPS = 20 and CPU containment-EM reward. Main HotpotQA run: 40 steps and LLM-judge correctness. The additive ablation may have been trained off-policy by replay (`offline_additive_replay.py`). | ablation cells may not be like-for-like |
| D7 | J defined once (Eq. 2) | three different J templates: exp1 (system prompt + "\nAnswer:", 8000 chars / 8192 tokens), exp2 `HFQuantifier` (user = context, no system, 4096 tokens, left-truncated), exp3 (another system prompt, no truncation) | U values are not comparable across phases; use the template of the phase being reproduced |
| D8 | NLI entailment probability | `exp2/config.example.json` sets `entailment_label_id: 2`, but bge-m3-zeroshot-v2.0 has 2 labels (entailment = 0) → HFQuantifier raises ValueError. exp1/exp3 read id2label correctly. | set it to 0 |
| D9 | the Fig. 4 Editor prompt | `exp2/gate_main/prompts.py` is a shorter paraphrase | small |
| D10 | Table 5: 8 × H100 | comments mention H800, PPU, 4-GPU BCP evaluation | none on the numbers |
| D11 | sub-agent decoding not stated | temperature 1.0 (exp1 `model_config.json`) vs 0.7 (exp2 example config); orchestrator evaluation temperature 0.6 | sampling noise; see §5.4 |
| D12 | single result per cell | 11 checkpoints (exp1) or 10 (exp2) are saved and the sweep evaluates all of them on the test files; the selection rule is not given | see §8 Q1 |
| D13 | Editor protocol (C.3.2) | in exp2, `predict.py` falls back to KEEP on invalid output; training applies −0.25 | consistent with the paper |
| D14 | — | `reward_fusion.py` docstring: "expected_group_size … (8 for this run)", while the launchers force 16 | cosmetic |
| D15 | — | `run_bcp_full_train.sh` (training on BCP, batch 64, n = 8) exists although BCP is OOT in the paper | do not use it |
| D16 | Eq. 4/5 ancestor order not specified | exp1 sorts ancestors by node id (`sorted(...)`); exp2 uses topological order | small effect on J |
| D17 | — | in evaluation, the failed-workflow code repair is done by Qwen3-30B (`make_planner_call_fn(subagent)`); ALFWorld/SciWorld get a deterministic sequential fallback workflow | the executed MAS can differ from the Orchestrator's design |

---

## 5. Single-A800 plan

### 5.1 Ground rules and assumptions

- Hardware: 1 × A800 80 GB (Ampere, bf16). FP8 and AWQ checkpoints run only as weight-only kernels (W8A16 / W4A16 Marlin in vLLM); that is a numerical change, so it counts as a cut.
- **Host RAM ≥ 256 GB is assumed** for verl CPU offload of the Qwen3-8B full fine-tune (≈ 8.2B × 14 B ≈ 115 GB optimizer + master weights) plus the BM25 indexes. This needs to be confirmed.
- Disk: ≥ 1.5 TB free.
  - Each exp1 run saves 11 HF checkpoints × 16.4 GB ≈ 180 GB.
  - Five exp1-style runs ≈ 0.9 TB.
  - Models and data ≈ 0.4 TB.
- Required edits for one GPU:
  - `trainer.n_gpus_per_node=1`;
  - `SUB_AGENT_TP = ORCHESTRA_TP = SUBAGENT_TP = JUDGE_TP = 1`;
  - `MAS_GATE_ALLOW_NON_TP8=1`;
  - relax the evaluation "capacity contract" checks (`run_orchestra_eval.sh` hard-codes concurrency 256/64 and `SUBAGENT_GPU_MEMORY_UTILIZATION=0.76`).
  
  Keep the fresh-phase lifecycle (`MAS_GATE_EVAL_FRESH_PHASES=1`, `qwen_phase_service.py`): it runs design, execution, judge and NLI phases one at a time, so Qwen3-8B and Qwen3-30B bf16 never need to share the card. Because of this, **every open-weight model used by MAS-Gate itself (Qwen3-8B, Qwen3-30B-A3B, bge-m3, the five localizers) can run at the paper's precision on one A800; the problem is time, not memory.** The exceptions are the API editors and DeepSeek-V4-Flash (160 GB, does not fit).
- **GPU-hour estimates are planning numbers.** They come from assumed per-execution GPU-seconds (table below, ±2×) and must be re-derived after pilot P3.
  - Throughput assumptions: Qwen3-30B-A3B bf16 on one A800 ≈ 0.8–1.2k output tok/s (≈ 10 GB of KV is left after 61 GB of weights); FP8-Marlin ≈ 2.5–3.5k tok/s; prefill ≈ 10–15k tok/s.

| quantity (GPU-s per item) | bf16 (exact) | FP8 sub-agent + J (cut) |
|---|---|---|
| HotpotQA MAS execution (BM25 multi-turn) | 6 | 2.5 |
| BCP execution (≤ 5 retrieval rounds, long context) | 40 | 15 |
| DeepScaleR / AIME execution (≤ 8192 tok per node) | 15 | 6 |
| GPQA execution (4-role canonical graph) | 6 | 2.5 |
| ALFWorld episode | 12 | 5 |
| SciWorld episode | 15 | 6 |
| VitaBench task (+ user simulator + judge) | 40 | 15 |
| J + NLI quantification per trace | 1.5–2.5 | 1.0–1.5 |
| Orchestrator rollout (Qwen3-8B, ~500 tok XML) | 0.15 | 0.15 |
| Actor update per sample (8B full fine-tune, offload) | 0.35 | 0.35 |
| Phase swap (vLLM restart / sleep) per training step | ~10 min | ~10 min |
| Editor gate sample (vLLM-backed rewrite) / LoRA update per turn | 0.3 / 0.2 | 0.3 / 0.2 |

### 5.2 Plan, cheapest first

"Exact" = paper or code setting on one A800 (bf16, B = 256, n = 16, full schedule, all checkpoints). "Cut" = the minimal cut listed. Dependencies are given in the Deps column.

| # | item | run(s) | exact GPU-h | runs at exact setting? | minimal cut | cut GPU-h | how the cut may move the numbers | deps |
|---|---|---|---|---|---|---|---|---|
| 1 | P0 setup | env, data conversion (WW, AEGIS, HotpotQA, BCP decrypt + BM25, AIME/GPQA jsonl, ALFWorld/SciWorld/VitaBench), scorer rewrites, unit tests (`exp2`, `exp3` unittest) | ~2 | — | — | ~2 | — | — |
| 2 | Fig. 1(b) | `unified_quantify.py` on one of our own failed HotpotQA traces for the same question | 0.3 | **No**: the trace is not released | qualitative only (sign pattern and ordering) | 0.3 | cannot align the 6 values without the authors' trace | 1, (9) |
| 3 | E3-a risk scores | `mas_gate utility` (Qwen3-30B bf16, 81,920 ctx) + `risk` (bge NLI) on WW 184 + AEGIS 137 (~6k steps, ~30M prefill tokens) | 2–3 | **Yes** | — | 2–3 | A800 vs H100 kernels change logprobs at ~1e-3 nats; candidate order may swap on near-ties | 1 |
| 4 | Table 7 | `localize --profile qwen30 --arms direct mas_gate random shuffled --k 8` (WW) | 0.6 | **Yes** | — | 0.6 | greedy decoding: expect ±1–2 examples (vLLM nondeterminism, different GPU) | 3 |
| 5 | Figure 2 | `localize --profile qwen30/llama8 --arms direct mas_gate --k 2..10` (WW); 2 × (1 + 9) × 184 gens | 3–4 | **Yes** (Llama is gated: accept the licence) | — | 3–4 | same as #4 | 3 |
| 6 | Table 3 | `localize` × 5 profiles × {direct, mas_gate} × {WW k=8, AEGIS k=4}; 3,210 gens, max_num_seqs = 1. The Qwen30 / Llama WW arms are shared with #5. | 5–7 | **Yes**. Note: Qwen3.6-27B bf16 is 55.6 GB; Qwen3-30B-A3B at 81,920 ctx leaves ~8 GB KV (fits). | — | 5–7 | same as #4 | 3 |
| 7 | P3 calibration pilot | 50 tasks per benchmark through the rewritten exp1 harness (bf16 and FP8) + 2 GRPO steps at B = 8, n = 4 | ~4 | — | — | ~4 | gives the real s/exec to replace §5.1 | 1 + rewrite of 4.2-1 |
| 8 | Table 1, CoT & CoT-SC | single-agent Qwen3-30B-A3B (assumed backbone; see Q2) on the 7 test sets; CoT-SC n = 5 (assumed) | 6.5 + 26 | Partly (backbone and n not stated) | FP8 sub-agent | 3 + 12 | backbone choice dominates; sampling SE in §5.4 | 1 |
| 9 | Table 2, untrained-MAS references + Self-Refine + DyLAN + LLM-editor substitutes | frozen untrained Qwen3-8B Orchestrator (exp1 XML prompt) + Qwen3-30B on 6 test sets; Self-Refine (2 rounds), DyLAN (rounds 3, max_calls 8) | ~30 | **No** for the two API editors | DeepSeek-V4-Flash (160 GB, does not fit) and GPT-5.4-Mini (API) → **substitutes**: `Qwen/Qwen3.6-35B-A3B-FP8` and `Qwen/Qwen3-30B-A3B-Instruct-2507` as prompted editors; FP8 sub-agent | ~13 | the substitute rows are **not alignable**; expect them to differ in either direction | 1, 7 |
| 10 | Table 1, released-model baselines | ToolOrchestra `nvidia/Nemotron-Orchestrator-8B`; MAS-GPT `MASWorks/MAS-GPT-32B` (bf16 65.5 GB fits alone); MAS-Orchestra `ZixuanKe/harmony-*` (convert FSDP → HF) — each with the same Qwen3-30B sub-agents | ~20 | **Unknown** whether the paper retrained them on Qwen3-8B (Q2) | use the released checkpoints; FP8 sub-agent | ~9 | if the paper retrained them, numbers can differ a lot; label as "released-ckpt" | 1, 7 |
| 11 | Table 2, AgentPrune + AgentDropoutV2 | AgentPrune REINFORCE on training traces + eval; ADV2 indicator pool from training failures + eval | ~15 | Partly (pool and training data unspecified) | pool from 500 HotpotQA / DeepScaleR / ALFWorld training failures | ~8 | pool size and content drive ADV2 | 9 |
| 12 | Table 1, inference-time baselines | Skill-MAS (meta-skill evolution, `exp1/building` + linhh29/Skill_MAS), AOrchestra, AFlow (MCTS search, ~20 rounds per benchmark, optimizer = Qwen3-30B substitute) | ~60 | **No**: AFlow/AOrchestra optimizer LLMs not stated | 10 AFlow rounds; FP8 | ~25 | fewer AFlow rounds → lower AFlow cells | 1, 7 |
| 13 | Table 6, accuracy-only | `run_hotpotqa_acc_ablation_train.sh` as shipped (20 steps, B = 256, n = 16, CPU EM reward; no J / NLI / judge) + eval HotpotQA + BCP | ~150 | Yes, algorithmically | B = 64, n = 8, 20 steps, FP8 sub-agent | ~12 | fewer prompts per step → weaker policy; the comparison with Full is fair only if Full uses the same cut | 1, 4.2-1 |
| 14 | Table 2, Editor ×3 | references (10k / 10k / 4,032 tasks) + `gate_main.train` at 39 / 39 / 15 steps × 256 × 16, with the vLLM-sampler rewrite + benchmark scorers | ~920 (≫ with the shipped HF trainer) | Yes after the rewrite, but ~38 days | B = 64 tasks, 8 rollouts per gate, same step counts; references only for consumed tasks; FP8 sub-agent | ~61 | fewer episodes → noisier gate advantages; the Editor may learn "KEEP more"; expect a smaller gain over the untrained MAS | 1, 7, 9 |
| 15 | Table 1, MAS-Gate Orchestrator ×3 (Table 6 "Full" = the HotpotQA run) | `run_{hotpotqa,deepscaler,alfworld}_train.sh` with the reconstructed hydra args and the rewritten reward: 40 / 40 / 16 steps × 256 × 16 | ~1,450 (HotpotQA ~364, DeepScaleR ~819, ALFWorld ~264) | Yes, algorithmically (fresh-phase + offload) | B = 64, n = 8, same steps, FP8 sub-agent + J; keep full fine-tune (lora_rank 0), lr 1e-6, KL 0.001 | ~100 | 4× fewer prompts per step and noisier z-scores → smaller in-task gain, OOT transfer may vanish. Fallback if host RAM is short: LoRA r = 64 needs a higher lr (≈1e-5); this is a recipe change. | 1, 7, 4.2-1/3 |
| 16 | Table 6, additive | `run_hotpotqa_additive_ablation_train.sh` (online), or offline replay of #15's HotpotQA rollouts (`build_hotpotqa_offline_additive_replay.py` + `offline_additive_replay.py`) | ~364 online | Yes | offline replay of the #15-cut rollouts, or online at the #15 cut | ~10 (replay) / ~30 (online) | replay vs online is itself an open question (Q10) | 15 |
| 17 | checkpoint sweeps | evaluate base + 11 checkpoints (exp1) / 10 (exp2) per domain on the domain's test sets | ~120 | Yes | final + 2 intermediate checkpoints per run | ~13 | if the paper reports best-of-11 on test, final-only is biased low (~1–3 pts expected) | 14, 15 |
| 18 | Table 1/2/6 final evaluations of the MAS-Gate rows | 7 test sets (Table 1), 6 (Table 2), HotpotQA + BCP (Table 6 ×2) | ~25 | Yes (VitaBench simulator/judge unknown) | FP8 sub-agent; VitaBench user sim + judge = Qwen3-30B-A3B-Instruct-2507 (**substitute**) | ~10 | VITA column moves with the simulator/judge choice | 14–16 |

**Totals (estimates, ±2×).**

| tier | contents | GPU-h on one A800 | wall time |
|---|---|---|---|
| Exact | everything at the paper/code setting | **≈ 3,200** (range 1,600–6,500) | ≈ 135 days |
| Cut | every "minimal cut" above | **≈ 320** (range 160–650) | ≈ 13 days |
| Minimum viable | #1–#7 (all of Tables 3/7 and Fig. 2, exact) + HotpotQA-only slice (#13, #15-HotpotQA, #16 replay, HotpotQA/BCP columns of #8–#10, #14-HotpotQA) | **≈ 120** | ≈ 5 days |

Suggested order: execute 1 → 7 exactly (≈ 20 GPU-h, fully alignable), then the HotpotQA slice, then DeepScaleR and ALFWorld.

### 5.3 Cuts that change semantics (always label the row)

| cut | where | expected direction |
|---|---|---|
| Open editor in place of DeepSeek-V4-Flash / GPT-5.4-Mini | Table 2 rows 1–2 | unknown; not alignable |
| VitaBench user simulator / judge = open model | Table 1 VITA column | unknown; VitaBench's own defaults are GPT-4.1 (user) and Claude-3.7-Sonnet (judge) |
| Released baseline checkpoints instead of retraining | Table 1 training-time rows | unknown |
| AFlow / AOrchestra optimizer = Qwen3-30B | Table 1 inference-time rows | likely lower than with a frontier optimizer |
| FP8-Marlin sub-agent / J scorer | all exp1/exp2 rows | within sampling noise for accuracy; small shift in U |
| B/n reduction | Tables 1, 2, 6 MAS-Gate rows | lower gains |
| Final-checkpoint reporting | Tables 1, 2, 6 | lower if the paper selected on test |

### 5.4 Tolerance for "aligned"

Sampled tables (1, 2, 6) are single runs. The binomial SE at the reported accuracy is:

| ALFW n=312 | SciW n=300 | VITA n=100 | HotpotQA n=200 | BCP n=168 | AIME n=57 | GPQA n=198 |
|---|---|---|---|---|---|---|
| 2.8 | 2.2 | 5.0 | 3.2 | 2.7 | 6.6 | 3.5 |

All values are pp, computed at the MAS-Gate cell's accuracy. Call a cell aligned if |diff| ≤ 2 SE. Better: run 3 seeds of evaluation sampling (orchestrator temperature 0.6, sub-agent temperature 1.0) and compare means.

Greedy tables (3, 7, Fig. 2): aligned if |diff| ≤ 2 examples (WW: 1.09 pp; AEGIS: 1.46 pp). The signs of Δ must match.

---

## 6. Download list

Sizes and licences come from the HF/GitHub pages (checked 2026-12-02); "≈" = params × bytes.

| item | id / URL | size | licence | gated | needed for |
|---|---|---|---|---|---|
| Qwen3-8B | `Qwen/Qwen3-8B` | 16.4 GB | apache-2.0 | no | Orchestrator, Editor |
| Qwen3-30B-A3B-Instruct-2507 | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 61.1 GB | apache-2.0 | no | sub-agent, J, judge, localizer |
| (cut) FP8 variant | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` | ≈31.2 GB | apache-2.0 | no | throughput cut |
| bge-m3-zeroshot-v2.0 | `MoritzLaurer/bge-m3-zeroshot-v2.0` | 1.14 GB (`model.safetensors` only; full repo 3.45 GB with onnx/) | MIT | no | NLI R_ij |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` | ≈9.3 GB | apache-2.0 | no | localizer (multimodal; text-only use) |
| Qwen3.6-27B | `Qwen/Qwen3.6-27B` | ≈55.6 GB | apache-2.0 | no | localizer (dense, multimodal) |
| Mistral-Small-3.2-24B | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | ≈48 GB per weight copy (repo 96 GB has two copies; fetch the `consolidated` *or* the HF shards — the code uses `load_format=hf`, so take the HF shards plus the tokenizer files for `tokenizer_mode=mistral`) | apache-2.0 | no | localizer |
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | ≈16.1 GB (HF shards; skip `original/`) | Llama 3.1 Community | **yes (manual approval)** | localizer |
| Nemotron-Orchestrator-8B | `nvidia/Nemotron-Orchestrator-8B`; code github.com/NVlabs/ToolOrchestra | 32.8 GB (F32) | NVIDIA License (research) / code Apache-2.0 | no | ToolOrchestra baseline |
| MAS-GPT-32B | `MASWorks/MAS-GPT-32B`; github.com/MASWorks/MAS-GPT | 65.5 GB | "other" / no code licence shown | no | MAS-GPT baseline |
| MAS-Orchestra | github.com/SalesforceAIResearch/MAS-Orchestra; checkpoints `ZixuanKe/harmony-*` (raw verl FSDP + optimizer) | ≈91 GB each | code Apache-2.0; checkpoints none declared | no | MAS-Orchestra baseline (only the needed domains) |
| (cut) open LLM-editor | `Qwen/Qwen3.6-35B-A3B-FP8` | ≈37.5 GB | apache-2.0 | no | substitute for the DeepSeek-V4-Flash / GPT-5.4-Mini rows |
| (not used) | `deepseek-ai/DeepSeek-V4-Flash` | 159.6 GB | MIT | no | does not fit on one A800; listed for reference |
| HotpotQA | `hotpotqa/hotpot_qa` | ≈0.41 GB | CC BY-SA 4.0 | no | train/test + BM25 corpus (Q4) |
| BrowseComp-Plus | `Tevatron/browsecomp-plus` (2.80 GB), `Tevatron/browsecomp-plus-corpus` (3.26 GB), `Tevatron/browsecomp-plus-indexes` bm25 subset (2.17 GB); github.com/texttron/BrowseComp-Plus | ≈8.2 GB | MIT | not gated; queries encrypted (decrypt script) | BCP |
| DeepScaleR | `agentica-org/DeepScaleR-Preview-Dataset` | 21.5 MB | MIT | no | training |
| AIME 2024 / 2025 | `HuggingFaceH4/aime_2024` (30), `opencompass/AIME2025` (15 + 15) | KB | none declared / MIT | no | AIME test (57 of 60) |
| GPQA | `Idavidrein/gpqa` (diamond 198) | 7.1 MB | CC BY 4.0 | **yes (auto; no-reveal clause)** | GPQA test |
| ALFWorld | github.com/alfworld/alfworld, `pip install alfworld` 0.4.2, `alfworld-download` | ≈321 MB | MIT (Fast Downward GPL-3.0) | no | training + test |
| ScienceWorld | github.com/allenai/ScienceWorld, `pip install scienceworld` 1.2.3 | 7.3 MB (+ Java ≥ 1.8) | Apache-2.0 | no | SciW test |
| VitaBench | github.com/meituan-longcat/vitabench, `meituan-longcat/VitaBench` | 0.66 MB | MIT | no | VITA test |
| Who&When | `Kevin355/Who_and_When` (126 + 58); github.com/mingyin1/Agents_Failure_Attribution | ≈5 MB | MIT (GitHub) | no | Tables 3, 7, Fig. 2 |
| AEGIS | `Fancylalala/AEGIS` (test 600); github.com/kfq20/AEGIS | 232 MB (test file 15.6 MB) | MIT | no | Table 3 |
| MAS-Gate code | github.com/linhh29/MAS_Gate (bundles verl 0.9.0.dev in `exp1/verl`) | small | Apache-2.0 | no | all |
| verl (upstream, if the bundled copy breaks) | github.com/volcengine/verl (latest v0.9.1) | — | Apache-2.0 | no | exp1 |
| Skill-MAS | github.com/linhh29/Skill_MAS | — | Apache-2.0 | no | baseline |
| AFlow | github.com/FoundationAgents/AFlow | — | MIT | no | baseline |
| AOrchestra | github.com/FoundationAgents/AOrchestra | — | Apache-2.0 | no | baseline |
| DyLAN / AgentPrune / AgentDropoutV2 / Self-Refine | SALT-NLP/DyLAN (MIT); yanweiyue/AgentPrune (no licence); TonySY2/AgentDropoutV2 (now redirects to MASRubric; no licence shown); madaan/self-refine (Apache-2.0) | — | as listed | no | reference only; exp2 ships its own compact versions |
| Pyserini (BM25) | pip `pyserini` (Java 21) | — | Apache-2.0 | no | HotpotQA/BCP retrieval |
| (optional, not in paper) | `Skywork/Skywork-Reward-V2-Qwen3-8B` | ≈15.1 GB | apache-2.0 | no | skip |

Required set for the exact plan: Qwen3-8B, Qwen3-30B-A3B-Instruct-2507, bge-m3, the four other localizers, and all datasets ≈ 210 GB. Add ≈ 220 GB with the baseline checkpoints (Nemotron-Orchestrator, MAS-GPT-32B, one or two MAS-Orchestra checkpoints).

---

## 7. Alignment templates

Leave **ours** empty until a run finishes. diff = ours − reported. In the note column, "k/n" is the implied count to match, and "SUB" marks a substitute row that is not alignable.

### 7.1 Table 1

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| CoT / ALFW | 37.18 | | | 116/312 |
| CoT / SciW | 1.26 | | | metric undefined (non-count) |
| CoT / VITA | 29.19 | | | metric undefined |
| CoT / HotpotQA | 50.00 | | | 100/200 |
| CoT / BCP | 11.31 | | | 19/168 |
| CoT / AIME | 28.07 | | | 16/57 |
| CoT / GPQA | 48.99 | | | 97/198 |
| CoT / Avg | 29.43 | | | mean of 7 |
| CoT-SC / ALFW | 32.05 | | | 100/312 |
| CoT-SC / SciW | 1.07 | | | |
| CoT-SC / VITA | 28.23 | | | |
| CoT-SC / HotpotQA | 54.00 | | | 108/200 |
| CoT-SC / BCP | 8.33 | | | 14/168 |
| CoT-SC / AIME | 29.82 | | | 17/57 |
| CoT-SC / GPQA | 52.02 | | | 103/198 |
| CoT-SC / Avg | 29.36 | | | |
| AFlow / ALFW | 31.09 | | | 97/312 |
| AFlow / SciW | 3.90 | | | |
| AFlow / VITA | 23.54 | | | |
| AFlow / HotpotQA | 46.50 | | | 93/200 |
| AFlow / BCP | 12.50 | | | 21/168 |
| AFlow / AIME | 15.79 | | | 9/57 |
| AFlow / GPQA | 33.84 | | | 67/198 |
| AFlow / Avg | 23.88 | | | |
| AOrchestra / ALFW | 57.05 | | | 178/312 |
| AOrchestra / SciW | 8.93 | | | |
| AOrchestra / VITA | 9.18 | | | |
| AOrchestra / HotpotQA | 48.00 | | | 96/200 |
| AOrchestra / BCP | 12.50 | | | 21/168 |
| AOrchestra / AIME | 40.35 | | | 23/57 |
| AOrchestra / GPQA | 57.07 | | | 113/198 |
| AOrchestra / Avg | 33.30 | | | |
| Skill-MAS / ALFW | 28.21 | | | 88/312 |
| Skill-MAS / SciW | 5.25 | | | |
| Skill-MAS / VITA | 13.55 | | | |
| Skill-MAS / HotpotQA | 54.00 | | | 108/200 |
| Skill-MAS / BCP | 8.93 | | | 15/168 |
| Skill-MAS / AIME | 19.30 | | | 11/57 |
| Skill-MAS / GPQA | 48.99 | | | 97/198 |
| Skill-MAS / Avg | 25.46 | | | |
| MAS-GPT / ALFW | 53.53 | | | 167/312 |
| MAS-GPT / SciW | 14.81 | | | |
| MAS-GPT / VITA | 7.52 | | | |
| MAS-GPT / HotpotQA | 51.00 | | | 102/200 |
| MAS-GPT / BCP | 11.31 | | | 19/168 |
| MAS-GPT / AIME | 24.56 | | | 14/57 |
| MAS-GPT / GPQA | 54.04 | | | 107/198 |
| MAS-GPT / Avg | 30.97 | | | |
| ToolOrchestra / ALFW | 37.50 | | | 117/312 |
| ToolOrchestra / SciW | 7.69 | | | |
| ToolOrchestra / VITA | 10.98 | | | |
| ToolOrchestra / HotpotQA | 37.50 | | | 75/200 |
| ToolOrchestra / BCP | 3.57 | | | 6/168 |
| ToolOrchestra / AIME | 12.28 | | | 7/57 |
| ToolOrchestra / GPQA | 36.36 | | | 72/198 |
| ToolOrchestra / Avg | 20.84 | | | |
| MAS-Orchestra / ALFW | 14.42 | | | 45/312 |
| MAS-Orchestra / SciW | 2.33 | | | |
| MAS-Orchestra / VITA | 22.22 | | | |
| MAS-Orchestra / HotpotQA | 51.00 | | | 102/200 |
| MAS-Orchestra / BCP | 9.52 | | | 16/168 |
| MAS-Orchestra / AIME | 21.05 | | | 12/57 |
| MAS-Orchestra / GPQA | 41.41 | | | 82/198 |
| MAS-Orchestra / Avg | 23.14 | | | |
| MAS-Gate / ALFW | 57.69 | | | 180/312 |
| MAS-Gate / SciW | 18.27 | | | |
| MAS-Gate / VITA | 45.29 | | | |
| MAS-Gate / HotpotQA | 69.50 | | | 139/200 |
| MAS-Gate / BCP | 13.69 | | | 23/168 |
| MAS-Gate / AIME | 47.37 | | | 27/57 |
| MAS-Gate / GPQA | 61.11 | | | 121/198; canonical GPQA graph (D5) |
| MAS-Gate / Avg | 44.70 | | | |

### 7.2 Table 2

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| DeepSeek-V4-Flash / ALFW | 34.94 | | | SUB; 109/312 |
| DeepSeek-V4-Flash / SciW | 7.33 | | | SUB; 22/300 |
| DeepSeek-V4-Flash / HotpotQA | 62.00 | | | SUB; 124/200 |
| DeepSeek-V4-Flash / BCP | 11.31 | | | SUB; 19/168 |
| DeepSeek-V4-Flash / AIME | 31.58 | | | SUB; 18/57 |
| DeepSeek-V4-Flash / GPQA | 54.04 | | | SUB; 107/198 |
| DeepSeek-V4-Flash / Avg | 33.53 | | | SUB |
| GPT-5.4-Mini / ALFW | 37.50 | | | SUB; 117/312 |
| GPT-5.4-Mini / SciW | 5.67 | | | SUB; 17/300 |
| GPT-5.4-Mini / HotpotQA | 57.50 | | | SUB; 115/200 |
| GPT-5.4-Mini / BCP | 9.52 | | | SUB; 16/168 |
| GPT-5.4-Mini / AIME | 35.09 | | | SUB; 20/57 |
| GPT-5.4-Mini / GPQA | 59.09 | | | SUB; 117/198 |
| GPT-5.4-Mini / Avg | 34.06 | | | SUB |
| Self-Refine / ALFW | 48.40 | | | 151/312 |
| Self-Refine / SciW | 13.67 | | | 41/300 |
| Self-Refine / HotpotQA | 58.00 | | | 116/200 |
| Self-Refine / BCP | 5.36 | | | 9/168 |
| Self-Refine / AIME | 38.60 | | | 22/57 |
| Self-Refine / GPQA | 55.05 | | | 109/198 |
| Self-Refine / Avg | 36.51 | | | |
| AgentDropoutV2 / ALFW | 53.21 | | | 166/312 |
| AgentDropoutV2 / SciW | 17.00 | | | 51/300 |
| AgentDropoutV2 / HotpotQA | 69.00 | | | 138/200 |
| AgentDropoutV2 / BCP | 9.52 | | | 16/168 |
| AgentDropoutV2 / AIME | 42.11 | | | 24/57 |
| AgentDropoutV2 / GPQA | 63.64 | | | 126/198 |
| AgentDropoutV2 / Avg | 42.41 | | | |
| DyLAN / ALFW | 55.77 | | | 174/312 |
| DyLAN / SciW | 16.67 | | | 50/300 |
| DyLAN / HotpotQA | 72.50 | | | 145/200 |
| DyLAN / BCP | 12.50 | | | 21/168 |
| DyLAN / AIME | 43.86 | | | 25/57 |
| DyLAN / GPQA | 63.64 | | | 126/198 |
| DyLAN / Avg | 44.16 | | | |
| AgentPrune / ALFW | 51.28 | | | 160/312 |
| AgentPrune / SciW | 9.34 | | | 28/300 = 9.33 (printed 9.34) |
| AgentPrune / HotpotQA | 70.00 | | | 140/200 |
| AgentPrune / BCP | 10.12 | | | 17/168 |
| AgentPrune / AIME | 31.58 | | | 18/57 |
| AgentPrune / GPQA | 61.11 | | | 121/198 |
| AgentPrune / Avg | 38.91 | | | |
| Editor / ALFW | 59.62 | | | 186/312 |
| Editor / SciW | 22.33 | | | 67/300 |
| Editor / HotpotQA | 75.50 | | | 151/200 |
| Editor / BCP | 15.48 | | | 26/168 |
| Editor / AIME | 49.12 | | | 28/57 |
| Editor / GPQA | 65.15 | | | 129/198 |
| Editor / Avg | 47.87 | | | |

### 7.3 Table 3

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Qwen3-30B-A3B / WW Direct | 33.70 | | | 62/184 |
| Qwen3-30B-A3B / WW +MAS-Gate | 37.50 | | | 69/184 |
| Qwen3-30B-A3B / WW Δ | +3.80 | | | |
| Qwen3-30B-A3B / AEGIS Direct | 43.07 | | | 59/137 |
| Qwen3-30B-A3B / AEGIS +MAS-Gate | 43.80 | | | 60/137 |
| Qwen3-30B-A3B / AEGIS Δ | +0.73 | | | |
| Qwen3.5-4B / WW Direct | 34.24 | | | 63/184 |
| Qwen3.5-4B / WW +MAS-Gate | 35.87 | | | 66/184 |
| Qwen3.5-4B / WW Δ | +1.63 | | | |
| Qwen3.5-4B / AEGIS Direct | 34.31 | | | 47/137 |
| Qwen3.5-4B / AEGIS +MAS-Gate | 40.15 | | | 55/137 |
| Qwen3.5-4B / AEGIS Δ | +5.84 | | | |
| Qwen3.6-27B / WW Direct | 40.76 | | | 75/184 |
| Qwen3.6-27B / WW +MAS-Gate | 39.67 | | | 73/184 |
| Qwen3.6-27B / WW Δ | −1.09 | | | |
| Qwen3.6-27B / AEGIS Direct | 52.55 | | | 72/137 |
| Qwen3.6-27B / AEGIS +MAS-Gate | 54.01 | | | 74/137 |
| Qwen3.6-27B / AEGIS Δ | +1.46 | | | |
| Mistral-Small-3.2-24B / WW Direct | 30.98 | | | 57/184 |
| Mistral-Small-3.2-24B / WW +MAS-Gate | 32.07 | | | 59/184 |
| Mistral-Small-3.2-24B / WW Δ | +1.09 | | | |
| Mistral-Small-3.2-24B / AEGIS Direct | 50.36 | | | 69/137 |
| Mistral-Small-3.2-24B / AEGIS +MAS-Gate | 51.82 | | | 71/137 |
| Mistral-Small-3.2-24B / AEGIS Δ | +1.46 | | | |
| Llama-3.1-8B / WW Direct | 21.20 | | | 39/184 |
| Llama-3.1-8B / WW +MAS-Gate | 26.63 | | | 49/184 |
| Llama-3.1-8B / WW Δ | +5.43 | | | |
| Llama-3.1-8B / AEGIS Direct | 38.69 | | | 53/137 |
| Llama-3.1-8B / AEGIS +MAS-Gate | 40.15 | | | 55/137 |
| Llama-3.1-8B / AEGIS Δ | +1.46 | | | |

### 7.4 Figure 2

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Qwen3-30B-A3B / k=2 | 34.78 | | | 64/184 |
| Qwen3-30B-A3B / k=3 | 34.24 | | | 63/184 |
| Qwen3-30B-A3B / k=4 | 34.24 | | | 63/184 |
| Qwen3-30B-A3B / k=5 | 35.87 | | | 66/184 |
| Qwen3-30B-A3B / k=6 | 34.78 | | | 64/184 |
| Qwen3-30B-A3B / k=7 | 36.41 | | | 67/184 |
| Qwen3-30B-A3B / k=8 | 37.50 | | | 69/184 (= Table 3) |
| Qwen3-30B-A3B / k=9 | 37.50 | | | 69/184 |
| Qwen3-30B-A3B / k=10 | 37.50 | | | 69/184 |
| Qwen3-30B-A3B / Direct | 33.70 | | | 62/184 |
| Llama-3.1-8B / k=2 | 23.91 | | | 44/184 |
| Llama-3.1-8B / k=3 | 25.54 | | | 47/184 |
| Llama-3.1-8B / k=4 | 26.09 | | | 48/184 |
| Llama-3.1-8B / k=5 | 26.63 | | | 49/184 |
| Llama-3.1-8B / k=6 | 25.00 | | | 46/184 |
| Llama-3.1-8B / k=7 | 25.00 | | | 46/184 |
| Llama-3.1-8B / k=8 | 26.63 | | | 49/184 (= Table 3) |
| Llama-3.1-8B / k=9 | 27.17 | | | 50/184 |
| Llama-3.1-8B / k=10 | 28.26 | | | 52/184 |
| Llama-3.1-8B / Direct | 21.20 | | | 39/184 |

### 7.5 Table 6

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Full MAS-Gate / HotpotQA | 69.50 | | | 139/200 (same run as Table 1) |
| Full MAS-Gate / BCP | 13.69 | | | 23/168 |
| Additive impact / HotpotQA | 66.50 | | | 133/200; online or replay? |
| Additive impact / BCP | 11.90 | | | 20/168 |
| Accuracy-only / HotpotQA | 64.50 | | | 129/200; 20 vs 40 steps (D6) |
| Accuracy-only / BCP | 9.52 | | | 16/168 |
| derived: fused − acc-only, HotpotQA | 5.00 | | | |
| derived: fused − acc-only, BCP | 4.17 | | | |
| derived: mean gain | 4.59 | | | |

### 7.6 Table 7

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| Direct LLM | 33.70 | | | 62/184 |
| + Random Top-8 | 34.78 | | | 64/184; control_seed 20260923 |
| + MAS-Gate (shuffled) | 35.33 | | | 65/184 |
| + MAS-Gate | 37.50 | | | 69/184 |

### 7.7 Figure 1(b)

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| I_1 | 0.6920 | | | trace not released |
| I_2 | −0.8675 | | | |
| I_3 | −0.2880 | | | |
| I_4 | −0.8869 | | | |
| I_5 | −0.8369 | | | |
| I_6 | −0.2370 | | | |

### 7.8 Settings alignment (Tables 4, 5)

| cell | reported | ours | diff | note |
|---|---|---|---|---|
| ALFWorld train / test | 4032 / 312 | | | official 3553 / 140+134 |
| SciWorld test | 300 | | | |
| VitaBench test | 100 | | | |
| HotpotQA train / test | 10000 / 200 | | | seed = 0 subset |
| BCP test | 168 | | | of 830 |
| DeepScaleR train | 10000 | | | of 40,315 |
| AIME test | 57 | | | of 60 |
| GPQA-Diamond test | 198 | | | |
| Who&When | 184 | | | 126 + 58 |
| AEGIS | 137 | | | of 600 |
| train batch / group / mini-batch | 256 / 16 / 256 | | | |
| micro-batch / logprob micro-batch per GPU | 2 / 4 | | | |
| max prompt / response | 15,000 / 8,192 | | | |
| lr / PPO epochs / clip / KL / grad clip | 1e-6 / 1 / 0.2 / 0.001 / 1.0 | | | |
| max concurrency | 1,024 | | | |
| GPUs | 8 × H100 | | | ours 1 × A800 |
| Editor LoRA r / α / dropout | 64 / 32 / 0 | | | |
| β / λ / invalid reward | 0.1 / 1.0 / −0.25 | | | |
| action costs (annot, guide, retry, insert, backtrack) | 0.03, 0.03, 0.08, 0.10, 0.12 | | | |
| max extra node executions / non-Keep edits | 4 / 1 | | | |
| k (WW / AEGIS) | 8 / 4 | | | |
| localizer temperature / max tokens / context | 0 / 256 / 81,920 | | | |

---

## 8. Open questions and ambiguities that affect reproduction

1. **Reported checkpoint.** exp1 saves 11 checkpoints and exp2 10 per run, and `eval_checkpoint_sweep.py` evaluates the base model and every checkpoint on the test files. The paper does not say which checkpoint is reported. The Table 4 caption ("never used to update or select" for OOT) suggests selection on the in-task test sets.
2. **Baseline backbones and configs (Table 1).**
   - CoT / CoT-SC: which LLM (Qwen3-30B-A3B or Qwen3-8B)? How many CoT-SC samples?
   - AFlow, AOrchestra: optimizer/executor LLMs and search budget?
   - MAS-GPT, ToolOrchestra, MAS-Orchestra: retrained on Qwen3-8B and these sources, or released checkpoints?
   - Do all baselines go through the same harness (dataset-specific hints in `build.py`, code repair by Qwen3-30B, deterministic ALFWorld/SciWorld fallback, GPQA canonical graph)?
3. **SciWorld and VitaBench metrics.** The Table 1 SciW and VITA cells are not integer counts over 300 and 100, while Table 2 SciW cells are. Is Table 1 SciW a mean ScienceWorld score? Is VITA a rubric-fraction mean or avg@k? Which LLMs act as VitaBench user simulator and judge (Fig. 7)?
4. **Split construction.**
   - ALFWorld 4032 train / 312 test vs the official 3553 / 274.
   - SciWorld: which 300 variations.
   - VitaBench: which 100 tasks (domain?).
   - HotpotQA: which 10k ("seed=0") train subset, which 200 test questions (dev distractor?), and the BM25 corpus (fullwiki abstracts vs pooled distractor paragraphs).
   - BCP: which 168 of 830 (the code has a BCP train/test split).
   - DeepScaleR: which 10k of 40,315.
   - AIME: which 3 of the 60 2024+2025 problems were removed.
   - GPQA: A–D option order / shuffle seed.
5. **Reward form (D1).** Eq. 10 is a raw sum; the code optimises a per-group z(dense) + z(correct), followed by GRPO normalisation. Which one produced the reported numbers? The code is authoritative only if the missing pyc is consistent with it.
6. **Terminal-node utility (D4).** Does the reward use the correctness-flipped terminal U in `utility.py` or plain tanh(δ) as in `unified.py`? This lives in the missing pyc.
7. **ALFWorld reference y (D3).** The paper says final-state abstraction; the code joins the expert actions.
8. **J template / context truncation (D7, D16).** Three different templates across phases; exp1 sorts ancestors by id and caps the context at 8000 chars.
9. **GPQA canonical graph (D5).** The trained Orchestrator's GPQA design is discarded at evaluation. Was this also done for training-time and inference-time baselines? It is the main driver of the GPQA OOT column.
10. **Table 6 budget (D6).** Was accuracy-only trained for 20 steps (launcher) or 40 (main), and with EM-containment or LLM-judge correctness? Was additive impact trained online or by offline replay of the main run's rollouts?
11. **Table 2 frozen MAS.** Planner = the exp1 XML prompt or the exp2 generic `PLANNER_PROMPT`? Worker temperature 1.0 or 0.7? Is the planned graph sampled or greedy (exp2 planner uses temperature 0)? Which Editor checkpoint is reported?
12. **Table 2 LLM editors.** Temperature 0.0 (`strong_llm_editor.py`) or 1.0 (`model_config.json`, DashScope endpoint)? Which model snapshot is behind `deepseek-v4-flash` (that alias is now served by V4.1-Flash-1017)?
13. **Table 2 baseline inputs.** AgentDropoutV2 failure-indicator pool (source, size, top_k = 5 default); AgentPrune training examples and epochs; DyLAN roles and survivors; Self-Refine rounds.
14. **Seeds and variance.** Every cell is a single stochastic run (orchestrator temperature 0.6, sub-agent temperature 1.0) with no seed list. Only exp3 is deterministic.
15. **Skill-MAS row.** E.1 calls the untrained Orchestra "Skill-MAS". Is the Skill-MAS row the untrained Qwen3-8B Orchestrator with a Skill-MAS meta-skill, or the original Skill-MAS system (and with which LLM)?
16. **Editor episode accounting.** Does Ī(τ^a) include inserted VERIFY/BRIDGE/SUPPLEMENT nodes? How are the 4 extra node calls counted for BACKTRACK with many descendants (the code raises "extra node call budget exceeded")?
17. **Figure 1(b) trace** is not released. Is a trace JSON available from the authors?
18. **exp2 `entailment_label_id`** is 2 in the example config (invalid for bge-m3-zeroshot-v2.0). Which value was used in the paper runs?
19. **Table 2 AgentPrune SciW** is printed 9.34, but 28/300 = 9.33. Typo or a different denominator?
20. **Hardware.** Table 5 says 8 × H100; the code references H800/PPU, and BCP evaluation on 4 GPUs. A different vLLM version / hardware changes greedy outputs slightly; this matters only for exp3 tolerance.
