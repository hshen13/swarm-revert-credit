# FastCodeGeass, phase 1: reproduce, inventory, pilot

## 0. The project

A recursive self-improvement (RSI) loop proposes a modification to a system built around a language model (a new
prompt, a memory entry, a workflow, a change to the harness code, a fine-tuning recipe), runs an expensive
evaluation, and keeps the modification if the score rises. FastCodeGeass asks a language model to predict the
outcome of the modification without running it, and compares the prediction with the measured outcome.

Two questions:
1. **Self against other.** Is a model more accurate when the modification acts on itself than when it acts on
   another model? Six models, each as target and as predictor: a 6 x 6 matrix with the controls of
   `lit/C_self_vs_other.md`.
2. **Accuracy against cost.** How accurate can the prediction be made, and at what share of the cost of running
   the evaluation? The user's target is about 90% decision accuracy at about 1/100 of the experiment time. The
   result is whatever is measured.

End deliverables of the whole project: a paper, released code, six models, several RSI methods, each with
ablations. The order set by the user: find the related papers (done, `lit/`), reproduce them, then improve.

Phase 1 is the reproduction, an inventory of released ground truth, and a small pilot of our own runs. It ends
with `REPORT.md`; the main line then writes and locks the plan of the main study. No confirmatory claim comes out
of phase 1.

## 1. Read first

`COMMON.md` every round. The reports `lit/A_outcome_prediction.md`, `lit/B_rsi_methods.md` and
`lit/C_self_vs_other.md` were read in the first rounds: consult them when a task needs a fact, do not reread
them every round. The ids in them were verified by the main line; you do not check citations. If a repository contradicts a report,
write it to `QUESTIONS.md`.

## 2. Models

Six local models, pinned in `/workspace/arr_sd_shared/MODEL_POOL.json`, with serving settings that the SD4 smoke
tests already established (`/workspace/arr_sd_shared/smoke_cfg/`, the four SD4 workspaces are readable):

| key | repository | note |
|---|---|---|
| qwen38 | Qwen/Qwen3.8-27B | |
| nemotron35 | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | answers tersely by default |
| granite30 | ibm-granite/granite-4.2-30b | same family as granite8 |
| granite8 | ibm-granite/granite-4.2-8b | same family as granite30 |
| mimo9 | XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B | distilled from a Qwen model: record the relation |
| minicpm5 | openbmb/MiniCPM5-2B | smallest |

If one of them cannot do a task at all (for example no usable tool calling), report it; do not swap it.

## 3. Tasks, in this order of priority

CPU work never waits for the GPU. Queue a GPU job as soon as one is ready.

### R1. "Can LLMs predict the outcomes of machine learning experiments?" (arXiv 2610.22599)
Repository `github.com/autolab-ai/EV-estimation` (MIT): `data/ideas.jsonl`, `data/predictions.jsonl`,
`data/implementer_swap.jsonl`, `prompts/`.
- **R1a (CPU).** Recompute the paper's numbers from the released predictions: R^2 and slope of predicted against
  actual change per predictor (paper: R^2 0.49, 0.41, 0.38, 0.18, 0.13), direction accuracy (82, 78, 76, 72, 69%),
  per-task R^2, the own-idea residual (+0.01 sigma, interval -0.06 to +0.08). Table: paper value, recomputed
  value, difference. State which ideas the 269 analysed ones are.
- **R1b (GPU).** The six local models as predictors with the released prompts unchanged, main context setting
  (task, current code and score, idea, diff). Thinking off; and thinking on with a fixed token cap for the models
  that have a thinking mode. Same metrics as R1a plus those of COMMON section 4. Log cost per prediction.
- **R1c (CPU, new analysis on released data).** Three predictors are also idea writers. Compute accuracy, not
  bias, on own-written against other-written ideas: absolute error in sigma units, direction accuracy, R^2. Fit
  error ~ predictor + writer + self with a bootstrap over ideas. This is self in the sense of authorship; say so.
- The extension in which our models write and implement ideas needs Kaggle data: not in phase 1.

### R2. "Predict Before You Modify" (arXiv 2610.13991), Improvement Dynamics Model on HyperAgents
Code at `anonymous.4open.science/r/Predictive-self-evolution` (licence of HyperAgents, CC BY-NC-SA 4.0: research
use, never copied into `code/`). Save a snapshot with a file list and hashes at once; an anonymous repository can
disappear.
- **R2a (CPU).** Run the released forecast analysis on the released records (`python -B -m experiments.forecast
  results`) and compare with the paper: candidate forecasters better in 19 of 28 comparisons; final forecaster 8.7
  to 24.4% lower task-level loss than the initial one.
- **R2b (CPU, then GPU).** Inventory of the released records: do they hold, per generation, the diff, the
  forecast and the observed per-task outcome? If yes, build an offline replay: the six local models forecast the
  per-task outcome classes of the released modifications with the paper's initial forecaster prompt. Report
  multiclass Brier loss as the paper does, and what the paper does not report: accuracy, AUROC, majority and
  parent-outcome baselines, and the no-diff ablation.
- **R2c (report only).** This server has no Docker. State exactly which parts of an online run need a container,
  per domain (Polyglot coding, paper review, math grading, robotics), and which domain could run under the
  runner of COMMON section 3. Do not start an online run in phase 1.

### R3. "Can We Predict Before Executing Machine Learning Agents?" (arXiv 2601.05930)
Hugging Face `zjunlp/PredictBeforeExecute` (MIT), pairs of ML solutions with the better one known. A seeded sample
of 1,000 pairs stratified by task (or the paper's test split if it defines one), the paper's prompt, the six local
models; compare with the open-weight numbers the paper reports. Lower priority than R1, R2 and R4.

### R4. Inventory of released self-improvement trajectories, and bank v0
Sources listed in `lit/B_rsi_methods.md` ("Released trajectories"): the DGM logs (Polyglot archive first), the
ancillary files of arXiv 2610.14662 (small open-weight models editing their own playbooks, GEPA on Qwen3-4B), the
ADAS archives, the autoresearch archives on Hugging Face, EV-estimation, the GEPA artifact, the AFlow raw data.
The HyperAgents archive is 16 GB: ask first.
- A datasheet per source: licence, redistribution, proposer model, target model, number of modifications,
  artefact type (prompt, playbook entry, workflow, code diff, recipe), outcome granularity (aggregate or per task),
  repeats, base rate of improvement, size of the changes against the spread between repeats where known.
- One schema for all of them in `data/bank_v0/` (one record: source, proposer, target, parent state and score,
  modification artefact, outcome, per-task outcomes if any, cost fields if any).
- **Offline benchmark v0 (GPU).** On the sources with an artefact and a real outcome, the six local models predict
  the direction and the size of the change, with one fixed prompt written on a development split. Baselines:
  majority, parent-score-only regressor, a text-only classifier on the artefact with cross-validation by run.
  This is prediction about other models' systems only; it gives the reference level for the main study.

### P. Pilot of our own ground truth (after R1b is queued; GPU share at most 18 h)
Purpose: the numbers that decide the design of the main study. Not a result.
- Two methods: GEPA (prompt level, `github.com/gepa-ai/gepa`, MIT) and Meta^n (harness code,
  `github.com/minnesotanlp/meta-n`, MIT). Two models: qwen38 and granite8. In every run the model proposes
  modifications for the system it runs in (proposer = target).
- Benchmarks as the method papers use them, cut to a fixed development set of at most 150 items with automatic
  scoring. At least 20 candidates per run. Every candidate is evaluated in full, with any staged gate turned
  off, twice. Records in the bank schema with per-task outcomes.
- Model-written code runs only under COMMON section 3.
- Report per method and model: share of candidates that run at all, base rate of improvement, distribution of
  the change, test-retest agreement on its sign, cost of one evaluation and of one proposal (seconds, GPU
  seconds, tokens).
- Then one small transfer check: the 20 candidates of each qwen38 run evaluated on granite8, and the reverse.
  How often does a modification have the same sign on both targets? The 6 x 6 design needs modifications whose
  effect differs between targets.

## 4. Code

Our code is a deliverable. Keep it as one package from the start (`code/fcg/`: bank schema and loaders,
predictor prompts and parsers, metrics, runner, method adapters), with CPU tests and a README that reproduces
every table of `REPORT.md` from the saved records. No absolute paths or names of people in the code.

## 5. `REPORT.md` of phase 1

One section per task with: what was run, the table (paper value next to ours where there is one), what did not
reproduce and why, costs. A closing section "Facts for the design": base rates, noise, cost ratios, which sources
have per-task outcomes, which methods run under the runner, and how often effects differ between targets. When
all of it is written, make `WAITING_APPROVAL` the last line of `STATE.md`.
