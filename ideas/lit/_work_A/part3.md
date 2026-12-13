
Notes on the table. "verified = yes" means the id resolves in the arXiv API and the title, first author and date match the API response (checked by script against the saved responses). Venue is what the arXiv comment field states unless a source is named in brackets. Relevance is relative to the project questions, not a quality judgement. Records in group D do not concern improvement outcomes; they are the nearest evidence on self-prediction versus cross-prediction.

## Detailed extraction for the closest papers

Section and table references are to the arXiv HTML version read on 2026-11-19.

### 1. 2610.13991, Predict Before You Modify: Learning Improvement Dynamics for Self-Evolving Agents (Xie et al., v2 2026-10-15)

- **What is predicted, from what input.** For each evaluation task, a probability distribution over outcome classes of the child agent that a proposed code diff would produce. Coding: resolved / unresolved / incomplete / empty_patch; paper review and math grading: correct / incorrect / invalid; robotics: probability that the reward function is unusable plus expected fitness (App. A.4.1, Table 4). Input: the archive, the selected parent, the parent's observed per-task outcomes, and the diff (Sec. 3.2, Eq. 2). The mean predicted task score gives a predicted aggregate score.
- **Who predicts, about whom.** The IDM is an editable program that calls a frozen LLM. Table 2: Polyglot coding, task agent o3-mini, meta agent and IDM Claude Sonnet 4.6; paper review and math grading, task agent GPT-4o, meta agent and IDM GPT-5.4; robotics, GPT-5.4 for all. Predictor and target model therefore differ in three of four settings and coincide in one; the paper does not vary this. The IDM always shares its LLM with the meta agent that wrote the diff.
- **How the prediction is used.** If the bias-corrected predicted score of the draft is below the parent's observed score, the meta agent gets the forecast and revises once (Eq. 4). The child is evaluated in every case ("This evaluation proceeds regardless of the final predicted score", Sec. 3.3). Every 5 generations the meta agent edits the IDM's code and instructions; the edit is kept only if it lowers loss on the next 5 records without raising centred MSE (Sec. 3.4, App. A.4.2).
- **Metric and numbers for the forecast.** Multiclass Brier loss for categorical outcomes, squared error for robotics. Candidate IDMs have lower Brier loss than the current IDM in 19 of 28 comparisons over five Polyglot runs (Fig. 5a). On fixed modifications from generations 1 to 5, the final deployed IDM has 8.7 to 24.4% lower task-level loss than the initial one across four domains (Fig. 5b). Compared with a no-diff input, access to the diff lowers loss by 16.18% (paper review), 19.98% (robotics) and 16.25% (joint) on 15 modifications (App. B.4). No accuracy, AUROC, rank correlation, or chance / majority baseline is given.
- **Numbers for the loop.** Polyglot, 40 generations, five runs: median AUBC 0.306 against 0.210 for HyperAgents; +10.9% at a matched token budget; held-out gain over the initial agent +13.25 points against +5.42 on 166 tasks (Sec. 4.2). Share of generations that pass the 4-of-10 preliminary gate: 45.0% against 5.0% (Table 5). Differences between Selective IDM and the three revision ablations have 95% intervals that include zero (Table 7).
- **Compute claim.** None in the sense of saved evaluation. Mean tokens per 40-generation coding run: HyperAgents 49.45M, Reflective HyperAgents 138.56M, Frozen Selective IDM 134.62M, IDM Reflection 207.58M, Selective IDM 170.22M; joint 101.67M against 140.61M; math 69.46M against 99.13M (Table 6). The claim is higher AUBC at a matched token budget.
- **Benchmarks and method.** HyperAgents (2603.19461) with its parent selection and evaluators; Polyglot (60 evolution tasks, 166 held-out), paper review (100 train, 100 validation), Genesis quadruped reward design (6 trials), IMO-GradingBench (100 / 100 / 100). Staged evaluation: 10 preliminary tasks, full set if at least 4 are resolved.
- **Open-weight models.** Not used. The reproduction guide in the code accepts `OPENAI_BASE_URL` / `--api-base-url` and model overrides and requires native tool calling.
- **Code and data.** anonymous.4open.science/r/Predictive-self-evolution (retrieved 2026-11-19): `experiments/`, `domains/`, `agent/`, `results/` with scores and token costs for 50 runs and `results/forecast/` (`main.json`, `candidate_updates.csv`, `fixed_cases.csv`). Licence file is the upstream HyperAgents licence (CC BY-NC-SA 4.0). Whether the raw per-generation records (diff, forecast, observed per-task outcome) are all included was not checked file by file.

### 2. 2604.25850, Agentic Harness Engineering (Lin et al., 2026-04-28)

- **What is predicted, from what input.** With every harness edit the evolve agent writes a change-manifest entry naming the Terminal-Bench 2 tasks it expects the edit to fix and the tasks at risk of regression (Sec. 3.3, App. B.2). Input: the distilled evidence corpus of the previous round's trajectories and the edit itself.
- **Who predicts, about whom.** Code agent, agent debugger and evolve agent all run on GPT-5.4 (Sec. 4.1, Table 4). The evolve agent predicts the effect of its own edit on a code agent that runs on the same model. This is self-prediction only; no other model is asked to predict.
- **Metric and numbers.** Precision and recall over the 89 tasks, round N-1 prediction against round N outcome, mean over 9 rounds (Sec. 4.4.2, Fig. 4). Fixes: precision 33.7%, recall 51.4%; random baseline 6.5% and 10.6%. Regressions: precision 11.8%, recall 11.1%; random baseline 5.6% and 5.4%. Per-round values swing from near zero to near saturation (App., Figs. 12 and 13).
- **Compute claim.** None for the predictions; they are used for attribution and file-level rollback after the next evaluation, not to skip it.
- **Benchmarks, models.** Terminal-Bench 2 (89 tasks, at least 2 rollouts per task per round, 10 iterations, pass@1 69.7% to 77.0%); transfer to SWE-bench Verified and to qwen-3.6-plus, gemini-3.1-flash-lite-preview, deepseek-v4-flash as code-agent models.
- **Code and data.** github.com/china-qijizhifeng/agentic-harness-engineering, MIT. `.env.example` uses an OpenAI-compatible `LLM_BASE_URL` for both code agent and evolve agent, default model name `nex-agi/deepseek-v3.1-nex-1`; rollouts run in E2B sandboxes (hosted or self-hosted). The `experiments/` folder lists `evolved_harness` only; the per-round manifests of the paper's run were not found.

### 3. 2610.22599, Can LLMs predict the outcomes of machine learning experiments? (Bansal et al., 2026-10-15)

- **What is predicted, from what input.** The score after an idea is implemented and trained. Input: task description, current code with its score, the idea text and the code diff (Sec. 3.2). Ablations: idea only; idea + diff + data card + first 20 rows (Sec. 5.2).
- **Data.** Eight MLE-bench Lite tasks with log-loss, ROC-AUC and RMSE metrics; baseline near the middle of the leaderboard; a tree of 12 ideas per task and writer (4 on the baseline, 2 follow-ups on each); writers GPT-6 Astra, Fable 5.1, Kimi K3; half the ideas prompted to improve, half to worsen. 288 ideas, 269 analysed. Changes are expressed in standard deviations of the outcomes on the same task (Sec. 3.1).
- **Who predicts, about whom.** Predictors Opus 5.5, Fable 5.1, GPT-6 Astra, Kimi K3, GLM-5.3 at maximum reasoning. The target is an ML pipeline. Three predictors are also writers, which permits the self-preference test.
- **Metric and numbers.** R^2 of predicted against actual change, pooled: 0.49, 0.41, 0.38, 0.18, 0.13; slope 0.61, 0.57, 0.56, 0.25, 0.21 (Sec. 4, Fig. 1). Direction correct: 82, 78, 76, 72, 69% (Fig. 4); higher when changes smaller than 0.25 sigma are excluded. Per task, Opus 5.5 ranges from 0.94 (toxic comments) to 0.39 (dog breeds) (Fig. 3). Reasoning level low to max: Opus 5.5 0.35 to 0.49 (Sec. 5.1). Under a Gaussian model the top-ranked idea yields sqrt(R^2) of the best idea's gain, 70% for Opus 5.5 and 36% for Kimi K3.
- **Self effect.** Sec. 5.4: residual of a model on its own ideas minus that of the other four models on the same ideas, +0.01 sigma on average (95% interval -0.06 to +0.08). Sec. 5.3: 58 of 66 ideas land within 0.25 sigma whether Fable 5.1 or Kimi K3 implements them.
- **Compute claim.** None. The conclusion states that predictions can help prioritise but cannot replace running the experiments.
- **Code and data.** github.com/autolab-ai/EV-estimation, MIT: `data/ideas.jsonl`, `data/predictions.jsonl`, `data/implementer_swap.jsonl`, `data/code/`, `prompts/`. Competition data not included. Limitation stated by the authors: each idea was run once.

### 4. 2607.27687, Rehearse: Stepping Back from the Confidence Cliff in Self-Improving Autoresearch (Ji and Ding, 2026-07-30)

- **What is predicted, from what input.** Which of two candidate modifications improves the metric more. Input: task and codebase summary, target metric, baseline state, and for each candidate a description, an outcome-blind hypothesis written afterwards by a separate LLM, an implementation field and a type (Sec. 3.1, 4.1). Optional memory: past attempts of the same task with cosine similarity of at least 0.40, each as one line with the change and its binary outcome (Sec. 3.2).
- **Data.** Public AutoSOTA logs pinned to commit 419fe013; 39 paper-derived tasks; 296 type-1 pairs (one modification worked, one did not, same accepted baseline) and 70 type-2 pairs (both worked, larger gain is correct).
- **Who predicts, about whom.** Three judge models, hy3-preview, glm-5.1 and deepseek-v4, called through CodeBuddy; single-turn numbers are means over the three (App. B). The target is ML training code. In the live loops the same model proposes and judges.
- **Metric and numbers.** Strict consensus: each pair is judged in both orders and counts only when the two agree; coverage is the share of pairs with a verdict, selective accuracy the accuracy on those. No memory: 77.6% overall, 82.8% on shallow decisions, 56.9% at three or more accumulated successes while coverage rises from 76% to 85%. Full-history dump 70.8%, reflection buffer 74.1%, LLM summary 80.9%, focused retrieval 83.5% in the late bucket (Table 1). Type-1 79.5% to 84.2%, type-2 67.4% to 74.1% with the store (Sec. 4.5). Embedding-only heuristic 52.4% overall, 47.8% late (App. F).
- **Compute claim.** Same training-run budget (100 experiments of 30 minutes, five seeds). nanochat: final improvement 7.1% vanilla, 6.9% propose-many, 8.4% with selection, 10.7% with selection and memory. CIFAR-10 and ETTh1: Rehearse reaches vanilla's endpoint after 54 and 63 experiments (46% and 37% fewer). The budget counts training runs only; each step adds one proposal call and 20 judge calls (Sec. 6, App. B). 4,000 training runs in total.
- **Code and data.** "Will release" the skill and the benchmark; no repository found.

### 5. 2610.12235, Language Models as AI Research World Models (Wang et al., 2026-10-08)

- **What is predicted, from what input.** The median gain of a materialised intervention (hyper-parameters, architecture, objective, optimiser, data mixture) relative to the environment's reference. Input: environment description, intervention, and a history of executed records from the same environment, from other environments, or none (Sec. 2).
- **Data.** 2,653 records, 171,862 H100 GPU-hours, nine environments (Table 1): pretraining of OLMo3-100M, Marin-153M, Nanochat-149M, Qwen3-153M, OLMo3-190M and a 170M diffusion LM; math distillation into Qwen3-1.7B; code RL on OLMo-3-7B; inference optimisation of Gemma-4-E4B-it on vLLM.
- **Who predicts, about whom.** Claude Opus 5 with a 1M context at high reasoning by default; 13 backbones compared on OLMo3-100M. The targets are other, small language models. No self-versus-other comparison.
- **Metric and numbers.** In-environment: mean Spearman 0.506 to 0.774 with records, better than kNN and ridge on the same records in all five environments (Table 2). Cross-environment: 0.628 to 0.729 (Table 3). Selecting 3 of 16 candidates: Regret@3 down 58.2% in-environment and 52.2% cross-environment, NDCG@3 0.599 to 0.785 (Tables 4, 5). Across 13 backbones Spearman is -0.362 to 0.621 without records and 0.638 to 0.896 with them; reasoning effort low to max moves it from 0.609 to 0.648 (Sec. 3.5). Multi-round selection, 24 selections: final best gain +15.8% and +11.6% (Sec. 3.4).
- **Compute claim.** App. C.4: scoring 16 candidates costs about USD 6.3; the median experiment costs 42.3 H100 GPU-hours, about USD 127; scoring a pool is about 5% of one experiment.
- **Code and data.** Not released; the ethics statement says records, code and prompts will be reviewed before release.

### 6. 2608.13940, AI Research Preference Models (Foster et al., 2026-08-14)

- **What is predicted, from what input.** Which of two sibling candidate solutions in the AIRA-dojo search tree leads to the better test score in its subtree. Input: plans, code, and the validation scores of solutions already executed. The agentic variant also runs pilot experiments in a sandbox clone (subsampled data, fewer folds, fewer epochs).
- **Who predicts, about whom.** Offline benchmark: 1,000 pairs from earlier AIRA-dojo runs with gpt-oss-120b, GPT-4o and CWM as agent backbones; predictors GPT-5, Claude Opus 4.8, Gemini 3.1 Pro. End to end: Qwen3.6-27B for both child creation and the preference model. Not varied as an experiment.
- **Metric and numbers.** Inference only: 64.66% (GPT-5), 67.44% (Opus 4.8), 67.40% (Gemini 3.1 Pro), 68.04% majority vote, 69.35% arbiter ensemble; random 50% (Table 1, App. A.2). Agentic: 78.52% with a 5-minute limit, 82.78% with 30 minutes, 84.02% with 4 hours (Sec. 5.2.2).
- **Compute claim.** AIRS-Bench normalised score 0.684 to 0.711 (inference only) and 0.729 (agentic), validation-oracle ceiling 0.748; the unguided agent's 24-hour score is reached in about 15 hours. Self-hosted inference adds 0.66 hours per 24-hour run. The end-to-end evaluation used 200 H200 GPUs for 24 hours.
- **Code and data.** No release statement found in the sections read.

### 7. 2601.05930, Can We Predict Before Executing Machine Learning Agents? (Zheng et al., ACL 2026)

- **What is predicted, from what input.** Which of two complete ML solutions scores better on the task. Input: task description, the two code files, and a verified data-analysis report produced by running a profiling script on the data (Sec. 3).
- **Data.** 18,438 pairs from 1,329 solutions on 26 tasks, generated by AIDE and AutoMind with DeepSeek-V3.1 and o3-mini.
- **Who predicts, about whom.** DeepSeek-V3.2-Thinking and GPT-5.1; a Qwen3 size sweep from 4B to 480B and Qwen-Max (Sec. 5.3). Target is ML code written by other models.
- **Metric and numbers.** Pairwise accuracy 61.5% and 58.8%; random 50.0%, complexity heuristic 50.8% (Sec. 4.2). By input: code only 56.7%, numeric statistics 59.0%, verbal report 61.3%; thinking 61.3% against direct answering 55.9% (Sec. 5). Accuracy plateaus after Qwen3-30B. An executed validation metric orders pairs correctly on the test metric 72.2% of the time (Table 4).
- **Compute claim.** FOREAGENT predict-then-verify loop on five MLE-bench tasks with a 12-hour limit: 3.2x more nodes explored, peak reached in 1/6 of the time, +6% beat ratio over AIDE (Sec. 6.4).
- **Code and data.** github.com/zjunlp/predict-before-execute, MIT; corpus on Hugging Face `zjunlp/PredictBeforeExecute`; configured through `OPENAI_BASE_URL` and `OPENAI_MODEL`.

### 8. 2610.37175, MLE-World (Ko et al., 2026-10-27)

- **What is predicted, from what input.** Exception class, terminal output, validation metric and submission flag of a program. Input: the program, installed packages, AIDE's data overview and the time limit (Sec. 4). A confidence score comes from the probability of the first output token.
- **Who predicts, about whom.** Qwen3.5-4B, all parameters fine-tuned for five epochs on 497,056 logged AIDE executions from five agent models of 4B to 122B parameters (8 H200 GPUs, 43 hours). Baselines: prompted DeepSeek-V4-Flash and Qwen3-Coder-Next, and three corpus lookups.
- **Metric and numbers.** 1,700 held-out programs on the 17 training tasks (Table 1): terminal output 77.9% (best prompted 41.1%), exception class 86.4% (57.2%), crash class 76.4% (48.2%), validation metric within 5% relative error 78.1% (18.6%; the corpus lookups reach up to 55.6%). Three tasks unseen in training: 53.3% against 42.1% (App. R).
- **Compute claim.** Confidence gating saves 30 to 40% of real execution time at about the same percentile (Sec. 6.3, Table 4); 19% less execution than a random gate at a similar score. Guided search reaches 52.1 mean leaderboard percentile against 45.4 for base AIDE. The "13 to 1,061x" figure compares GPU inference time with larger prompted models, not with execution.
- **Code and data.** "Will release" checkpoint, corpus and code; project page mle-world.github.io.

### 9. 2506.00794, Predicting Empirical AI Research Outcomes with Language Models (Wen et al., 2025-06-01)

- **What is predicted, from what input.** Which of two research ideas from published papers performs better across at least three shared benchmarks. Input: idea descriptions plus retrieved related papers.
- **Who predicts.** GPT-4.1 fine-tuned on 6,000 past pairs with a retrieval agent; zero-shot o3, Claude Sonnet models and others as baselines; 25 human experts.
- **Metric and numbers.** 1,585 test pairs after the base model's cutoff: 77% for the fine-tuned system; zero-shot GPT-4.1 51.9%; NLP subset 64.4% against 48.9% for expert majority vote; 63.6% on 35 unpublished ideas whose implementation took 103.4 hours each on average.
- **Compute claim.** None measured.
- **Relation to the project.** Establishes that fine-tuning on past outcomes moves a near-chance zero-shot predictor to 77%; the unit is a paper-level idea, not an improvement step.

### 10. 2605.31464, GPU Forecasters (Khan et al., 2026-05-29)

- **What is predicted, from what input.** A distribution over speedup bins for a candidate Triton kernel relative to a reference, with deferral to a real GPU measurement when confidence is low.
- **Who predicts.** Gemini-3 Flash, GPT-OSS-120B, GPT-OSS-20B, DeepSeek-V4 off the shelf; GPT-OSS-20B further trained with RL on correctness and calibration rewards.
- **Metric and numbers.** 480 kernels, six tasks, A100 measurements. Speedup recovered when only the surrogate's top c% is measured, averaged over c = 1, 5, 10, 25, 50: 93.1%, 86.9%, 82.9%, 79.9% (Table 1). For GPT-OSS-20B this is within 30% of the best kernel at a 1% budget and within 6% at 50%. A Brier reward adds 2.06 points; a correctness-only reward loses 1.29.
- **Compute claim.** In search, proposing four times as many candidates and measuring the top quarter finds faster kernels than measuring every proposal at the same GPU budget on most tasks.
- **Code and data.** github.com/codezakh/gpu-forecasters (no licence file reported by the GitHub API).

## Search log

- arXiv API keyword queries (saved as `_work_A/q_*.xml`): self-improving or self-evolving agents with predict / forecast / surrogate / speculative; research world models; outcome prediction for ML experiments and research ideas; execution-free verifiers; performance predictors for agentic workflows and NAS; cascades, subset evaluation and evaluation budgets in agent or program search; self-prediction, introspection and self-knowledge against other models.
- Web search: four queries in round one, four in round two.
- Reference lists followed: 2610.22599, 2610.13991, 2610.12235, 2610.16491.
- Not covered: OpenReview submissions without an arXiv version, non-English sources, and anything posted after 2026-11-18. The Google Drive log folders of DGM and HyperAgents were not opened.
