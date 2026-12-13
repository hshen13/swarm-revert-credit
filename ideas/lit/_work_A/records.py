# -*- coding: utf-8 -*-
# Records for the outcome-prediction literature screen (scope A).
# Every id below was returned by the arXiv API (export.arxiv.org/api/query?id_list=...) on 2026-11-19;
# title / first author / date are copied from that response. "date" is the API "published" field (v1).
# venue = what the arXiv comment field states, or the source named in brackets; "not stated" otherwise.
# read: full = full text read (arxiv.org/html), part = targeted sections read, abs = abstract only.
import json, io, os

R = []
def add(id, title, first_author, date, venue, content, relevance, read, group):
    R.append(dict(id=id, url="https://arxiv.org/abs/" + id, title=title, first_author=first_author,
                  date=date, venue=venue, content=content, verified="yes", relevance=relevance,
                  read=read, group=group))

# ---- A. Predicting the outcome of agent / harness self-modification steps
add("2610.13991", "Predict Before You Modify: Learning Improvement Dynamics for Self-Evolving Agents", "Zixuan Xie", "2026-09-26",
    "not stated (v2 2026-10-15)",
    "HyperAgents plus an editable Improvement Dynamics Model: a frozen LLM forecasts per-task outcome probabilities of a proposed code diff; forecast triggers one optional revision; every child is still evaluated. Forecast quality reported only as Brier-loss reductions (8.7-24.4%).",
    "high", "full", "A")
add("2604.25850", "Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses", "Jiahang Lin", "2026-04-28",
    "not stated",
    "Harness self-evolution on Terminal-Bench 2 where each edit ships a self-declared list of tasks it will fix or put at risk; checked next round. Fix precision 33.7% / recall 51.4% (random 6.5% / 10.6%); regression precision 11.8% / recall 11.1% (random 5.6% / 5.4%). Same model (GPT-5.4) edits, runs and predicts.",
    "high", "part", "A")
add("2611.18856", "Self-Improvement Memory Enables Continual Recursive Self-Improvement", "Xin Yu", "2026-11-13",
    "not stated",
    "Memory for the harness optimizer that stores each edit's rationale with predicted and observed outcomes and reuses it across benchmarks and policy models; prediction accuracy itself is not reported.",
    "medium", "part", "A")
add("2610.16491", "Drafting Agents, Not Just Tokens: Speculative Recursive Self-Improvement for Agentic Systems", "Xin Xu", "2026-10-12",
    "not stated",
    "SpecRSI: drafts successor agent versions before predecessors are fully evaluated; a trained Scorer estimates verified continuation return to split budget between edits and checks. Reports gains under matched evaluation-call budgets, not predictor accuracy.",
    "medium", "part", "A")
add("2611.21056", "Evaluation-Free Recursive Self-Improvement for Coding Agents", "Zhe Ren", "2026-11-16",
    "not stated",
    "ELITE: no downstream task evaluation inside the loop; integrates mechanisms from several children by code inspection. SWE-bench Pro 60.0 -> 85.6% vs DGM 86.7% / HGM 88.3%, with 8.8x / 3.2x less wall-clock (4.90 h vs 43.15 h / 15.66 h, DeepSeek-V4-Flash).",
    "medium", "part", "A")
add("2603.19461", "Hyperagents", "Jenny Zhang", "2026-03-19",
    "not stated (code: github.com/facebookresearch/Hyperagents, CC BY-NC-SA 4.0)",
    "DGM-Hyperagents: task agent and meta agent in one editable program; base system of 2610.13991. Staged evaluation (preliminary task subset, then full set); no outcome predictor. README links the experiment logs.",
    "medium", "abs", "A")
add("2505.22954", "Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents", "Jenny Zhang", "2025-05-29",
    "not stated (code: github.com/jennyzzt/dgm, Apache-2.0)",
    "Self-modifying coding agent with an archive; staged evaluation to cut cost (SWE-bench: 10 tasks, then a 60-task subset, then 200 for top candidates; Polyglot: 10, then 50). One SWE-bench run costs about USD 22,000. No outcome predictor. README links the experiment logs.",
    "medium", "part", "A")
add("2510.21614", "Huxley-Godel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine", "Wenyi Wang", "2025-10-24",
    "ICLR 2026 (per iclr.cc listing; not in arXiv comment)",
    "Estimates clade metaproductivity (CMP) from descendants' partial evaluation results and expands by Thompson sampling. The estimator is statistical, not an LLM forecast: weighted Pearson with empirical CMP 0.778 / 0.626 (SWE-Verified-60 / Polyglot) vs 0.444 / 0.274 SICA, 0.285 / 0.383 DGM; 2.38x fewer CPU-hours.",
    "medium", "part", "A")
add("2609.33180", "Which Self-Improvements Should We Trust? Reliable Self-Improvement When Agents Reuse Their Benchmarks", "Xiaojing Sun", "2026-09-27",
    "not stated",
    "REUSE: statistical promotion rule with error control when a fixed evaluation set is reused adaptively; false promotions from up to 20.7% to 0%. Concerns the reliability of the measured outcome, not prediction before evaluation.",
    "medium", "abs", "A")
add("2610.12086", "EvoAlloc: A Self-Evolving Resource Allocation Agent for Efficient Program Evolution", "Yanning Dai", "2026-10-08",
    "not stated",
    "Agent that decides which candidates get full evaluation, learns from allocation outcomes and occasionally evaluates denied candidates as counterfactuals; 59-82% fewer full evaluations to reach baseline-level performance on coding and harness optimization.",
    "medium", "abs", "A")
add("2610.04756", "When Is Enough Enough in Self-Evolving LLM Systems?", "Enoch Yin", "2026-10-03",
    "not stated",
    "Anytime-valid stopping rule and change-point output selection for self-evolving loops; e.g. stops at round 4 of 40 on SearchQA, 91.6% fewer tokens at 82.43% vs 82.00% unseen-test accuracy.",
    "low", "abs", "A")

# ---- B. Predicting ML-experiment / research outcomes with language models
add("2610.22599", "Can LLMs predict the outcomes of machine learning experiments?", "Ayush Bansal", "2026-10-15",
    "not stated (dataset: github.com/autolab-ai/EV-estimation, MIT)",
    "288 LLM-proposed ideas on eight MLE-bench Lite tasks (269 analysed); five LLMs predict the post-idea score from task, code, idea and diff. R^2 0.49 (Opus 5.5) down to 0.13 (Kimi K3); direction accuracy 82% to 69%; all slopes below 1; no self-preference (+0.01 sigma).",
    "high", "full", "B")
add("2607.27687", "Rehearse: Stepping Back from the Confidence Cliff in Self-Improving Autoresearch", "Jiazhen Ji", "2026-07-30",
    "not stated",
    "366 same-baseline modification pairs from public AutoSOTA logs (39 tasks); pairwise pre-execution judge: 79.5% selective accuracy on worked-vs-not pairs, falling from 82.8% to 56.9% once three or more successes have accumulated; focused outcome memory restores 83.5%. Live loops: 4,000 training runs.",
    "high", "full", "B")
add("2610.12235", "Language Models as AI Research World Models", "Zijun Wang", "2026-10-08",
    "not stated",
    "LLM predicts the gain of interventions in nine LM research environments (2,653 records, 171,862 H100 GPU-hours). In-context records raise mean Spearman from 0.506 to 0.774 (in-env) and 0.628 to 0.729 (cross-env); Regret@3 -58.2% / -52.2%. Scoring 16 candidates costs about 5% of one experiment.",
    "high", "full", "B")
add("2608.13940", "AI Research Preference Models", "Thomas Simon Foster", "2026-08-14",
    "not stated",
    "Frozen-LLM preference model picks the better of two candidate solutions in AIRA-dojo. Offline on 1,000 sibling pairs: 64.7-67.4% single models, 69.35% ensemble (random 50%); with pilot experiments 78.52% (5 min), 82.78% (30 min), 84.02% (4 h). Reaches the 24-hour score in about 15 hours.",
    "high", "part", "B")
add("2601.05930", "Can We Predict Before Executing Machine Learning Agents?", "Jingsheng Zheng", "2026-01-09",
    "ACL 2026 (code and corpus MIT: github.com/zjunlp/predict-before-execute)",
    "18,438 pairwise comparisons of agent-written ML solutions on 26 MLE-bench tasks; LLM picks the better one from code plus a verified data report: 61.5% DeepSeek-V3.2-Thinking, 58.8% GPT-5.1 (random 50.0%, complexity heuristic 50.8%). FOREAGENT predict-then-verify: 6x faster convergence, +6% beat ratio.",
    "high", "part", "B")
add("2610.37175", "MLE-World: Predicting Machine Learning Experiment Outcomes with a Learned World Model", "Brian Ko", "2026-10-27",
    "not stated (project page mle-world.github.io)",
    "Qwen3.5-4B fine-tuned on 497,056 logged AIDE executions predicts terminal output, exception class and validation score of a program without running it: 77.9% terminal-output match vs 41.1% best prompted model; confidence gating saves 30-40% of real execution time.",
    "high", "part", "B")
add("2506.00794", "Predicting Empirical AI Research Outcomes with Language Models", "Jiaxin Wen", "2025-06-01",
    "NeurIPS 2025 (as cited in 2610.22599; not in arXiv comment)",
    "Pairwise: which of two published research ideas performs better on shared benchmarks. 1,585 test pairs, 6,000 training pairs. Fine-tuned GPT-4.1 plus paper retrieval: 77%; zero-shot GPT-4.1 51.9%, o3 near chance; NLP experts 48.9% vs system 64.4%; 63.6% on 35 unpublished ideas.",
    "high", "part", "B")
add("2605.21491", "Teaching Language Models to Forecast Research Success Through Comparative Idea Evaluation", "Srujan P Mule", "2026-04-06",
    "ACL 2026 Findings",
    "11,488 idea pairs from PapersWithCode; off-the-shelf 8B models about 30%, SFT 77.1%, RLVR 71.35%, GPT-5 61.1%.",
    "medium", "abs", "B")
add("2610.23344", "Language Models Learn to Improve Language Models", "Minhua Lin", "2026-10-16",
    "not stated",
    "LM2LM: RL-trains Qwen3.8-27B to propose LM-development changes using a frozen LLM research world model (GPT-6-sol with in-context records) as reward, periodically re-grounded with real runs; 33% lower data-generation cost.",
    "medium", "part", "B")
add("2608.12564", "Scaling Automatic Research Agents via World Models", "Xiyuan Yang", "2026-08-12",
    "not stated",
    "WMRL: replaces environment execution with a world model as RL reward for autoresearch agents, with online debiasing and inverse-variance denoising; 3-4x faster training.",
    "medium", "abs", "B")
add("2607.15901", "DSWorld: A Data Science World Model for Efficient Autonomous Agents", "Zherui Yang", "2026-07-17",
    "not stated",
    "LLM simulator of expensive data-science operations with cost-aware routing to real execution; about 14x faster RL agent training and 3-6x faster search-based inference.",
    "medium", "abs", "B")
add("2508.10177", "KompeteAI: Accelerated Autonomous Multi-Agent System for End-to-End Pipeline Generation for Machine Learning Problems", "Stepan Kulibaba", "2025-08-13",
    "not stated",
    "AutoML agent with a predictive scoring model that uses early-stage metrics to avoid full code execution; pipeline evaluation 6.9x faster.",
    "medium", "abs", "B")
add("2605.31464", "GPU Forecasters: Language Models as Selective Surrogates for Kernel Runtime Optimization", "Zaid Khan", "2026-05-29",
    "not stated (code: github.com/codezakh/gpu-forecasters, no license file)",
    "LLM forecasts a kernel's speedup bin and defers low-confidence cases to the GPU. Metric: best speedup recovered when only the top 1-50% of candidates are measured; GPT-OSS-20B averages 82.9% (within 30% of the true best at a 1% budget, within 6% at 50%); RL with a Brier reward adds 2.06 points.",
    "high", "part", "B")
add("2608.08189", "Janus: An Algorithm-Evaluator Co-Evolution Framework for LLM-Driven Discovery under Expensive Evaluation Budgets", "Ximeng Liu", "2026-08-08",
    "not stated",
    "LLM writes executable proxy evaluators that are calibrated on real outcomes and co-evolved with the target programs; proxies only prioritise, real validation gates promotion. Reaches 99% of baseline improvement with 59.1% fewer real evaluations.",
    "medium", "part", "B")
add("2604.05550", "AutoSOTA: An End-to-End Automated Research System for State-of-the-Art AI Model Discovery", "Yu Li", "2026-04-07",
    "not stated",
    "Autoresearch system whose public logs (modification, measured outcome) are the raw data of the Rehearse benchmark.",
    "low", "abs", "B")
add("2509.20645", "Anticipatory Evaluation of Language Models: Predicting LLM Benchmark Scores from Descriptions", "Jungsoo Park", "2025-09-25",
    "not stated",
    "EVALCAST: 2,290 description-performance pairs from 1,519 papers; predicting an LLM's benchmark score from a text description of task and setup. Regression is hard; pairwise ordering is recoverable.",
    "medium", "abs", "B")
add("2604.10718", "SciPredict: Can LLMs Predict the Outcomes of Scientific Experiments in Natural Sciences?", "Udari Madhushani Sehwag", "2026-04-12",
    "not stated",
    "405 outcome-prediction tasks from physics, biology and chemistry papers; models 14-26%, human experts about 20%; model confidence does not track accuracy.",
    "low", "abs", "B")

# ---- C. Surrogates and cheap evaluation inside agent / program / architecture search
add("2410.06153", "AgentSquare: Automatic LLM Agent Search in Modular Design Space", "Yu Shang", "2024-10-08",
    "not stated",
    "Modular agent search with an in-context LLM performance predictor that skips unpromising agent designs.",
    "medium", "abs", "C")
add("2506.06017", "AgentSwift: Efficient LLM Agent Design via Value-guided Hierarchical Search", "Yu Li", "2025-06-06",
    "AAAI 2026",
    "Trains a value model on low-cost evaluations to predict agent performance and guide hierarchical MCTS over agent designs.",
    "medium", "abs", "C")
add("2505.19764", "Multi-View Encoders for Performance Prediction in LLM-Based Agentic Workflows", "Patara Trirat", "2025-05-26",
    "ICLR 2026",
    "Agentic Predictor: learned (non-LLM-prompted) predictor of workflow success rate from code, prompts and interaction graph.",
    "medium", "abs", "C")
add("2503.11301", "GNNs as Predictors of Agentic Workflow Performances", "Yuanshuo Zhang", "2025-03-14",
    "not stated",
    "FLORA-Bench: benchmark for predicting agentic-workflow performance with GNNs instead of executing the workflow.",
    "medium", "abs", "C")
add("2506.13131", "AlphaEvolve: A coding agent for scientific and algorithmic discovery", "Alexander Novikov", "2025-06-16",
    "not stated",
    "LLM-driven program evolution; evaluation cascade (candidates advance to harder test stages only if earlier stages look promising). No learned outcome predictor.",
    "medium", "part", "C")
add("2509.19349", "ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution", "Robert Tjarko Lange", "2025-09-17",
    "not stated",
    "Program evolution with novelty rejection sampling before evaluation and bandit LLM selection; filters by novelty, not by predicted fitness.",
    "low", "part", "C")
add("2310.16712", "LLM Performance Predictors are good initializers for Architecture Search", "Ganesh Jawahar", "2023-10-25",
    "ACL 2024 Findings",
    "GPT-4 prompted as a performance predictor for MT architectures; distilled predictor cuts NAS search hours by about 50%.",
    "medium", "abs", "C")
add("2402.03921", "Large Language Models to Enhance Bayesian Optimization", "Tennison Liu", "2024-02-06",
    "ICLR 2024",
    "LLAMBO: LLM as in-context surrogate and candidate sampler for hyper-parameter tuning.",
    "medium", "abs", "C")
add("2607.02032", "PACE: A Proxy for Agentic Capability Evaluation", "Yueqi Song", "2026-07-02",
    "not stated",
    "Predicts a model's score on agentic benchmarks from a small set of cheap non-agentic instances: MAE under 4%, Spearman above 0.80, pairwise ranking accuracy about 85%, at well under 1% of the agentic evaluation cost (14 models, 4 benchmarks).",
    "medium", "abs", "C")
add("2609.01603", "Efficient SWE Agent Benchmarking via Trajectory-Aware Evaluation", "Kefeng Duan", "2026-09-01",
    "under review",
    "PTA-IRT: item-response-theory subset selection for SWE agent benchmarks that also uses historical trajectories.",
    "medium", "abs", "C")
add("2402.14992", "tinyBenchmarks: evaluating LLMs with fewer examples", "Felipe Maia Polo", "2024-02-22",
    "ICML 2024",
    "100 curated examples suffice to estimate MMLU (14K examples) performance; IRT-based subset evaluation.",
    "medium", "abs", "C")
add("2610.04184", "EvalResearchBench: Can AI Agents Build Their Own Feedback for Recursive Self-Improvement?", "Yaolun Zhang", "2026-10-03",
    "not stated",
    "Agents design cheap evaluators for RSI; best evaluators order about 75% of candidate-model pairs as the 14 target benchmarks do, against a 91% ceiling set by disagreement among the targets.",
    "medium", "abs", "C")
add("2512.21919", "SWE-RM: Execution-free Feedback For Software Engineering Agents", "KaShun Shum", "2025-12-26",
    "not stated",
    "Execution-free reward model that judges SWE agent trajectories; shows that selection quality, classification accuracy and calibration are distinct requirements.",
    "low", "abs", "C")
add("2501.18883", "Predictive Prompt Analysis", "Jae Yong Lee", "2025-01-31",
    "FSE 2025",
    "Predicts how often an LLM will produce a target syntactic structure under a prompt from SAE features, without running the benchmark: Pearson up to 0.994 at 0.4% of the run time.",
    "low", "abs", "C")

# ---- D. Self-prediction versus cross-prediction (not about improvement outcomes)
add("2608.30980", "Evaluating and Improving LLM Self-Modeling", "Siqi Zeng", "2026-08-31",
    "EMNLP 2026 (Main)",
    "Benchmark of verifiable questions about a model's own behaviour, e.g. whether a prompt edit would change its final answer; RL improves the skill on Llama-3.1-8B, Qwen3-8B, GPT-OSS-20B. Cross-model test shows no consistent own-model advantage.",
    "high", "part", "D")
add("2609.09899", "Strangers to Themselves: What Language Models Say About Themselves Is Generic", "Phil Blandfort", "2026-09-09",
    "not stated",
    "Models predict their own behaviour rates on nine evaluations: direct self-report r = +0.04, item-informed +0.24, the same question about a generic capable agent +0.28; other models predict the target at least as well.",
    "medium", "abs", "D")
add("2509.24988", "Generalized Correctness Models: Learning Calibrated and Model-Agnostic Correctness Predictors from Historical Patterns", "Hanqi Xiao", "2025-09-29",
    "ICML 2026",
    "An LLM predicting the correctness of its own answers generally does no better than an unrelated LLM; history of the target model's past correctness is what helps.",
    "medium", "abs", "D")
add("2410.13787", "Looking Inward: Language Models Can Learn About Themselves by Introspection", "Felix J Binder", "2024-10-17",
    "ICLR 2025 (per proceedings.iclr.cc; not in arXiv comment)",
    "After fine-tuning, model M1 predicts properties of its own hypothetical behaviour better than a second model M2 trained on M1's behaviour; the self-prediction advantage holds on simple tasks only.",
    "medium", "abs", "D")
add("2603.20276", "Me, Myself, and pi: Evaluating and Explaining LLM Introspection", "Atharv Naphade", "2026-03-17",
    "ICLR 2026 workshop",
    "Introspect-Bench: models estimate their own output distributions better than peer models estimate them (p = 0.021).",
    "medium", "part", "D")
add("2512.24661", "Do Large Language Models Know What They Are Capable Of?", "Casey O. Barkan", "2025-12-31",
    "not stated",
    "LLMs predict in advance whether they will solve BigCodeBench and SWE-bench Verified tasks: all overconfident, most with better-than-random AUROC; no cross-model predictor comparison.",
    "medium", "part", "D")
add("2605.24299", "LLMs Show No Signs Of Individuated Metacognition", "M. Moran", "2026-05-22",
    "not stated",
    "Confidence judgements of 20 LLMs on six benchmarks share one item-difficulty factor; once commonly agreed items are removed, a model's confidence no longer tracks its own performance.",
    "medium", "abs", "D")
add("2604.12373", "Masked by Consensus: Disentangling Privileged Knowledge in LLM Correctness", "Tomer Ashuach", "2026-04-14",
    "ACL 2026 (Main)",
    "Correctness probes on a model's own hidden states match probes on peer models overall; a self advantage appears only on disagreement subsets for factual tasks, not for math.",
    "low", "abs", "D")

# ---- seed that turned out to be off-topic
add("2610.28945", "Self-Improving Agents with World Model Predictive Paths", "Haori Lu", "2026-10-20",
    "not stated",
    "MPPI-style test-time planning: a world model imagines next observations of candidate actions in ALFWorld and ScienceWorld. Predicts environment transitions, not the outcome of an improvement step.",
    "low", "abs", "A")

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.dirname(here)
fields = ["id", "url", "title", "first_author", "date", "venue", "content", "verified", "relevance", "read", "group"]
with io.open(os.path.join(out_dir, "A_records.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    for r in R:
        f.write(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n")

order = {"high": 0, "medium": 1, "low": 2}
names = {"A": "A. Outcome of agent or harness self-modification steps",
         "B": "B. ML-experiment and research outcomes",
         "C": "C. Surrogates and cheap evaluation inside search",
         "D": "D. Self-prediction versus cross-prediction"}
lines = []
for g in "ABCD":
    lines.append("")
    lines.append("**" + names[g] + "**")
    lines.append("")
    lines.append("| id | title | first author | date | venue | one-line content | verified | relevance |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sorted([x for x in R if x["group"] == g], key=lambda x: (order[x["relevance"]], x["date"]), reverse=False):
        esc = lambda s: s.replace("|", "/")
        lines.append("| [%s](%s) | %s | %s | %s | %s | %s | %s | %s |" % (
            r["id"], r["url"], esc(r["title"]), r["first_author"], r["date"], esc(r["venue"]), esc(r["content"]), r["verified"], r["relevance"]))
with io.open(os.path.join(here, "table.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print(len(R), "records;", sum(r["relevance"] == "high" for r in R), "high;",
      sum(r["relevance"] == "medium" for r in R), "medium;", sum(r["relevance"] == "low" for r in R), "low")
