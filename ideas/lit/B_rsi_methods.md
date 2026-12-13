# B. RSI methods that can be run for real on one 80 GB GPU with 2B–30B open-weight models

Survey date: 2026-11-19. Scope: 49 methods and benchmarks screened, 14 read in detail. Every arXiv id below was checked against the arXiv API and every GitHub repository against the GitHub API on the survey date (license, last push, stars); items that could not be checked are marked UNVERIFIED. Machine-readable version: `B_records.jsonl`. Helper files: `_work_B/`.

## 1. Conclusion

Six methods can be run for real under the project constraints and together cover the five modification types: GEPA (prompt text), ACE (memory playbook), AFlow (workflow graph), Meta^n and HyperAgents/DGM-H (harness code), and SEAL (model weights). Three of them have paper-reported results with open-weight models of 31B or less: GEPA with Qwen3 8B (aggregate 45.2 → 54.9 over six benchmarks), Meta^n with Gemma 4 31B-IT acting as both proposer and solver, and SEAL with Qwen2.5-7B and Llama-3.2-1B. The other three were published with API models; third-party re-implementations on local Qwen backbones report gains near zero for ACE and GEPA, and the HGM authors used a 480B model to write harness modifications while a 30B model only executed them. The coding-agent systems DGM, HGM and SICA are too expensive to run here (about USD 22,000 and two weeks for one DGM run on SWE-bench; 347–517 CPU-hours per 800 HGM task evaluations; about USD 7,000 for 15 SICA iterations) and are better used through released logs. Free ground truth already exists: DGM logs (six runs, 1.0 GB), HyperAgents logs (16 GB), ADAS archives (164 scored agents), AFlow and GEPA run data, three autoresearch archives (2,637 and 10,380 scored training-script experiments), the EV-estimation set (288 ML ideas with code diffs and measured score changes), and the ancillary data of arXiv 2610.14662, in which Qwen3-4B and Phi-4-mini edit their own playbooks and every parent and child is scored. Reported base rates for small models are skewed toward "no improvement" (4 of 27 Qwen3-4B self-edits of a clean playbook beat the parent; 3 of 24 fine-tuned Qwen3.5-4B/9B checkpoints beat the base model), so plain accuracy near 90% is reachable by always predicting "no gain"; the evaluation of the predictor needs balanced accuracy, AUC and error on the size of the change. The closest prior work is arXiv 2610.13991 (Predict Before You Modify), which forecasts task-level outcomes of HyperAgents code modifications before evaluation, with closed models only and without an accuracy or time-saving figure.

## 2. Recommended set

| Method | What one step modifies | Artefact a predictor reads | Benchmark to pair | Cost per candidate evaluation | Repo | License | Local endpoint ready | Main risk |
|---|---|---|---|---|---|---|---|---|
| GEPA (arXiv 2507.19457, ICLR 2026 Oral) | Instruction prompt of one module of an LLM program | New prompt text and its parent prompt | HotpotQA and HoVer subsets (150 train / 100–300 validation / 300 test), AIME-style math; exact-match scoring | Reported: 3-rollout minibatch gate, then the full validation set (up to 300 examples); 1,839–7,051 rollouts per run. Local estimate: 1–5 min for a 100-example validation set | github.com/gepa-ai/gepa | MIT | Yes (LiteLLM model string or Python callable) | Most proposals stop at the 3-example gate, so a full score for every candidate must be forced; on a clean prompt Qwen3-4B gained −0.3 points (arXiv 2610.14662) |
| ACE (arXiv 2510.04618, ICLR 2026) | Playbook of itemised bullets, through curator delta entries | `curator_operations_diff.jsonl` entry plus playbook before and after | FiNER and XBRL Formula (shipped evaluation script), plus a label-scored classification task | Reported: AppWorld offline adaptation 357 rollouts in 9,517 s; FiNER online USD 2.9. Local estimate: 1–5 min to score one playbook snapshot on 100–200 items | github.com/ace-agent/ace | Apache-2.0 | No; `utils.py` hard-codes four providers, one-line `base_url` patch | No paper result at 30B or below; a third-party re-implementation finds ACE within 2.3 points of ReAct on Qwen2.5-7B and Qwen3-30B-A3B; one delta changes the score by less than evaluation noise |
| AFlow (arXiv 2410.10762, ICLR 2025 Oral) | Workflow graph as code: nodes, operators, prompts, edges | New workflow code and prompts, with the optimizer's one-line modification description | HumanEval and MBPP (code execution), MATH and GSM8K subsets; 20% validation split | Reported: 5 executions of the validation split per candidate, 20 candidates per run. Local estimate: 5–30 min; 1–2 repeats cut it by 3–5× | github.com/FoundationAgents/AFlow | MIT | Yes (`config/config2.yaml` with `base_url`) | About 20 candidates per run; the paper's optimizer is Claude-3.5-sonnet, and small optimizers may emit workflow code that does not run; the README warns of operator bugs after the migration from MetaGPT |
| Meta^n (arXiv 2608.24735, NeurIPS 2026) | Harness code: each step adds a wrapper layer (a `pre_process` function and a solver helper library) | Code bundle with rationale, `pre_process` and `solver_lib` blocks; `archive/index.json` | Symptom2Disease and LawBench charge prediction (label scoring); CO-Bench (36 tasks) for a code-heavy setting | Reported with Gemma 4 31B-IT: Symptom2Disease 422K–1.7M tokens per run of 61 candidates; CO-Bench 5.3M–36.1M tokens and 3–10 h per run of 29–33 candidates, i.e. 6–20 min per candidate | github.com/minnesotanlp/meta-n | MIT | Yes (`--base-url`, `--api-key`, `--model`; README names vLLM) | Young repository (created 2026-08-26, one push day, 90 stars, "research prototype"); tested only with a 31B model and GPT-5.2; 41% of (chain, task) pairs regress at depth 3 on CO-Bench |
| HyperAgents / DGM-H (arXiv 2603.19461) | Harness code: any file of the agent, including the meta agent that writes modifications | Code diff of child against parent, with the archive of earlier scores | Paper review (100 / 100 / 100) and IMO-GradingBench (100 / 100 / 100); single-call tasks scored against labels; staged 10 → 100 | Reported: 0.5M tokens per 100-task paper-review evaluation, 0.11M per IMO-grading evaluation, about 0.33M tokens per self-modification. Local estimate: 10–20 min per candidate | github.com/facebookresearch/HyperAgents | CC BY-NC-SA 4.0 (README) | Yes through LiteLLM (`agent/llm.py`), undocumented | The meta agent is an agentic code editor (Claude 4.5 Sonnet in the paper); with Claude 3.5 Sonnet only 51.3% of DGM children kept basic code-editing ability, so 2B–9B models will mostly produce invalid children; Docker required |
| SEAL (arXiv 2506.10943) | Model weights (LoRA), through a self-generated self-edit | Self-edit: synthetic finetuning text, or a JSON config of augmentations, learning rate, epochs | Few-shot ARC subset (11 training and 8 evaluation tasks; JSON self-edits) and SQuAD no-context QA (50 passages × 5 self-edits per round) | Reported: 30–45 s per self-edit (LoRA finetune plus evaluation, 7B, 2×H100); about 6 h per RL round. Local estimate: 1–2 min per self-edit | github.com/Continual-Intelligence/SEAL | MIT | Not applicable (loads the HF model in-process); README requires `OPENAI_API_KEY` | LoRA training needs GPU memory that vLLM also holds; 27–31B models may not fit next to other tenants; Aspire reports 3 of 24 weight-level improvements with Qwen3.5-4B/9B; catastrophic forgetting |

Local estimates assume one vLLM server with batching on the shared card and are to be replaced by measured numbers after the first pilot.

Reserves:

- OpenEvolve (github.com/algorithmicsuperintelligence/openevolve, Apache-2.0): accepts `api_base`, has cascade evaluation with stage thresholds and an `evolution_trace` JSONL export of every candidate with prompts and responses. It is the best logging substrate; its usual evaluators cost seconds of CPU, so the 100× time-saving question only arises when the evolved program itself calls an LLM (prompt or agent-scaffold evolution).
- ADAS (github.com/ShengranHu/ADAS, Apache-2.0): substitute for AFlow; 25–30 candidates per run, each a `forward()` function; hard-coded OpenAI model names need a small patch.
- HGM (github.com/metauto-ai/HGM, Apache-2.0): the only coding-agent system with a ready `vllm` branch in `llm.py` and paper results with a 30B executor (Polyglot 20.3 → 30.5); 347 CPU-hours per 800 task evaluations and Docker.
- autoresearch (github.com/karpathy/autoresearch): training-script modifications with a fixed 5-minute run per candidate; needs a coding-agent harness for local models and GPU time on the card that serves vLLM. Use the released archives first (section 3).

Notes for building the ground truth:

1. The self-versus-other test needs loops in which the same model proposes and executes. SEAL, Meta^n and ACE are published that way. AFlow, ADAS, HyperAgents, DGM, HGM, Meta-Harness and HarnessBank were published with a stronger proposer than executor and need their configuration changed. The only screened paper with a full proposer × executor grid is arXiv 2605.30621 (7 evolver models × 6 solver models × 3 benchmarks).
2. Staged evaluation is built into GEPA (3-example gate), DGM and HyperAgents (10 tasks, then 50–100), HGM (one task at a time) and OpenEvolve (cascade thresholds). It leaves weak candidates with a coarse score: in the released DGM logs most Polyglot children were evaluated on 10 tasks only. Ground truth for every candidate requires turning the gate off or logging both stages.
3. Symptom2Disease and LawBench appear in both Meta^n and Meta-Harness, and can also host GEPA, ACE and AFlow. One shared benchmark across methods separates the effect of the modification type from the effect of the task.
4. Candidates per GPU-day, estimated from the per-candidate costs above: SEAL several hundred, GEPA and Meta^n (classification) several hundred, AFlow and HyperAgents 50–150.

## 3. Released trajectories usable as ground truth without running anything

| Dataset | Where | Content | Models | Status |
|---|---|---|---|---|
| DGM experiment logs | Google Drive folder linked in the DGM README: drive.google.com/drive/folders/1Kcu9TbIa9Z50pJ7S6hH9omzzD1pxIYZC | `swe_results.zip` (963.7 MB), `polyglot_results.tar.gz` (72.7 MB). Six runs (DGM, fixed editor, no archive; SWE-bench Verified and Polyglot), 80 iterations each. Per agent: parent, proposal text, per-task outcome | Claude 3.5 Sonnet (New) for self-modification, o1 for diagnosis, o3-mini as Polyglot executor | Folder opened, file list verified; contents described by arXiv 2610.14662. The Polyglot no-archive run is partial (20 attempts) |
| DGM node table and small-model self-edit data | Ancillary files of arXiv 2610.14662 (arxiv.org/src/2610.14662v1/anc), 143 files | `data/dgm_nodes.json` (890 KB), `data/dgm_gens.json`; `data/lamarck/children_clean.jsonl`, `children_bugged.jsonl`; `data/v2/children_qwen4b_main.jsonl`, `children_phi4mini_main.jsonl`, `methods_*.jsonl`, `gepa_qwen4b.jsonl`, `scores_outputs_*.json`: every editor output, revised playbook, and parent and child score on BIG-Bench Hard and a shop agent | Qwen3-4B-Instruct-2507 and Phi-4-mini, each editing itself (vLLM, bf16) | File list verified. The only released set in which small open-weight models modify themselves and every child is scored |
| HyperAgents experiment logs | Google Drive folder linked in the HyperAgents README: drive.google.com/drive/folders/164fKQWgLM18foOzSnpv0F_I3TNpX8u8- | `outputs_os.zip` (16.06 GB). Four domains, 5 runs each, 80–200 iterations | Claude 4.5 Sonnet as meta agent; GPT-4o, o4-mini, o3-mini as task models | Folder opened, file verified; archive not unpacked |
| ADAS archives | github.com/ShengranHu/ADAS, `results/*_gpt3.5_results.json` | 5 domains (ARC, DROP, GPQA, MGSM, MMLU), 27–36 entries each, 164 in total including seed agents; fields `thought`, `name`, `code`, `generation`, `fitness` (bootstrap interval and median), `test_fitness` | gpt-4o-2024-05-13 proposes, gpt-3.5-turbo-0125 executes | Files read and counted |
| AFlow raw experiment data | Google Drive, fetched by `data/download_data.py` in the AFlow repo | Workflows and prompts of each iteration with validation trajectories; best workflow per dataset with test results | Claude-3.5-sonnet optimizer; GPT-4o-mini and others as executors | Stated in the README; link not opened |
| GEPA experiment runs | github.com/gepa-ai/gepa-artifact, `experiment_runs_data.tar.gz` (git-lfs) | "prompts, experiment logs" of the paper runs (GEPA, MIPROv2, GRPO, ablations) | Qwen3 8B and GPT-4.1 mini per the paper | Stated in the README; archive not inspected |
| Autoresearch cross-platform experiments | Hugging Face `davegraham/autoresearch-experiments` (CC-BY-4.0) | 2,637 experiments; agent's description of the change, `val_bpb`, status keep / discard / crash, agent notes; no code diff column | Claude Sonnet 4.0 and 4.6 as agent | Card read |
| Autonomous nanoGPT speedrun archive | github.com/PrimeIntellect-ai/experiments-autonomous-speedrunning (no license detected, 276 MB) and Hugging Face `evo-hq/autoresearch-novelty-bench` (Apache-2.0 for derived tables) | 10,380 training runs, 646 idea write-ups, 3,249 variant-level proposals with `variant.py`, 337,648 per-checkpoint validation-loss rows; code linked for 95.6% of runs | Claude Code and Codex agents | Card read; base repo metadata verified |
| Karpathy-autoresearch ideator distillation | Hugging Face `AlexWortega/karp-autoresearch-distill` (Apache-2.0) | Harvested `train.py` edit ideas with outcomes, Opus 4.8 as teacher | Claude Opus 4.8 | Metadata and file list verified; card not read |
| EV-estimation | github.com/autolab-ai/EV-estimation (MIT), data for arXiv 2610.22599 | `data/ideas.jsonl`: 288 ML ideas on 8 MLE-bench Lite tasks with idea text, code diff, scores before and after; `data/predictions.jsonl`: predictions of five frontier models (direction accuracy 69–82%, R² 0.13–0.49) | Ideas written and implemented by GPT-6 Astra, Fable 5.1, Kimi K3 | README read |
| SOAR programs and checkpoints | Hugging Face `julien31/soar_arc_train_5M` (MIT) and checkpoints `julien31/Soar-qwen-7b`, `-14b`, `-32b`, `-72b`, `Soar-mistral-123b` | 5M ARC programs with execution results; one finetuned checkpoint per model after the self-improvement iterations | Qwen-2.5-Coder 7B / 14B / 32B and larger | Dataset metadata verified; checkpoint names from the README |
| Harness-evolution grid | arXiv 2605.30621, Table 5; code branch `release/harness-evolution` of github.com/A-EVO-Lab/a-evolve | Pass rates for 7 evolver models × 6 solver models × 3 benchmarks | Includes Qwen3.5-9B and Qwen3-32B | Table in the paper; release of the evolved harnesses not verified |
| RSEA per-task results | arXiv 2606.28374 says the harness, baseline re-implementations and per-task result JSONs are released | Seven methods on Qwen2.5-7B and Qwen3-30B-A3B | Local Qwen models served with vLLM | UNVERIFIED: no URL found |

Not trajectories: `google-deepmind/alphaevolve_results` holds final results only. HGM, SICA, Gödel Agent, SEAL, Meta^n, ShinkaEvolve, ThetaEvolve, Meta-Harness and ACE release code without run logs, as far as their READMEs and papers state.

## 4. Full table of screened methods

Stars and last push are GitHub API values of 2026-11-19. "License" is the license detected by GitHub; README statements are given where they differ.

| # | Method | Paper (arXiv id; first author; first version) | Venue as found | Repository (license; last push; stars) | Modifies | Verdict |
|---|---|---|---|---|---|---|
| 1 | GEPA | 2507.19457; Lakshya A Agrawal; 2025-07-25 | ICLR 2026 (Oral), per arXiv comment | github.com/gepa-ai/gepa (MIT; 2026-11-09; 7500) | prompt | Recommended (prompt level) |
| 2 | ACE (Agentic Context Engineering) | 2510.04618; Qizheng Zhang; 2025-10-06 | ICLR 2026, per arXiv comment | github.com/ace-agent/ace (Apache-2.0; 2026-08-24; 1466) | memory / playbook | Recommended (memory level) |
| 3 | AFlow | 2410.10762; Jiayi Zhang; 2024-10-14 | ICLR 2025 (Oral), per repo description | github.com/FoundationAgents/AFlow (MIT; 2025-12-25; 637) | workflow graph (code) | Recommended (workflow level) |
| 4 | Meta^n | 2608.24735; Zae Myung Kim; 2026-08-25 | NeurIPS 2026, per arXiv comment | github.com/minnesotanlp/meta-n (MIT; 2026-08-26; 90) | harness code (wrapper layers) | Recommended (harness code; same model proposes and solves; 31B open-weight results) |
| 5 | HyperAgents (DGM-H) | 2603.19461; Jenny Zhang; 2026-03-19 | arXiv (no venue listed) | github.com/facebookresearch/HyperAgents (NOASSERTION [README badge: CC BY-NC-SA 4.0 (GitHub API reports NOASSERTION)]; 2026-07-31; 2914) | harness code incl. meta agent | Recommended (harness code; released logs; largest local models only) |
| 6 | SEAL (Self-Adapting LLMs) | 2506.10943; Adam Zweiger; 2025-06-12 | arXiv (venue not in arXiv metadata) | github.com/Continual-Intelligence/SEAL (MIT; 2025-08-01; 1887) | weights (LoRA) via self-edit | Recommended (weight level) |
| 7 | autoresearch (Karpathy) | no paper | software project, no paper | github.com/karpathy/autoresearch (none detected [README says MIT; no LICENSE file at master (HTTP 404) and GitHub API reports no license]; 2026-03-26; 100273) | training script | Reserve; use third-party archives as data first |
| 8 | Darwin Godel Machine (DGM) | 2505.22954; Jenny Zhang; 2025-05-29 | ICLR 2026 listing seen in search results (iclr.cc page not opened) | github.com/jennyzzt/dgm (Apache-2.0; 2025-08-13; 2531) | harness code (coding agent) | Data only: released logs; USD 22,000 per run |
| 9 | Huxley-Godel Machine (HGM) | 2510.21614; Wenyi Wang; 2025-10-24 | ICLR 2026 (Oral), per repo README | github.com/metauto-ai/HGM (Apache-2.0; 2026-02-07; 449) | harness code (coding agent) | Reserve: vLLM branch exists; 347-517 CPU-hours per 800 evaluations, Docker |
| 10 | ADAS (Meta Agent Search) | 2408.08435; Shengran Hu; 2024-08-15 | ICLR 2025, per repo description | github.com/ShengranHu/ADAS (Apache-2.0; 2025-01-28; 1668) | agent code (forward function) | Reserve for workflow level; released archives usable as data |
| 11 | SICA (Self-Improving Coding Agent) | 2504.15228; Maxime Robeyns; 2025-04-21 | arXiv (comment: submitted as a preprint to NeurIPS 2025) | github.com/MaximeRobeyns/self_improving_coding_agent (MIT; 2025-04-23; 424) | harness code (coding agent) | Screened out: about USD 7,000 per 15 iterations, Docker, 15 candidates per run |
| 12 | Godel Agent | 2410.04444; Xunjian Yin; 2024-10-06 | ACL 2025 main, per arXiv comment | github.com/Arvid-pku/Godel_Agent (MIT; 2025-09-17; 244) | runtime code (monkey patching) | Screened out: unsandboxed and unstable (14% of runs end below the start) |
| 13 | OpenEvolve | no paper | software project (open-source implementation of AlphaEvolve) | github.com/algorithmicsuperintelligence/openevolve (Apache-2.0; 2026-11-19; 7815) | program code / prompts | Reserve: best logging (evolution_trace), api_base config |
| 14 | Self-Developing | 2410.15639; Yoichi Ishibashi; 2024-10-21 | NAACL 2025 main, per arXiv comment | none found (paper text and one web search) | weights via LLM-written merge functions | No public code; design reusable as a training-free weight-level loop |
| 15 | STOP (Self-Taught Optimizer) | 2310.02304; Eric Zelikman; 2023-10-03 | COLM 2024, per arXiv comment | github.com/microsoft/stop (MIT; 2024-01-01; 58) | scaffold code | Screened out: degrades with GPT-3.5 and Mixtral; repo inactive since 2024-01 |
| 16 | OPRO | 2309.03409; Chengrun Yang; 2023-09-07 | ICLR 2024, per arXiv comment | github.com/google-deepmind/opro (Apache-2.0; 2024-12-04; 793) | prompt | Screened out: superseded by GEPA; weak with small optimizers |
| 17 | Revisiting OPRO (small-scale LLMs as optimizers) | 2405.10276; Tuo Zhang; 2024-05-16 | arXiv | not searched | prompt | Evidence only (small optimizers) |
| 18 | PromptBreeder | 2309.16797; Chrisantha Fernando; 2023-09-28 | arXiv | no official code known; not searched in depth | prompt and mutation prompt | Screened out: no official code found |
| 19 | TextGrad | 2406.07496; Mert Yuksekgonul; 2024-06-11 | Nature, per repo description | github.com/zou-group/textgrad (MIT; 2025-07-25; 3800) | prompt / text variables | Prompt-level alternative; not read in detail |
| 20 | DSPy MIPROv2 | 2406.11695; Krista Opsahl-Ong; 2024-06-17 | EMNLP 2024, per arXiv comment | github.com/stanfordnlp/dspy (MIT; 2026-11-19; 39138) | prompt: instructions and demonstrations | Prompt-level baseline (runs inside DSPy next to GEPA) |
| 21 | Trace / OptoPrime | 2406.16218; Ching-An Cheng; 2024-06-23 | arXiv | github.com/microsoft/Trace (MIT; 2026-06-17; 766) | prompts and code parameters | Not read in detail |
| 22 | EvoPrompt | 2309.08532; Qingyan Guo; 2023-09-15 | ICLR 2024, per arXiv comment | github.com/beeevita/EvoPrompt (MIT; 2025-09-22; 255) | prompt | Screened out: superseded |
| 23 | Dynamic Cheatsheet | 2504.07952; Mirac Suzgun; 2025-04-10 | arXiv | github.com/suzgunmirac/dynamic-cheatsheet (MIT; 2026-03-12; 280) | memory (cheatsheet) | Memory-level alternative; collapses on some local-backbone tasks |
| 24 | Reflexion | 2303.11366; Noah Shinn; 2023-03-20 | NeurIPS 2023, per repo description | github.com/noahshinn/reflexion (MIT; 2025-01-14; 3436) | per-task reflection memory | Screened out: no persistent modification |
| 25 | ExpeL | 2308.10144; Andrew Zhao; 2023-08-20 | AAAI-24, per arXiv comment | github.com/LeapLabTHU/ExpeL (Apache-2.0; 2024-12-20; 251) | memory (insights) | Screened out: older memory method |
| 26 | ReasoningBank | 2509.25140; Siru Ouyang; 2025-09-29 | ICLR 2026, per arXiv comment | github.com/google-research/reasoning-bank (Apache-2.0; 2026-08-05; 645) | memory (strategies) | Memory-level alternative; not read in detail |
| 27 | MemEvolve | 2512.18746; Guibin Zhang; 2025-12-21 | ICML 2026, per repo description | github.com/bingreeky/MemEvolve (Apache-2.0; 2026-05-05; 288) | memory architecture code | Not read in detail |
| 28 | ShinkaEvolve | 2509.19349; Robert Tjarko Lange; 2025-09-17 | arXiv | github.com/SakanaAI/ShinkaEvolve (Apache-2.0; 2026-11-19; 1527) | program code | Reserve: local models supported; needs an embedding server |
| 29 | AlphaEvolve | 2506.13131; Alexander Novikov; 2025-06-16 | arXiv (white paper) | github.com/google-deepmind/alphaevolve_results (Apache-2.0; 2026-01-05; 306) | program code | No method code (results repo only) |
| 30 | ThetaEvolve | 2511.23473; Yiping Wang; 2025-11-28 | arXiv | github.com/ypwang61/ThetaEvolve (Apache-2.0; 2026-02-27; 184) | program code and weights (RL) | Screened out: 8xA100 and 200K+ programs per run |
| 31 | SOAR | 2507.14172; Julien Pourcel; 2025-07-10 | ICML 2025 (PMLR 267) | github.com/flowersteam/SOAR (MIT; 2025-09-17; 57) | weights (finetune on own search) | Data only: 5M programs and checkpoints released; too costly to run |
| 32 | Absolute Zero Reasoner | 2505.03335; Andrew Zhao; 2025-05-06 | arXiv | github.com/LeapLabTHU/Absolute-Zero-Reasoner (MIT; 2025-08-24; 1932) | weights (self-play RL) | Screened out: no discrete candidates |
| 33 | MASS (Multi-Agent Self-Supervision) | 2610.12176; Hyunin Lee; 2026-10-08 | arXiv | github.com/SakanaAI/mass (none detected; 2026-10-09; 342) | workflow text and weights (SFT) | Screened out: SFT on six H100s; evidence at 27B |
| 34 | Meta-Harness | 2603.28052; Yoonho Lee; 2026-03-30 | arXiv | github.com/stanford-iris-lab/meta-harness-tbench2-artifact (none detected; 2026-03-26; 1255) | harness code | Screened out: search code not public; proposer is Claude Code |
| 35 | HarnessBank | 2607.13683; Xiaotian Luo; 2026-07-15 | arXiv | none (paper: code available upon acceptance) | harness (prompt, knowledge, runtime, config) | Screened out: no code; evidence at 27B |
| 36 | A-Evolve harness-evolution study | 2605.30621; Minhua Lin; 2026-05-28 | EMNLP 2026 main, per arXiv comment | github.com/A-EVO-Lab/a-evolve (none detected [README badge: CC BY-NC 4.0]; 2026-11-06; 859) | harness skills / prompts / memory | Evidence for the self-versus-other design; heavy benchmarks |
| 37 | Harness^2 | 2610.14224; Ruiyao Xu; 2026-10-09 | arXiv | github.com/google-research/harness2 (Apache-2.0; 2026-11-02; 24466) | harness components | Not read in detail; large API models |
| 38 | RSEA | 2606.28374; Michael Nguyen; 2026-06-17 | arXiv | no URL in the paper text read | strategy / skills / playbook text | Evidence on local backbones; no code URL |
| 39 | RSIAgent | 2609.15364; Sibo Zhu; 2026-09-14 | arXiv | github.com/AetherLabsAI/RSIAgent (Apache-2.0; 2026-10-02; 615) | environment memory | Screened out: computer-use environments |
| 40 | Live-SWE-agent | 2511.13646; Chunqiu Steven Xia; 2025-11-17 | arXiv | github.com/OpenAutoCoder/live-swe-agent (MIT; 2026-01-19; 470) | tools created per task | Screened out: per-task evolution |
| 41 | ScoreFlow | 2502.04306; Yinjie Wang; 2025-02-06 | arXiv | github.com/Gen-Verse/ScoreFlow (none detected; 2025-05-22; 99) | workflow generator weights | Not read in detail |
| 42 | MaAS | 2502.04180; Guibin Zhang; 2025-02-06 | ICML 2025 (Oral), per repo description | github.com/bingreeky/MaAS (none detected; 2025-11-13; 292) | agentic supernet | Not read in detail |
| 43 | AgentSquare | 2410.06153; Yu Shang; 2024-10-08 | arXiv | github.com/tsinghua-fib-lab/AgentSquare (none detected; 2025-11-04; 235) | modular agent design | Not read in detail; has its own performance predictor |
| 44 | Predict Before You Modify (IDM) | 2610.13991; Zixuan Xie; 2026-09-26 | arXiv | anonymous.4open.science/r/Predictive-self-evolution/ (link from the paper; not opened, UNVERIFIED) | HyperAgents code + outcome forecaster | Closest prior work to the project; not a method to run |
| 45 | Aspire (benchmark) | 2608.31111; Yuhao Wu; 2026-08-31 | arXiv | project page self-developing-agents.github.io (from arXiv comment; not opened) | weights and harness (benchmark) | Evidence on base rates with Qwen3.5-4B/9B |
| 46 | Evo-Bench (benchmark) | 2608.09096; Lisheng Huang; 2026-08-10 | arXiv | not searched | harness (benchmark) | Not read in detail |
| 47 | Test-time Recursive Thinking | 2602.03094; Yufan Zhuang; 2026-02-03 | arXiv | not searched | per-problem refinement | Screened out: no persistent modification |
| 48 | Self-Rewarding Language Models | 2401.10020; Weizhe Yuan; 2024-01-18 | ICML 2024, per arXiv comment | not searched | weights (iterative DPO) | Screened out: two or three updates per run |
| 49 | LMSI (Large Language Models Can Self-Improve) | 2210.11610; Jiaxin Huang; 2022-10-20 | arXiv | not searched | weights (self-training) | Screened out: single update |

## 5. Detailed extraction

### 5.1 GEPA

- Modification and artefact. One step rewrites the instruction prompt of one module of a compound LLM program (module chosen round-robin). The artefact is the new prompt text; candidates form a lineage tree. The current library also exposes `optimize_anything`, which treats code or configuration as text.
- Real evaluation. A candidate is scored on a minibatch of 3 training examples; only if that score improves is it scored on the full Pareto set, which is the validation split. Splits: HotpotQA 150 / 300 / 300, IFBench 150 / 300 / 294, HoVer 150 / 300 / 300, PUPA 111 / 111 / 221, AIME (90 earlier questions split between train and validation, 2025 questions as test, each repeated 5 times), LiveBench-Math 368 questions in three equal parts. Rollout budgets per run: HotpotQA 6,871, IFBench 3,593, HoVer 7,051, PUPA 2,426, AIME-2025 1,839, LiveBench-Math 1,839. Cost of the GPT-4.1 mini GEPA runs: USD 86. Tokens and wall-clock are not given in the parts read.
- Models. Task models Qwen3 8B and GPT-4.1 mini. The reflection model used with Qwen3 8B is not named in the parts read. Qwen3 8B settings: temperature 0.6, top-p 0.95, top-k 20, up to 16,384 context tokens.
- Open-weight results. Qwen3 8B aggregate 45.23 → 54.85 (+9.62); MIPROv2 +2.61, GRPO with 24,000 rollouts +3.68. Per benchmark: HotpotQA 42.33 → 62.33, HoVer 35.33 → 52.33, PUPA 80.82 → 91.85, IFBench 36.90 → 38.61, AIME-2025 27.33 → 32.00, LiveBench-Math 48.70 → 51.95. Third-party: with Qwen3-4B editing a clean playbook on BIG-Bench Hard, GEPA changes held-out accuracy by −0.3 points and by +14.4 when the parent contains a planted faulty rule (arXiv 2610.14662); GEPA 63.9 against ReAct 64.6 on ALFWorld with Qwen2.5-7B (arXiv 2606.28374).
- Candidates and base rate. Not reported. The appendix shows search trees and, for PUPA, node scores (node 0: 82.26, node 2: 90.99, node 11: 97.6).
- Running it. `task_lm` and `reflection_lm` are LiteLLM strings or callables; `run_dir` stores the optimisation state; no Docker. PUPA uses an LLM judge that reads `OPENAI_API_KEY` in the artifact code and is to be avoided offline.
- Released logs. `gepa-ai/gepa-artifact` ships `experiment_runs_data.tar.gz`.

### 5.2 ACE

- Modification and artefact. A Generator solves a task, a Reflector extracts lessons, a Curator emits delta entries that non-LLM logic merges into a playbook of bullets with helpful and harmful counters. The repo writes `curator_operations_diff.jsonl`, `bullet_usage_log.jsonl`, `intermediate_playbooks/` and `detailed_llm_logs/`.
- Real evaluation. Offline mode: adaptation on the training split, validation every 100 steps, test accuracy with the final or best playbook. Online mode: accuracy while the playbook is updated every 15 samples. Reported costs: AppWorld offline 9,517 s and 357 rollouts (GEPA 53,898 s and 1,434); FiNER online 5,503 s and USD 2.9 (Dynamic Cheatsheet 65,104 s and USD 17.7). Task counts are not given in the parts read.
- Models. DeepSeek-V3.1 in all three roles. Also GPT-OSS-120B (AppWorld offline 34.6 → 40.5), GPT-5.1 and Llama-3.3-70B-Instruct (smaller gains). No model of 30B or less.
- Third-party small-model evidence (arXiv 2606.28374, re-implementation): ALFWorld with Qwen2.5-7B, ACE 66.9 against ReAct 64.6; with Qwen3-30B-A3B, τ-bench 40.0 against 41.7 and WebShop 0.453 against 0.429.
- Candidates and base rate. One curator call per training sample by default; no share of helpful deltas is reported. The paper states robustness to noisy reflections.
- Running it. `utils.py` builds `openai.OpenAI(api_key, base_url)` for four fixed providers; pointing it to vLLM is a one-line change. Default `playbook_token_budget` is 80,000 tokens.
- Released logs. None stated.

### 5.3 AFlow

- Modification and artefact. Each MCTS round selects a parent workflow and the optimizer makes one modification to its code or prompts (adds an operator, changes a prompt, rewires edges). The experience record stores parent, modification and average score.
- Real evaluation. Five executions on the validation split, which is 20% of the data (seed 42): HumanEval, MBPP and GSM8K in full, MATH 617 problems, HotpotQA and DROP 1,000 samples each. 20 rounds; early stop when the top-3 average is unchanged for 5 rounds.
- Models. Optimizer Claude-3.5-sonnet; executors GPT-4o-mini-0718, DeepSeek-V2.5, GPT-4o-0513, Claude-3.5-sonnet-0620. No small open-weight model.
- Gains. Average 80.3 against 76.0 for the best manual baseline and 67.2 for ADAS.
- Candidates and base rate. About 20 per run. The share of improving rounds is not reported; failed rounds are described in a case study.
- Running it. `config/config2.yaml` holds `base_url`, `api_key` and model per name; `run.py --dataset MATH --max_rounds 20 --validation_rounds 5`. Datasets download from Google Drive.
- Released logs. Raw experiment data with the workflows, prompts and validation trajectories of each iteration (README).

### 5.4 Meta^n

- Modification and artefact. A single fixed meta-operation Ω is applied repeatedly. Each call writes a code bundle: a `pre_process` function that runs before each solver call and a library of helper functions. The solver and earlier layers are not mutated. Records: per-task traces, the stack of layer code, an evolutionary archive of candidate chains (`archive/index.json`), `llm_io/*.jsonl`.
- Real evaluation. Eight benchmark families: CO-Bench (36 tasks), Symptom2Disease (22 classes), LawBench charge prediction, TerminalBench 2.0 (89), AlphaEvolve Math (15–16), symbolic regression (4 domains), AlgoTune (8), ARC-AGI-2 (120). Tokens per Gemma run, single-shot / agentic: CO-Bench 5.3M / 36.1M, Symptom2Disease 422K / 1.7M, LawBench 761K / 2.3M, TerminalBench 3.7M / 35.6M, AlphaEvolve Math 2.9M / 25.7M, symbolic regression 12.1M / 21.7M, AlgoTune 1.1M / 6.9M. Wall-clock: CO-Bench about 3 h and 10 h; TerminalBench agentic about 28 h.
- Models. Gemma 4 31B-IT and GPT-5.2; the same model runs the solver and every Ω call. Appendix G describes a "locally served quantized Gemma backbone"; the serving stack and hardware are not given in the parts read.
- Open-weight results (Gemma, archive-best against OpenEvolve and Gödel Agent): CO-Bench 0.851 / 0.814 / 0.451; Symptom2Disease 0.733 / 0.718 / 0.710; LawBench 0.815 / 0.745 / 0.775; AlphaEvolve Math 0.869 / 0.802 / 0.581.
- Candidates and base rate. 33 / 29 candidates on CO-Bench, 61 on Symptom2Disease, 92 / 115 on TerminalBench. Every chain improves from depth 1 to depth 2 (mean +0.113); 41% of (chain, task) pairs regress at depth 3; realised depths 3–6.
- Running it. Python ≥ 3.11, `--base-url --api-key --model`, Docker only for TerminalBench and SWE-bench.
- Released logs. Not stated.

### 5.5 HyperAgents (DGM-H)

- Modification and artefact. Task agent and meta agent live in one editable codebase; the meta agent may modify any part of it, including itself. A child is added to the archive if it is valid. The artefact is the diff against the parent.
- Real evaluation. Splits (train / validation / test): Polyglot 60 / – / 165, paper review 100 / 100 / 100, robotics reward design 6 / – / 6, IMO-GradingBench 100 / 100 / 100. Staged: 10 tasks, then the rest. Tokens per evaluation: Polyglot 0.89M, paper review 0.5M, IMO grading 0.11M, robotics 0.006M. Self-modification: about 33M tokens per 100 iterations. A 100-iteration run on paper review plus robotics totals about 83.6M tokens.
- Models (self-modification / evaluation): Polyglot Claude 3.5 Sonnet (New) / o3-mini; paper review Claude 4.5 Sonnet / GPT-4o; robotics Claude 4.5 Sonnet / Claude 4.5 Sonnet; IMO grading Claude 4.5 Sonnet / o4-mini. No open-weight model.
- Candidates and base rate. 80–200 iterations per run, 5 runs. No per-candidate improvement rate. imp@50 on IMO grading: 0.630 (CI 0.540–0.630) for transferred hyperagents against 0.0 for the initial meta agent.
- Running it. LiteLLM in `agent/llm.py`; Docker image; `python generate_loop.py --domains <domain>`; executes untrusted generated code. License CC BY-NC-SA 4.0.
- Released logs. `outputs_os.zip`, 16.06 GB.

### 5.6 SEAL

- Modification and artefact. The model writes a self-edit and is finetuned on it with LoRA. Knowledge incorporation: the self-edit is a list of implications of a passage. Few-shot ARC: the self-edit is a JSON object with augmentation flags, training strategy, learning rate and epochs.
- Real evaluation. After the LoRA update the model answers the passage questions without context, or predicts the held-out ARC output. 30–45 s per self-edit. Knowledge incorporation: 50 contexts per round, 5 self-edits each, 3 seeds, 2 ReST-EM rounds, about 6 h per round on H100 GPUs; evaluation on 200 articles and 974 questions. ARC: 11 training tasks × 15 self-edits, 8 evaluation tasks × 5 self-edits, 2–3 h on one GPU.
- Models. Qwen2.5-7B (and 3B) and Llama-3.2-1B-Instruct; the same model writes the self-edit and receives the update.
- Gains. SQuAD single passage 33.5% → 47.0%; ARC 20% → 72.5%.
- Base rate. On ARC, 72.5% of the 40 evaluation self-edits lead to a correct output after RL, against 20% before RL. The training-time reward rate is not reported.
- Running it. A ZMQ "TTT server" does finetune-and-evaluate; SLURM scripts; README states 2 A100/H100 GPUs and requires `OPENAI_API_KEY`.
- Released logs. None stated.

### 5.7 DGM (data only)

- Modification and artefact. A diagnosis model (o1) reads the agent's code and evaluation logs and proposes one improvement; the coding agent implements it on its own codebase. Example of the best SWE-bench diff: a patch-validity check and a retry loop with `max_retries=3`.
- Real evaluation. SWE-bench: 10 tasks, +50, +140 for top agents; Polyglot: 10, +50. 80 iterations. Cost: 60 SWE-bench tasks about USD 350 with Claude 3.5 Sonnet (New); 60 Polyglot tasks about USD 5 with o3-mini; full SWE-bench run about USD 22,000 and two weeks.
- Base rates. 51.3% of generated agents keep basic code-editing functionality (32.5% in both ablations). From the released logs (arXiv 2610.14662): viability 49% on SWE-bench and 75% on Polyglot when the agent edits itself, 33% and 23% with a fixed editor; mean parent-to-child score change on SWE-bench +1.1 points (n = 39); 12 of 145 modifications repaired their targeted failure against 16.4 expected by chance.
- Running it. `llm.py` has fixed branches for Anthropic, OpenAI, DeepSeek and OpenRouter; Docker; SWE-bench images.

### 5.8 HGM (reserve)

- Modification and artefact. Same initial coding agent as DGM; children are git diff patches arranged in a tree.
- Real evaluation. Expansion and evaluation are decoupled; one (agent, task) pair is evaluated at a time, both chosen by Thompson sampling. 800 task evaluations: 517 CPU-hours on SWE-Verified-60 and 347 on Polyglot (DGM 1,231 and 2,385). About USD 5,000 for all experiments of the three compared methods. One-hour limit per agent execution.
- Models. SWE-Verified: GPT-5 proposes, GPT-5-mini executes. Polyglot: Qwen3-Coder-480B-A35B-Instruct (AutoRound int4/int8) proposes, Qwen3-Coder-30B-A3B-Instruct executes.
- Open-weight result. Polyglot with the 30B executor: 20.3 → 30.5 (HGM), 27.1 (DGM), 25.4 (SICA).
- Predictor-relevant statistic. An agent's own benchmark score is a weak estimate of the quality of its descendants: correlation with empirical clade metaproductivity 0.285–0.444 for the DGM and SICA estimators, 0.626–0.778 for HGM's.
- Running it. `llm.py` contains a `vllm` branch (`http://<host>:8000/v1`); Docker.

### 5.9 ADAS (reserve; archives usable as data)

- Modification and artefact. Each iteration the meta agent writes a new agent as a `forward()` function, stored with a thought and a name.
- Real evaluation. ARC: 20 validation and 60 test questions, 5 repeats, 25 iterations. DROP, MGSM, MMLU: 128 validation and 800 test, once; GPQA: 32 and 166, 5 repeats; 30 iterations. Cost per run about USD 500 (ARC) and USD 300 (reasoning domains).
- Models. gpt-4o-2024-05-13 proposes; gpt-3.5-turbo-0125 executes. Transfer to Claude-Haiku, GPT-4o and Claude-Sonnet on ARC.
- Base rate. Not reported; computable from the released archives (27–36 scored entries per domain).

### 5.10 SICA and Gödel Agent (screened out for running)

- SICA: the best archived agent edits its own codebase; utility mixes score, cost and time; 50 SWE-bench Verified and 50 LiveCodeBench questions per iteration; 15 iterations cost about USD 7,000; about one hour per meta-improvement step; Sonnet 3.5 v2 with o3-mini for reasoning. On AIME and GPQA the scaffold gave no gain over o3-mini alone (76% average against 87% and 79%). Docker is mandatory.
- Gödel Agent: rewrites its own runtime code by monkey patching; gpt-4o proposes, gpt-3.5-turbo executes; about USD 15 per 30-iteration run. Over 100 MGSM trials: 4% terminate unexpectedly, 92% show a temporary performance drop, 14% end below the initial policy. With Gemma 4 31B-IT as a baseline in the Meta^n paper it reaches 0.451 on CO-Bench against 0.814 for OpenEvolve.

### 5.11 OpenEvolve, ShinkaEvolve, ThetaEvolve

- OpenEvolve: evolves code inside `EVOLVE-BLOCK` markers by diffs; `llm.api_base` for any OpenAI-compatible server; cascade evaluation with thresholds 0.5 / 0.75 / 0.9; evaluator timeout 300 s; `evolution_trace` in JSONL, JSON or HDF5 with optional code, prompts and failed iterations. No released traces.
- ShinkaEvolve: diff edits, full rewrites and crossover; UCB1 choice among proposer models; novelty rejection through embeddings (default `text-embedding-3-small`); `programs.sqlite` stores every program with its score. Local models: `local/<model>@http://host:port/v1` for both LLMs and embeddings. Paper tasks: circle packing (150 generations), AIME 2024 scaffold design (75 generations, gpt-4.1-nano inside the scaffold), ALE-Bench LITE (50 generations). All paper proposers are API models.
- ThetaEvolve: one 8B open model (DeepSeek-R1-0528-Qwen3-8B) matches AlphaEvolve on circle packing (2.63598308 against 2.63586276) but samples 204.8K–307.2K programs per run on 8×A100; out of reach for one shared GPU.

### 5.12 autoresearch

- Modification and artefact. The agent edits `train.py` (model, optimizer, hyperparameters, loop); `prepare.py` is fixed. The artefact is the git diff and the agent's description.
- Real evaluation. A 5-minute training run and `val_bpb`; about 12 experiments per hour. Tested on one H100; the README lists settings to shrink the job (depth, sequence length, batch size, TinyStories).
- Running it. Designed for Claude Code or Codex; a local model needs its own agent harness. License: MIT according to the README; the repository has no LICENSE file.
- Data. Section 3 lists 2,637 and 10,380 scored experiments from third parties.

### 5.13 Self-Developing (arXiv 2410.15639)

- Modification and artefact. An algorithm-factory model writes model-improvement algorithms as Python functions (`merge_models(model_dict, device)`); applying one to the seed model and expert task vectors yields a new model. The factory is refined with DPO.
- Real evaluation. Dev accuracy of the merged model on 100 GSM8k examples or 600 MATH examples. 3,000 algorithms per iteration, 3 iterations; 100–300 of the 3,000 are executable.
- Models. Seed openchat-3.5-1210 (Mistral-7B); experts Abel-7B-002, OpenHermes-2.5-Mistral-7B, SciPhi-Mistral-7B-32k. GSM8k 70.1 → 76.1 (Task Arithmetic 71.9).
- Code. No public repository found. The design is a cheap weight-level alternative to SEAL if reimplemented: the candidate is a short function, the evaluation is one merge and one dev-set pass with no training.

### 5.14 Evidence on small open-weight models from 2026 papers

- arXiv 2610.14662: Qwen3-4B editing its own playbook on BIG-Bench Hard. Clean parent: 4 of 27 children score above the parent, mean −19.0 points. Parent with a planted faulty rule: 21 of 28, mean +5.4. Viable edits: 472 of 480 (Qwen3-4B), 480 of 492 (Phi-4-mini).
- arXiv 2608.31111 (Aspire): Qwen3.5-4B and 9B finetuned by agents from vague goals; 3 of 24 final checkpoints exceed the base model; one harness-evolution step with Qwen3.5-4B ends below the hand-built reference for all three decision models.
- arXiv 2606.28374 (RSEA): on Qwen2.5-7B and Qwen3-30B-A3B, GEPA, ACE and Dynamic Cheatsheet stay within a few points of ReAct; Dynamic Cheatsheet falls to 0.136 on WebShop against 0.429.
- arXiv 2605.30621: the quality of harness updates varies by at most 3.1 points across seven evolver models; Qwen3.5-9B writes the best SkillsBench update (3.8 points); the benefit depends on the solver (Qwen3-32B gains 4.4 points on SWE-bench Verified, Qwen3-235B 19.3).
- arXiv 2607.13683 (HarnessBank): frozen Qwen3.6-27B gains 5.1–15.4 points on seven benchmarks when Claude Opus 4.8 evolves the harness; code not released.
- arXiv 2610.12176 (MASS): Qwen3.6-27B improves on research benchmarks through workflow search plus SFT (ScienceAgentBench 28.7 → 31.8) and loses on coding (SWE-bench Verified 62.6 → 61.1); one SFT cycle takes 19 h on six H100s.
- arXiv 2405.10276: OPRO has limited effect with LLaMa-2 and Mistral 7B as optimizers. STOP: with GPT-3.5, 12% of runs give at least a 3% improvement, and with Mixtral performance degrades.

## 6. Verification notes

- arXiv metadata: `_work_B/arxiv_verified.jsonl` (export.arxiv.org API). GitHub metadata: `_work_B/gh_verified.jsonl` (api.github.com, unauthenticated). Hugging Face dataset metadata through huggingface.co/api/datasets.
- Paper contents were read from arxiv.org HTML versions; long pages were read in 100,000-character windows, and "not given in the parts read" marks facts that may sit in an unread window. Hyperagents appendix D and the STOP small-model section were read from the PDF text.
- Venue labels come from arXiv comments or repository descriptions and are attributed in `B_records.jsonl`. The DGM venue (ICLR 2026) was seen as a search-result link and the page was not opened.
- arXiv 2610.13991 carries a 2610 identifier with a first-version date of 2026-09-26 in the API.
- Not opened: the AFlow Google Drive data, the content of `experiment_runs_data.tar.gz`, the zip archives in the DGM and HyperAgents Drive folders, the anonymous code link of arXiv 2610.13991.
