# Builds B_records.jsonl from hand-extracted notes plus the API-verified metadata
# (arxiv_verified.jsonl from export.arxiv.org, gh_verified.jsonl from api.github.com, both fetched 2026-11-19).
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ax = {}
for line in open(os.path.join(HERE, 'arxiv_verified.jsonl'), encoding='utf-8'):
    r = json.loads(line)
    ax[re.sub(r'v\d+$', '', r['id'])] = r
gh = {}
for line in open(os.path.join(HERE, 'gh_verified.jsonl'), encoding='utf-8'):
    r = json.loads(line)
    if 'error' in r:
        continue
    gh[r['query'].lower()] = r
    gh[r['full_name'].lower()] = r

NS = 'not stated in the parts read'

def rec(name, arxiv=None, repo=None, venue=None, license_note=None, tier='screened', **kw):
    d = {'method': name, 'tier': tier}
    if arxiv:
        a = ax.get(arxiv)
        if a:
            d.update(arxiv_id=arxiv, title=a['title'], first_author=a['first_author'], n_authors=a['n_authors'],
                     published=a['published'], latest_version=a['id'], updated=a['updated'],
                     arxiv_comment=a['comment'], journal_ref=a['journal_ref'], paper_verified='arXiv API 2026-11-19')
        else:
            d.update(arxiv_id=arxiv, paper_verified='UNVERIFIED')
    else:
        d.update(arxiv_id=None, paper_verified='no paper (software project)' if repo else 'UNVERIFIED')
    d['venue'] = venue
    if repo:
        g = gh.get(repo.lower())
        if g:
            d.update(repo='https://github.com/' + g['full_name'], repo_verified='GitHub API 2026-11-19',
                     license_detected=g['license'], last_push=g['pushed_at'][:10], stars=g['stars'], repo_created=g['created_at'][:10])
        else:
            d.update(repo='https://github.com/' + repo, repo_verified='UNVERIFIED')
    else:
        d.update(repo=None, repo_verified='no public code found')
    if license_note:
        d['license_note'] = license_note
    d.update(kw)
    return d

R = []

# ---------------- detailed (recommended + runner-up) ----------------
R.append(rec('GEPA', '2507.19457', 'gepa-ai/gepa', venue='ICLR 2026 (Oral), per arXiv comment', tier='recommended',
    modification_type='prompt text (one module instruction of a compound LLM program per step); newer API optimize_anything also takes code/config as text',
    artefact='new instruction text for one module; lineage tree of candidates',
    real_evaluation='minibatch of 3 rollouts first; only if the minibatch score improves is the candidate scored on the full Pareto/validation set (gating built in)',
    benchmarks='HotpotQA 150/300/300, IFBench 150/300/294, HoVer 150/300/300, PUPA 111/111/221, AIME-2025 (90 earlier questions split train/val; 2025 test x5), LiveBench-Math 368 split in three',
    eval_cost_reported='rollout budget per run 1,839 (AIME, LiveBench-Math) to 7,051 (HoVer); GEPA cost for the GPT-4.1 mini runs reported as $86; tokens and wall-clock ' + NS,
    proposer_model='reflection LM; identity for the Qwen runs ' + NS,
    executor_model='Qwen3 8B and GPT-4.1 mini',
    same_model='not verified for the Qwen3 8B runs',
    open_weight_le30B='yes: Qwen3 8B aggregate 45.23 -> 54.85 (+9.62); HotpotQA 42.33->62.33, HoVer 35.33->52.33, PUPA 80.82->91.85, IFBench 36.90->38.61, AIME-2025 27.33->32.00, LiveBench-Math 48.70->51.95. Independent small-model evidence is weaker: Qwen3-4B clean playbook -0.3 held-out (arXiv 2610.14662); GEPA 63.9 vs ReAct 64.6 on ALFWorld with Qwen2.5-7B (arXiv 2606.28374)',
    candidates_per_run='not stated; budget-driven (hundreds of minibatch proposals for a 2k-7k rollout budget is an inference, not a reported number)',
    improve_share='not stated',
    local_endpoint='yes: task_lm / reflection_lm take a LiteLLM model string or a Python callable (src/gepa/api.py); DSPy adapter',
    docker='no', internet='only for dataset download',
    logs_released='yes, partly verified: gepa-ai/gepa-artifact ships experiment_runs_data.tar.gz (git-lfs) described as prompts and experiment logs; contents not inspected',
    notes='run_dir saves state; wandb/mlflow optional; Qwen3 8B sampled at temperature 0.6, top-p 0.95, top-k 20, context up to 16,384 tokens'))

R.append(rec('ACE (Agentic Context Engineering)', '2510.04618', 'ace-agent/ace', venue='ICLR 2026, per arXiv comment', tier='recommended',
    modification_type='memory / playbook (itemised bullets with helpful/harmful counters), updated by delta entries from Generator -> Reflector -> Curator and merged by non-LLM logic',
    artefact='curator delta operations (curator_operations_diff.jsonl), intermediate_playbooks/, bullet_usage_log.jsonl',
    real_evaluation='offline: train pass(es) then test accuracy with the playbook; online: accuracy while adapting; validation every eval_steps (default 100), playbook saved every save_steps (default 50)',
    benchmarks='AppWorld (normal and challenge), FiNER, XBRL Formula, DDXPlus, BIRD-SQL; task counts ' + NS,
    eval_cost_reported='AppWorld offline adaptation 9,517 s and 357 rollouts (GEPA: 53,898 s, 1,434 rollouts); FiNER online 5,503 s and $2.9 token cost (Dynamic Cheatsheet: 65,104 s, $17.7)',
    proposer_model='DeepSeek-V3.1 (Reflector, Curator)', executor_model='DeepSeek-V3.1 (Generator)', same_model='yes',
    open_weight_le30B='none in the paper (GPT-OSS-120B: 34.6 -> 40.5 on AppWorld offline; Llama-3.3-70B gains smaller). Third-party: ACE 66.9 vs ReAct 64.6 on ALFWorld with Qwen2.5-7B, 40.0 vs 41.7 on tau-bench with Qwen3-30B-A3B (arXiv 2606.28374)',
    candidates_per_run='one delta per training sample (curator_frequency=1) by default; counts not reported',
    improve_share='not stated',
    local_endpoint='no out of the box: utils.py hard-codes four providers (sambanova, together, openai, commonstack) with fixed base_url; all use openai.OpenAI(base_url=...), so a one-line patch is enough',
    docker='no for finance tasks; AppWorld needs its own environment', internet='dataset download only',
    logs_released='not stated; the code writes full per-step logs, so own runs give dense ground truth',
    notes='playbook_token_budget default 80,000 tokens, which exceeds small-model context windows unless reduced'))

R.append(rec('AFlow', '2410.10762', 'FoundationAgents/AFlow', venue='ICLR 2025 (Oral), per repo description', tier='recommended',
    modification_type='workflow graph expressed as code (nodes, operators, prompts, edges); one single-step modification per MCTS round',
    artefact='new workflow code plus prompts, and an experience record (parent, modification description, average score)',
    real_evaluation='each candidate workflow is executed 5 times on the validation split (20% of the data); mean and std; 20 rounds; early stop when top-3 average is unchanged for 5 rounds',
    benchmarks='HumanEval, MBPP, GSM8K (full sets), MATH (617 problems), HotpotQA and DROP (1,000 samples each); 20%/80% validation/test, seed 42',
    eval_cost_reported='dollar cost ' + NS + '; cost tracked in tokens',
    proposer_model='Claude-3.5-sonnet (optimizer)', executor_model='GPT-4o-mini-0718, DeepSeek-V2.5, GPT-4o-0513, Claude-3.5-sonnet-0620', same_model='no in the main setting',
    open_weight_le30B='none reported',
    candidates_per_run='about 20 (one per round)',
    improve_share='not stated; failed rounds described only qualitatively',
    local_endpoint='yes: config/config2.yaml takes base_url, api_key, model per model name',
    docker='no (generated code is executed locally)', internet='dataset download from Google Drive',
    logs_released='yes per README (not opened): raw experiment data on Google Drive with the workflows and prompts of each iteration and their validation trajectories, plus the best workflow per dataset with test results',
    notes='reported gain 80.3 vs 76.0 average for the best manual baseline; README warns some operators may have bugs after the migration from MetaGPT'))

R.append(rec('Meta^n', '2608.24735', 'minnesotanlp/meta-n', venue='NeurIPS 2026, per arXiv comment', tier='recommended',
    modification_type='harness code: each application of one fixed meta-operation emits a new wrapper layer (a Python pre_process function plus a solver helper library) around the solver stack',
    artefact='code bundle with a rationale block, pre_process block and solver_lib blocks; archive/index.json of candidate chains with scores; llm_io/*.jsonl',
    real_evaluation='candidate chain scored on the benchmark tasks; patience-based stopping, max depth 10 (4 for TerminalBench 2.0)',
    benchmarks='CO-Bench (36 tasks), Symptom2Disease (22 classes), LawBench charge prediction, TerminalBench 2.0 (89), AlphaEvolve Math (15-16), symbolic regression (4 domains), AlgoTune (8), ARC-AGI-2 (120)',
    eval_cost_reported='Gemma runs, tokens per run single-shot / agentic: CO-Bench 5.3M / 36.1M (33 / 29 candidates, about 3 h / 10 h), Symptom2Disease 422K / 1.7M (61 candidates), LawBench 761K / 2.3M, AlphaEvolve Math 2.9M / 25.7M, symbolic regression 12.1M / 21.7M, AlgoTune 1.1M / 6.9M; ARC-AGI-2 about $632 per seed with GPT-5.2',
    proposer_model='Gemma 4 31B-IT or GPT-5.2', executor_model='same model', same_model='yes',
    open_weight_le30B='yes at 31B: Gemma 4 31B-IT archive-best vs OpenEvolve / Godel Agent: CO-Bench 0.851 vs 0.814 / 0.451; Symptom2Disease 0.733 vs 0.718 / 0.710; LawBench 0.815 vs 0.745 / 0.775; AlphaEvolve Math 0.869 vs 0.802 / 0.581. No smaller model tested',
    candidates_per_run='29-115 depending on benchmark (Table 6)',
    improve_share='no overall rate; 41% of (chain, task) pairs regress at depth 3 on CO-Bench; every chain improves from depth 1 to depth 2',
    local_endpoint='yes: --base-url, --api-key, --model for any OpenAI-compatible endpoint (README names LM Studio, vLLM, Azure)',
    docker='optional; required only for TerminalBench / SWE-bench paths', internet='dataset download',
    logs_released='not stated; own runs write archive/index.json and per-candidate traces',
    notes='README calls the code a research prototype; repo created 2026-08-26 with a single push day'))

R.append(rec('HyperAgents (DGM-H)', '2603.19461', 'facebookresearch/Hyperagents', venue='arXiv (no venue listed)', tier='recommended',
    license_note='README badge: CC BY-NC-SA 4.0 (GitHub API reports NOASSERTION)',
    modification_type='harness code: the meta agent may edit any part of the hyperagent codebase, including the task agent and the meta agent itself',
    artefact='code diff of the child agent against its parent, stored in the archive with scores',
    real_evaluation='staged: Polyglot 10 then 50 more tasks; paper review 10 then 100; IMO grading 10 then 100; robotics reward design 3 then 6 repetitions',
    benchmarks='train/val/test: Polyglot 60/-/165; paper review 100/100/100; robotics reward design 6/-/6; IMO-GradingBench 100/100/100',
    eval_cost_reported='tokens per evaluation: Polyglot 60 tasks 0.89M (o3-mini), paper review 100 tasks 0.5M (GPT-4o), IMO-GradingBench 100 tasks 0.11M (o4-mini), robotics 6 tasks 0.006M; self-modification about 33M tokens per 100 iterations',
    proposer_model='Claude 4.5 Sonnet (Claude 3.5 Sonnet (New) for Polyglot)', executor_model='GPT-4o (paper review), o4-mini (IMO grading), Claude 4.5 Sonnet (robotics), o3-mini (Polyglot)', same_model='only in robotics',
    open_weight_le30B='none reported',
    candidates_per_run='80 (Polyglot), 100 (paper review, robotics), up to 200 (IMO grading); 5 runs each',
    improve_share='not stated; imp@50 = 0.630 for transferred hyperagents vs 0.0 for the initial meta agent on IMO grading',
    local_endpoint='yes through LiteLLM (agent/llm.py calls litellm.completion); not documented in the README, which lists only OpenAI / Anthropic / Gemini keys',
    docker='yes (README builds a Docker image; executes untrusted model-generated code)', internet='package mirror inside the sandbox',
    logs_released='yes per README: Google Drive folder https://drive.google.com/drive/folders/164fKQWgLM18foOzSnpv0F_I3TNpX8u8- (folder not opened); the paper states all experiment logs are open-sourced',
    notes='arXiv 2610.13991 (Predict Before You Modify) is built on this codebase and predicts task-level outcomes of a modification before evaluation'))

R.append(rec('SEAL (Self-Adapting LLMs)', '2506.10943', 'Continual-Intelligence/SEAL', venue='arXiv (venue not in arXiv metadata)', tier='recommended',
    modification_type='model weights (LoRA) through a self-generated self-edit: synthetic finetuning data (knowledge incorporation) or a JSON config of augmentations, learning rate, epochs and loss strategy (few-shot ARC)',
    artefact='self-edit text (implications of a passage) or JSON tool config',
    real_evaluation='apply the self-edit by LoRA finetuning, then score the adapted model on the downstream questions / held-out ARC output',
    benchmarks='SQuAD v1.1 passages (evaluation on 200 articles, 974 questions; 50 contexts per RL round, 5 self-edits each, 3 seeds); ARC subset of 11 training and 8 evaluation tasks, 15 self-edits per training task',
    eval_cost_reported='30-45 s per self-edit evaluation; about 6 h per ReST-EM round on 2xH100 (knowledge incorporation); 2-3 h on one GPU for ARC; README: all experiments run with 2 A100/H100 GPUs',
    proposer_model='Qwen2.5-7B (also 3B) / Llama-3.2-1B-Instruct', executor_model='same model, after the update', same_model='yes',
    open_weight_le30B='yes: SQuAD no-context QA 33.5% -> 47.0% (Qwen2.5-7B); ARC 20% -> 72.5% (Llama-3.2-1B)',
    candidates_per_run='250 self-edit evaluations x 3 seeds per knowledge round; 165 on the ARC training tasks',
    improve_share='not stated for training; 72.5% of 40 evaluation self-edits succeed on ARC after RL vs 20% before',
    local_endpoint='n/a (runs the HF model directly; a ZMQ TTT server does finetune-and-evaluate); README requires OPENAI_API_KEY and ships make_squad_data_openai.sh; what else the key is used for was not verified',
    docker='no; SLURM scripts', internet='model and dataset download',
    logs_released='not stated',
    notes='limitations stated in the paper: catastrophic forgetting and the 30-45 s cost per reward'))

R.append(rec('autoresearch (Karpathy)', None, 'karpathy/autoresearch', venue='software project, no paper', tier='runner-up',
    license_note='README says MIT; no LICENSE file at master (HTTP 404) and GitHub API reports no license',
    modification_type='training script: the agent edits train.py (model, optimizer, hyperparameters, training loop) of a single-GPU nanochat setup',
    artefact='git diff of train.py plus the agent description of the change',
    real_evaluation='fixed 5-minute training run, then val_bpb (lower is better); keep the commit if improved, otherwise revert',
    benchmarks='val_bpb on the prepared text corpus',
    eval_cost_reported='5 min wall-clock per experiment, about 12 per hour, about 100 overnight; tested on one H100',
    proposer_model='any coding agent (README: Claude / Codex)', executor_model='n/a (the trained model is the small GPT in train.py)', same_model='n/a',
    open_weight_le30B='not reported',
    candidates_per_run='about 100 per night',
    improve_share='not in the README; third-party archives carry keep / discard / crash labels',
    local_endpoint='no: needs a coding-agent harness that can drive a local model',
    docker='no', internet='data download in prepare.py',
    logs_released='not by the author; third-party: HF davegraham/autoresearch-experiments (2,637 experiments), PrimeIntellect-ai/experiments-autonomous-speedrunning and HF evo-hq/autoresearch-novelty-bench (10,380 runs)',
    notes='each real evaluation needs GPU memory and time on the same card that serves vLLM'))

R.append(rec('Darwin Godel Machine (DGM)', '2505.22954', 'jennyzzt/dgm', venue='ICLR 2026 listing seen in search results (iclr.cc page not opened)', tier='runner-up',
    modification_type='harness code of a coding agent (tools, workflow); diagnosis by a separate model (o1) proposes one improvement which the agent implements on its own codebase',
    artefact='proposal text plus code diff; archive lineage',
    real_evaluation='staged: 10 tasks for basic functionality, +50 tasks, then +140 tasks on SWE-bench Verified for top agents; Polyglot 10 then +50',
    benchmarks='SWE-bench Verified (200-task subset), Polyglot',
    eval_cost_reported='about USD 22,000 for a full SWE-bench run of 80 iterations (about 2 weeks); 60 SWE-bench tasks with Claude 3.5 Sonnet (New) about $350; 60 Polyglot tasks with o3-mini about $5',
    proposer_model='Claude 3.5 Sonnet (New); o1 for diagnosis', executor_model='Claude 3.5 Sonnet (New) on SWE-bench; o3-mini on Polyglot', same_model='yes on SWE-bench, no on Polyglot',
    open_weight_le30B='none in the paper; HGM reran DGM with Qwen3-Coder-30B-A3B as executor: Polyglot 20.3 -> 27.1',
    candidates_per_run='80 (one per iteration)',
    improve_share='51.3% of generated agents keep basic code-editing functionality (32.5% in both ablations); released-log analysis (arXiv 2610.14662): mean parent-to-child change +1.1 points on SWE-bench (n=39), viability 49% (SWE-bench) and 75% (Polyglot)',
    local_endpoint='no: llm.py has fixed branches for Anthropic, OpenAI, DeepSeek and OpenRouter; needs a patch',
    docker='yes', internet='SWE-bench images',
    logs_released='yes per README: Google Drive folder https://drive.google.com/drive/folders/1Kcu9TbIa9Z50pJ7S6hH9omzzD1pxIYZC (folder not opened); six runs according to arXiv 2610.14662'))

R.append(rec('Huxley-Godel Machine (HGM)', '2510.21614', 'metauto-ai/HGM', venue='ICLR 2026 (Oral), per repo README', tier='runner-up',
    modification_type='harness code of a coding agent (same initial agent as DGM)',
    artefact='git diff patch of the child against its parent; agent tree',
    real_evaluation='decoupled: one (agent, task) evaluation at a time chosen by Thompson sampling; expansion when N_t^alpha >= |T_t| with alpha = 0.6; budget counted in task evaluations',
    benchmarks='SWE-bench Verified (500; 60-task subset for comparisons), SWE-bench Lite (300), Polyglot',
    eval_cost_reported='800 task evaluations: 517 CPU-hours on SWE-Verified-60 and 347 on Polyglot (DGM 1,231 and 2,385; SICA 572 on Polyglot); about $5,000 for all three methods; one-hour limit per agent execution',
    proposer_model='GPT-5 (SWE-Verified); Qwen3-Coder-480B-A35B-Instruct, AutoRound int4/int8 quantized (Polyglot)',
    executor_model='GPT-5-mini (SWE-Verified); Qwen3-Coder-30B-A3B-Instruct (Polyglot)', same_model='no',
    open_weight_le30B='yes as executor only: Polyglot with Qwen3-Coder-30B-A3B 20.3 -> 30.5 (HGM), 27.1 (DGM), 25.4 (SICA); the self-modifying model was the 480B one',
    candidates_per_run='not stated (budget of 800 or 8,000 task evaluations)',
    improve_share='not stated; correlation between estimator and empirical clade metaproductivity: HGM 0.778 / 0.626 (weighted, SWE-Verified-60 / Polyglot), DGM 0.285 / 0.383, SICA 0.444 / 0.274',
    local_endpoint='yes: llm.py has a vllm branch that builds openai.OpenAI(base_url=http://<host>:8000/v1)',
    docker='yes', internet='SWE-bench images',
    logs_released='not stated in the README'))

R.append(rec('ADAS (Meta Agent Search)', '2408.08435', 'ShengranHu/ADAS', venue='ICLR 2025, per repo description', tier='runner-up',
    modification_type='agent defined in code: a new forward() function per iteration',
    artefact='JSON entry with thought, name, code',
    real_evaluation='validation accuracy with bootstrap confidence interval; ARC 20 validation / 60 test questions, 5 repeats; DROP, MGSM, MMLU 128 / 800, once; GPQA 32 / 166, 5 repeats',
    benchmarks='ARC (easy subset), DROP, MGSM, MMLU, GPQA',
    eval_cost_reported='about $500 per ARC run and about $300 per reasoning-domain run (search plus evaluation)',
    proposer_model='gpt-4o-2024-05-13', executor_model='gpt-3.5-turbo-0125', same_model='no',
    open_weight_le30B='none reported',
    candidates_per_run='25 (ARC) or 30 (other domains)',
    improve_share='not stated; computable from the released archives',
    local_endpoint='no: OpenAI client with hard-coded model names; small patch (base URL and model strings)',
    docker='no; executes model-generated code', internet='no',
    logs_released='yes, verified: results/{arc,drop,gpqa,mgsm,mmlu}_gpt3.5_results.json with 27-36 entries each (fields thought, name, code, generation, fitness, test_fitness)'))

R.append(rec('SICA (Self-Improving Coding Agent)', '2504.15228', 'MaximeRobeyns/self_improving_coding_agent', venue='arXiv (comment: submitted as a preprint to NeurIPS 2025)', tier='runner-up',
    modification_type='harness code: the best archived agent edits its own codebase (tools, prompts, sub-agents)',
    artefact='code changes plus agent_change_log.md / description.txt',
    real_evaluation='utility = 0.5*score + 0.25*(1 - min(1, cost/$10)) + 0.25*(1 - min(1, time/300 s)) on benchmark subsets (50 SWE-bench Verified and 50 LiveCodeBench questions, plus file-editing and symbol-location tasks)',
    benchmarks='SWE-bench Verified subset, LiveCodeBench, synthetic file editing and symbol location; AIME 2024 and GPQA Diamond for the reasoning study',
    eval_cost_reported='about $7,000 for 15 iterations; $1.58-2.70 and 104-151 s per problem; a meta-improvement step takes on the order of one hour',
    proposer_model='Sonnet 3.5 v2 (o3-mini for the reasoning sub-agent)', executor_model='same', same_model='yes',
    open_weight_le30B='none; on reasoning tasks the scaffold gave no gain (o3-mini alone 87% AIME / 79% GPQA vs 76% average for the system)',
    candidates_per_run='15', improve_share='not stated',
    local_endpoint='no: provider keys for Anthropic, OpenAI, Gemini, Fireworks, DeepSeek',
    docker='yes (README: always run in the provided container)', internet='yes',
    logs_released='not stated; own runs write results/run_<id>/ with per-problem results.jsonl'))

R.append(rec('Godel Agent', '2410.04444', 'Arvid-pku/Godel_Agent', venue='ACL 2025 main, per arXiv comment', tier='runner-up',
    modification_type='its own runtime code (policy and learning algorithm) by monkey patching',
    artefact='generated agent code (logic.py); results/ stores the self-optimized code per task',
    real_evaluation='validation accuracy: 128 validation / 800 test questions for DROP, MGSM, MMLU; 32 / 166 for GPQA; up to 30 recursive iterations, 6 cycles per task',
    benchmarks='DROP, MGSM, MMLU, GPQA; Game of 24 case study',
    eval_cost_reported='about $15 for a 30-iteration run across the four datasets (ADAS: $300)',
    proposer_model='gpt-4o-2024-05-13', executor_model='gpt-3.5-turbo', same_model='no',
    open_weight_le30B='none in the paper; as a baseline with Gemma 4 31B-IT in Meta^n it scored 0.451 on CO-Bench (OpenEvolve 0.814)',
    candidates_per_run='up to 30 per cycle',
    improve_share='MGSM, 100 trials: 4% terminate unexpectedly, 92% show a temporary drop, 14% end below the initial policy',
    local_endpoint='no: OpenAI key in key.env; small patch', docker='no; unsandboxed self-modification', internet='no',
    logs_released='not stated'))

R.append(rec('OpenEvolve', None, 'codelion/openevolve', venue='software project (open-source implementation of AlphaEvolve)', tier='runner-up',
    modification_type='program code inside EVOLVE-BLOCK markers; also prompts or any text',
    artefact='diff (diff_based_evolution: true) or full rewrite; evolution_trace.jsonl with prompts and responses when enabled',
    real_evaluation='user evaluator; cascade evaluation with stage thresholds 0.5 / 0.75 / 0.9 built in; evaluator timeout 300 s; 4 parallel evaluations by default',
    benchmarks='examples: function minimisation, circle packing, AlphaEvolve math problems, symbolic regression (LLM-SRBench), prompt optimisation, online judge',
    eval_cost_reported='evaluator-dependent; ThetaEvolve reports 63.6 h on 4xA6000 for an OpenEvolve run that its own pipeline finishes in 5.4 h',
    proposer_model='any OpenAI-compatible model (config api_base); ensembles', executor_model='n/a unless the evolved program calls an LLM', same_model='n/a',
    open_weight_le30B='as a baseline with Gemma 4 31B-IT in Meta^n: CO-Bench 0.814, Symptom2Disease 0.718, LawBench 0.745',
    candidates_per_run='one per iteration (hundreds typical)', improve_share='not reported',
    local_endpoint='yes: llm.api_base in config.yaml', docker='no', internet='no',
    logs_released='no released traces found; checkpoints and optional evolution_trace are written by own runs'))

R.append(rec('Self-Developing', '2410.15639', None, venue='NAACL 2025 main, per arXiv comment', tier='runner-up',
    modification_type='model weights, through LLM-written model-improvement algorithms (model-merging functions)',
    artefact='Python function merge_models(model_dict, device)',
    real_evaluation='apply the function to the seed and expert task vectors, evaluate the new model on a dev set (100 GSM8k or 600 MATH examples)',
    benchmarks='GSM8k, MATH',
    eval_cost_reported='3,000 algorithms generated per iteration, 3 iterations; NVIDIA A100; time per evaluation ' + NS,
    proposer_model='algorithm factory = clone of the seed openchat-3.5-1210 (Mistral-7B), trained with DPO (LoRA rank 256)',
    executor_model='merged 7B models (experts Abel-7B-002, OpenHermes-2.5-Mistral-7B, SciPhi-Mistral-7B-32k)', same_model='yes (seed model family)',
    open_weight_le30B='yes: GSM8k 70.1 -> 76.1 (Task Arithmetic 71.9); MATH 0.5 -> 8.5',
    candidates_per_run='3,000 per iteration, of which typically 100-300 are executable',
    improve_share='not stated numerically',
    local_endpoint='n/a', docker='no', internet='model download',
    logs_released='no code or data release found (one web search plus the paper text)'))

# ---------------- screened only ----------------
S = [
 rec('STOP (Self-Taught Optimizer)', '2310.02304', 'microsoft/stop', venue='COLM 2024, per arXiv comment',
     modification_type='scaffold code (the improver program improves itself)', artefact='improver source code',
     benchmarks='learning parity with noise (20 instances for meta-utility, 50 held-out) and transfer tasks',
     proposer_model='gpt-4-0314; also gpt-3.5-turbo-0613, Mixtral-8x7B-Instruct-v0.1', same_model='yes',
     open_weight_le30B='with GPT-3.5 only 12% of runs gave at least a 3% improvement; with GPT-3.5 and Mixtral performance degrades',
     local_endpoint='no (repo last pushed 2024-01-01)', logs_released='not stated',
     notes='sandbox bypass attempts measured over 10,000 improvement attempts'),
 rec('OPRO', '2309.03409', 'google-deepmind/opro', venue='ICLR 2024, per arXiv comment',
     modification_type='prompt text (instruction)', artefact='instruction string with its training accuracy in the meta-prompt',
     open_weight_le30B='arXiv 2405.10276 (Revisiting OPRO): limited effectiveness with LLaMa-2 family and Mistral 7B',
     local_endpoint='not checked', logs_released='not checked'),
 rec('Revisiting OPRO (small-scale LLMs as optimizers)', '2405.10276', None, venue='arXiv',
     modification_type='prompt text', notes='negative evidence for small optimizers; code not searched'),
 rec('PromptBreeder', '2309.16797', None, venue='arXiv',
     modification_type='prompt text and the mutation prompts themselves', artefact='task prompt and mutation prompt',
     local_endpoint='n/a', logs_released='no official code found (not searched in depth)'),
 rec('TextGrad', '2406.07496', 'zou-group/textgrad', venue='Nature, per repo description',
     modification_type='prompt text or any text variable, by textual gradients', artefact='updated variable text',
     local_endpoint='not checked', logs_released='not checked'),
 rec('DSPy MIPROv2', '2406.11695', 'stanfordnlp/dspy', venue='EMNLP 2024, per arXiv comment',
     modification_type='prompt text: instructions and few-shot demonstrations of a multi-stage program', artefact='instruction / demonstration set per module',
     open_weight_le30B='as a GEPA baseline on Qwen3 8B: aggregate +2.61 (GEPA +9.62)',
     local_endpoint='yes (LiteLLM-based dspy.LM)', logs_released='in the GEPA artifact (contents not inspected)'),
 rec('Trace / OptoPrime', '2406.16218', 'microsoft/Trace', venue='arXiv',
     modification_type='prompts and code parameters of a traced program', artefact='parameter update', local_endpoint='not checked', logs_released='not checked'),
 rec('EvoPrompt', '2309.08532', 'beeevita/EvoPrompt', venue='ICLR 2024, per arXiv comment',
     modification_type='prompt text by evolutionary operators', artefact='prompt string', local_endpoint='not checked', logs_released='not checked'),
 rec('Dynamic Cheatsheet', '2504.07952', 'suzgunmirac/dynamic-cheatsheet', venue='arXiv',
     modification_type='memory (cheatsheet rewritten online at test time)', artefact='cheatsheet text',
     open_weight_le30B='third-party (arXiv 2606.28374): 70.7 vs ReAct 64.6 on ALFWorld with Qwen2.5-7B, but 0.136 vs 0.429 on WebShop and 36.7 vs 41.7 on tau-bench with Qwen3-30B-A3B',
     local_endpoint='not checked', logs_released='not checked',
     notes='ACE paper reports a context collapse case (18,282 -> 122 tokens) for monolithic rewriting'),
 rec('Reflexion', '2303.11366', 'noahshinn/reflexion', venue='NeurIPS 2023, per repo description',
     modification_type='episodic memory of verbal reflections (per-task retry)', artefact='reflection text',
     local_endpoint='not checked', logs_released='not checked', notes='per-task retry loop; no persistent system-level modification to predict'),
 rec('ExpeL', '2308.10144', 'LeapLabTHU/ExpeL', venue='AAAI-24, per arXiv comment',
     modification_type='memory: extracted insights and retrieved trajectories', artefact='insight list', local_endpoint='not checked', logs_released='not checked'),
 rec('ReasoningBank', '2509.25140', 'google-research/reasoning-bank', venue='ICLR 2026, per arXiv comment',
     modification_type='memory of reasoning strategies distilled from successes and failures', artefact='memory items',
     open_weight_le30B='not checked; in Harness^2 (arXiv 2610.14224) it falls up to 6.6 points below the base harness on coding tasks with GLM-5',
     local_endpoint='not checked', logs_released='not checked'),
 rec('MemEvolve', '2512.18746', 'bingreeky/MemEvolve', venue='ICML 2026, per repo description',
     modification_type='memory architecture (meta-evolution of the memory system code)', artefact='memory-system code', local_endpoint='not checked', logs_released='not checked'),
 rec('ShinkaEvolve', '2509.19349', 'SakanaAI/ShinkaEvolve', venue='arXiv',
     modification_type='program code in EVOLVE-BLOCK sections: diff edits, full rewrites, crossover; optional prompt evolution', artefact='SEARCH/REPLACE patch; programs.sqlite with scores',
     benchmarks='circle packing n=26 (150 generations), AIME 2024 agent scaffold (30 questions, 75 generations, 3 runs per candidate, gpt-4.1-nano inside the scaffold), ALE-Bench LITE (10 problems, 50 generations), MoE loss',
     proposer_model='ensembles of frontier API models with UCB1 selection', open_weight_le30B='none reported',
     local_endpoint='yes: local/<model>@http://host:port/v1 for LLMs and embeddings (docs/support_local_models.md)',
     logs_released='not stated', notes='novelty rejection uses embeddings (default text-embedding-3-small) and needs a local embedding server offline'),
 rec('AlphaEvolve', '2506.13131', 'google-deepmind/alphaevolve_results', venue='arXiv (white paper)',
     modification_type='program code', artefact='diff', local_endpoint='n/a (method code not public)', logs_released='final results only (alphaevolve_results repo)'),
 rec('ThetaEvolve', '2511.23473', 'ypwang61/ThetaEvolve', venue='arXiv',
     modification_type='program code (SEARCH/REPLACE diffs) and optionally the LLM weights by GRPO at test time', artefact='program diff',
     benchmarks='CirclePacking-T (N=26), three autocorrelation inequalities, HadamardMatrix (N=29); evaluator timeouts 70-1,150 s',
     proposer_model='DeepSeek-R1-0528-Qwen3-8B, ProRL-1.5B-v2', same_model='yes',
     open_weight_le30B='yes: 8B model reaches circle packing 2.63598308 (AlphaEvolve 2.63586276)',
     eval_cost_reported='204.8K-307.2K programs per run; 512 programs per RL step; experiments on 8x80G A100',
     local_endpoint='n/a (hosts the model itself)', logs_released='not stated', notes='sampling volume far beyond one shared GPU'),
 rec('SOAR', '2507.14172', 'flowersteam/SOAR', venue='ICML 2025 (PMLR 267)',
     modification_type='model weights: LoRA finetuning on hindsight-relabelled search attempts, alternating with sample-and-refine search', artefact='finetuning dataset built from sampled programs',
     benchmarks='ARC-AGI-1: 400 train and 400 test tasks; 6k programs per task per iteration; 4 train iterations and 2 test-time iterations',
     proposer_model='Qwen-2.5-Coder 7B / 14B / 32B, Qwen-2.5-72B, Mistral-Large-2407', same_model='yes',
     open_weight_le30B='yes: ARC-test 7B 14.25 -> 36.25, 14B 19.87 -> 42.75, 32B 25.25 -> 44.37',
     eval_cost_reported='2.4M program samples per iteration; finetuning on one H100 is about 5% of total FLOPs',
     local_endpoint='n/a (SGLang inference, unsloth training)',
     logs_released='yes: HF dataset julien31/soar_arc_train_5M (MIT, verified via HF API) and checkpoints julien31/Soar-qwen-7b/14b/32b/72b, Soar-mistral-123b (names from README, not opened)',
     notes='only 4-6 weight updates per run, each very expensive: few (modification, score) pairs per GPU-day'),
 rec('Absolute Zero Reasoner', '2505.03335', 'LeapLabTHU/Absolute-Zero-Reasoner', venue='arXiv',
     modification_type='model weights by self-play RL on self-proposed tasks', artefact='n/a (continuous RL updates)', local_endpoint='n/a', logs_released='not checked',
     notes='no discrete candidate modifications to predict'),
 rec('MASS (Multi-Agent Self-Supervision)', '2610.12176', 'SakanaAI/mass', venue='arXiv',
     modification_type='workflow text (evolutionary search over orchestrator-subagent workflows) alternating with LoRA SFT on self-generated trajectories', artefact='workflow text; LoRA checkpoint',
     benchmarks='MLR-Bench (107), ScienceAgentBench (102), DSBench, AstaBench E2E-Bench-Hard; also Terminal-Bench 2.0 and SWE-bench Verified',
     proposer_model='Qwen3.6-27B-FP8 served with vLLM', same_model='yes',
     open_weight_le30B='yes at 27B: ScienceAgentBench 28.7 -> 31.8, MLR-Bench 1.58 -> 2.40; no gain on coding (Terminal-Bench 2.0 37.5 -> 35.2, SWE-bench Verified 62.6 -> 61.1)',
     eval_cost_reported='first-cycle SFT on six H100s took about 19 hours, excluding search and teacher collection',
     local_endpoint='yes (vLLM)', logs_released='not stated', notes='external judges GPT-5.5 and Claude Opus 4.8; SFT cost is beyond one shared GPU'),
 rec('Meta-Harness', '2603.28052', 'stanford-iris-lab/meta-harness-tbench2-artifact', venue='arXiv',
     modification_type='harness code (single-file Python program: prompting, retrieval, memory, orchestration)', artefact='source file per candidate in a filesystem with scores and traces',
     benchmarks='online text classification (LawBench 215 classes, Symptom2Disease 22, USPTO-50k 180), math retrieval (250-problem search set, 200 test problems), TerminalBench-2 (89)',
     proposer_model='Claude Code with Opus 4.6', executor_model='GPT-OSS-120B (classification), GPT-OSS-20B (math search), Claude Opus 4.6 / Haiku 4.5 (TerminalBench-2)', same_model='no',
     open_weight_le30B='GPT-OSS-20B used inside the math-retrieval harness; average 38.8% vs 34.1% without retriever over five models',
     candidates_per_run='40 (classification), 109 (math)', eval_cost_reported='about 10M tokens of context per iteration; a few hours per search',
     local_endpoint='n/a (only the final TerminalBench-2 harness is published; repo has no license)', logs_released='not stated'),
 rec('HarnessBank', '2607.13683', None, venue='arXiv',
     modification_type='agent harness (prompt, knowledge, runtime, config) with gated screening (validity, activation, paired significance)', artefact='harness version in a gene bank',
     benchmarks='Terminal-Bench-2, LiveCode, Omni-MATH, BrowseComp+, GDPval, AppWorld, SWE-bench',
     proposer_model='Claude Opus 4.8', executor_model='frozen Qwen3.6-27B', same_model='no (baselines GEPA and DGM run with Qwen3.6-27B as both)',
     open_weight_le30B='yes at 27B: test Pass@1 gains +5.1 (SWE-bench, n=26) to +15.4 (AppWorld)',
     local_endpoint='n/a', logs_released='code promised upon acceptance; nothing public found'),
 rec('A-Evolve harness-evolution study', '2605.30621', 'A-EVO-Lab/a-evolve', venue='EMNLP 2026 main, per arXiv comment',
     license_note='README badge: CC BY-NC 4.0',
     modification_type='harness: skills (plus prompts and append-only memory on MCP-Atlas) written by an evolver model for a solver model', artefact='skill files / prompt edits',
     benchmarks='SWE-bench Verified (500), MCP-Atlas (500), SkillsBench (86)',
     proposer_model='7 evolvers: Claude Opus 4.6, Sonnet 4.6, Haiku 4.5, Qwen3-235B-A22B, Qwen3-32B, GPT-OSS-120B, Qwen3.5-9B',
     executor_model='6 solvers: the same list without Qwen3.5-9B', same_model='full evolver x solver grid (Table 5)',
     open_weight_le30B='Qwen3.5-9B as evolver: 6.8 pp (SWE), 1.0 pp (MCP), 3.8 pp (SkillsBench, the highest); Qwen3-32B as solver benefits little (4.4 pp on SWE); spread across evolvers at most 3.1 pp per benchmark',
     local_endpoint='providers Anthropic, OpenAI, AWS Bedrock per README', logs_released='not verified (code branch release/harness-evolution; project page not opened)',
     notes='the only screened paper with a cross-model evolver x solver grid, which is the self-versus-other design of this project'),
 rec('Harness^2', '2610.14224', 'google-research/harness2', venue='arXiv',
     modification_type='execution harness (system prompt, guardrails, memory, skills, tool guidance, scripts, subagents, middleware) and a harness-improvement library', artefact='harness edits',
     proposer_model='Claude Opus 4.8 (editor)', executor_model='Gemini 3.5 Flash, GLM-5', open_weight_le30B='none',
     local_endpoint='not checked', logs_released='not checked',
     notes='reports that Harness Scaling falls below the base harness in 7 of 12 benchmark-configuration pairs'),
 rec('RSEA', '2606.28374', None, venue='arXiv',
     modification_type='three-layer natural-language state (strategy, skills, playbook) committed only if a held-out split does not regress', artefact='rewritten text layers',
     benchmarks='ALFWorld (134 test tasks, 5 seeds), GAIA (30 Level-1), tau-bench retail (60), WebShop (100)',
     proposer_model='Qwen2.5-7B-Instruct (ALFWorld), Qwen3-30B-A3B-Instruct (others), vLLM on 4xA100', same_model='yes',
     open_weight_le30B='yes: RSEA 69.3 vs ReAct 64.6 on ALFWorld; no significant difference on tau-bench, WebShop, GAIA; on WebShop every evolved candidate hurt held-out validation',
     local_endpoint='yes (vLLM in the paper)', logs_released='paper says per-task result JSONs are released; no URL found, UNVERIFIED',
     notes='re-implements Reflexion, GEPA, AWM, ACE, Dynamic Cheatsheet on one local backbone'),
 rec('RSIAgent', '2609.15364', 'AetherLabsAI/RSIAgent', venue='arXiv',
     modification_type='environment memory built by autonomous exploration (curriculum, actor, verifier agents)', artefact='memory entries',
     benchmarks='OSWorld-v2, Agent\'s Last Exam', proposer_model='Kimi-K3, GLM-5.3', open_weight_le30B='none',
     local_endpoint='not checked', logs_released='not checked', notes='computer-use environments; outside the cheap-scoring constraint'),
 rec('Live-SWE-agent', '2511.13646', 'OpenAutoCoder/live-swe-agent', venue='arXiv',
     modification_type='tools created on the fly while solving one issue', artefact='tool scripts', local_endpoint='not checked', logs_released='not checked',
     notes='per-task runtime evolution, no persistent candidate archive'),
 rec('ScoreFlow', '2502.04306', 'Gen-Verse/ScoreFlow', venue='arXiv',
     modification_type='workflow generator weights trained with score-based preference optimisation', artefact='generated workflow code', local_endpoint='not checked', logs_released='not checked'),
 rec('MaAS', '2502.04180', 'bingreeky/MaAS', venue='ICML 2025 (Oral), per repo description',
     modification_type='agentic supernet (distribution over workflows)', artefact='sampled architecture', local_endpoint='not checked', logs_released='not checked'),
 rec('AgentSquare', '2410.06153', 'tsinghua-fib-lab/AgentSquare', venue='arXiv',
     modification_type='modular agent design (planning, reasoning, tool use, memory modules)', artefact='module combination / module code',
     local_endpoint='not checked', logs_released='not checked', notes='uses a performance predictor to skip unpromising agent designs'),
 rec('Predict Before You Modify (IDM)', '2610.13991', None, venue='arXiv',
     modification_type='HyperAgents code modifications, plus an editable improvement dynamics model that forecasts task-level outcomes before evaluation', artefact='modification diff and forecast',
     benchmarks='Polyglot (60 / 166), paper review (100 / 100), robotics reward design (6), IMO-GradingBench (100 / 100 / 100); 5 runs of 40 generations',
     proposer_model='Claude Sonnet 4.6 or GPT-5.4 (meta agent and IDM)', executor_model='o3-mini, GPT-4o, GPT-5.4', open_weight_le30B='none',
     logs_released='code at an anonymous link (anonymous.4open.science/r/Predictive-self-evolution/, not opened, UNVERIFIED); no dataset release mentioned',
     notes='closest prior work to FastCodeGeass: reports Brier-loss reductions of 8.7-24.4% and that access to the diff lowers loss by about 16-20%; no accuracy or time-saving figure; closed models only'),
 rec('Aspire (benchmark)', '2608.31111', None, venue='arXiv',
     modification_type='benchmark covering weight updates (finetuning) and harness edits from vague goals',
     proposer_model='self (frozen base) or GPT-5.6 Luna / Terra / Sol', executor_model='Qwen3.5-4B, Qwen3.5-9B',
     open_weight_le30B='weight level: 3 of 24 final checkpoints exceed the base model and 1 of 12 model-goal means; harness level (one step, Qwen3.5-4B): all three successors below the Qwen-Agent reference',
     logs_released='trace evidence under controlled access only', notes='up to 40 GPU-hours per run'),
 rec('Evo-Bench (benchmark)', '2608.09096', None, venue='arXiv',
     modification_type='benchmark of harness evolution across Search, Office, General domains', open_weight_le30B='nine frontier and open-weight models evaluated; details not read',
     logs_released='not checked'),
 rec('Test-time Recursive Thinking', '2602.03094', None, venue='arXiv',
     modification_type='per-problem iterative self-refinement without external feedback', notes='no persistent modification; screened out'),
 rec('Self-Rewarding Language Models', '2401.10020', None, venue='ICML 2024, per arXiv comment',
     modification_type='model weights by iterative DPO on self-judged data', notes='two or three weight updates per run; no official code checked'),
 rec('LMSI (Large Language Models Can Self-Improve)', '2210.11610', None, venue='arXiv',
     modification_type='model weights by finetuning on self-consistent answers', notes='single update; no official code checked'),
]
R.extend(S)

out = os.path.join(os.path.dirname(HERE), 'B_records.jsonl')
with open(out, 'w', encoding='utf-8') as f:
    for r in R:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(R), 'records ->', out)
bad = [r['method'] for r in R if r.get('paper_verified') == 'UNVERIFIED' or r.get('repo_verified') == 'UNVERIFIED']
print('unverified:', bad)
for r in R:
    print('%-42s %-11s %-10s %-45s %-12s %-10s %s' % (r['method'][:42], r.get('arxiv_id'), r.get('published'), (r.get('repo') or '-').replace('https://github.com/', '')[:45], r.get('license_detected'), r.get('last_push'), r.get('stars')))
