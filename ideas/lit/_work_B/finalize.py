# Adds verdict / short modification labels to B_records.jsonl and fills the screened table in B_rsi_methods.md.
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.dirname(HERE)
recs = [json.loads(l) for l in open(os.path.join(LIT, 'B_records.jsonl'), encoding='utf-8')]

V = {
 'GEPA': ('prompt', 'Recommended (prompt level)'),
 'ACE (Agentic Context Engineering)': ('memory / playbook', 'Recommended (memory level)'),
 'AFlow': ('workflow graph (code)', 'Recommended (workflow level)'),
 'Meta^n': ('harness code (wrapper layers)', 'Recommended (harness code; same model proposes and solves; 31B open-weight results)'),
 'HyperAgents (DGM-H)': ('harness code incl. meta agent', 'Recommended (harness code; released logs; largest local models only)'),
 'SEAL (Self-Adapting LLMs)': ('weights (LoRA) via self-edit', 'Recommended (weight level)'),
 'autoresearch (Karpathy)': ('training script', 'Reserve; use third-party archives as data first'),
 'Darwin Godel Machine (DGM)': ('harness code (coding agent)', 'Data only: released logs; USD 22,000 per run'),
 'Huxley-Godel Machine (HGM)': ('harness code (coding agent)', 'Reserve: vLLM branch exists; 347-517 CPU-hours per 800 evaluations, Docker'),
 'ADAS (Meta Agent Search)': ('agent code (forward function)', 'Reserve for workflow level; released archives usable as data'),
 'SICA (Self-Improving Coding Agent)': ('harness code (coding agent)', 'Screened out: about USD 7,000 per 15 iterations, Docker, 15 candidates per run'),
 'Godel Agent': ('runtime code (monkey patching)', 'Screened out: unsandboxed and unstable (14% of runs end below the start)'),
 'OpenEvolve': ('program code / prompts', 'Reserve: best logging (evolution_trace), api_base config'),
 'Self-Developing': ('weights via LLM-written merge functions', 'No public code; design reusable as a training-free weight-level loop'),
 'STOP (Self-Taught Optimizer)': ('scaffold code', 'Screened out: degrades with GPT-3.5 and Mixtral; repo inactive since 2024-01'),
 'OPRO': ('prompt', 'Screened out: superseded by GEPA; weak with small optimizers'),
 'Revisiting OPRO (small-scale LLMs as optimizers)': ('prompt', 'Evidence only (small optimizers)'),
 'PromptBreeder': ('prompt and mutation prompt', 'Screened out: no official code found'),
 'TextGrad': ('prompt / text variables', 'Prompt-level alternative; not read in detail'),
 'DSPy MIPROv2': ('prompt: instructions and demonstrations', 'Prompt-level baseline (runs inside DSPy next to GEPA)'),
 'Trace / OptoPrime': ('prompts and code parameters', 'Not read in detail'),
 'EvoPrompt': ('prompt', 'Screened out: superseded'),
 'Dynamic Cheatsheet': ('memory (cheatsheet)', 'Memory-level alternative; collapses on some local-backbone tasks'),
 'Reflexion': ('per-task reflection memory', 'Screened out: no persistent modification'),
 'ExpeL': ('memory (insights)', 'Screened out: older memory method'),
 'ReasoningBank': ('memory (strategies)', 'Memory-level alternative; not read in detail'),
 'MemEvolve': ('memory architecture code', 'Not read in detail'),
 'ShinkaEvolve': ('program code', 'Reserve: local models supported; needs an embedding server'),
 'AlphaEvolve': ('program code', 'No method code (results repo only)'),
 'ThetaEvolve': ('program code and weights (RL)', 'Screened out: 8xA100 and 200K+ programs per run'),
 'SOAR': ('weights (finetune on own search)', 'Data only: 5M programs and checkpoints released; too costly to run'),
 'Absolute Zero Reasoner': ('weights (self-play RL)', 'Screened out: no discrete candidates'),
 'MASS (Multi-Agent Self-Supervision)': ('workflow text and weights (SFT)', 'Screened out: SFT on six H100s; evidence at 27B'),
 'Meta-Harness': ('harness code', 'Screened out: search code not public; proposer is Claude Code'),
 'HarnessBank': ('harness (prompt, knowledge, runtime, config)', 'Screened out: no code; evidence at 27B'),
 'A-Evolve harness-evolution study': ('harness skills / prompts / memory', 'Evidence for the self-versus-other design; heavy benchmarks'),
 'Harness^2': ('harness components', 'Not read in detail; large API models'),
 'RSEA': ('strategy / skills / playbook text', 'Evidence on local backbones; no code URL'),
 'RSIAgent': ('environment memory', 'Screened out: computer-use environments'),
 'Live-SWE-agent': ('tools created per task', 'Screened out: per-task evolution'),
 'ScoreFlow': ('workflow generator weights', 'Not read in detail'),
 'MaAS': ('agentic supernet', 'Not read in detail'),
 'AgentSquare': ('modular agent design', 'Not read in detail; has its own performance predictor'),
 'Predict Before You Modify (IDM)': ('HyperAgents code + outcome forecaster', 'Closest prior work to the project; not a method to run'),
 'Aspire (benchmark)': ('weights and harness (benchmark)', 'Evidence on base rates with Qwen3.5-4B/9B'),
 'Evo-Bench (benchmark)': ('harness (benchmark)', 'Not read in detail'),
 'Test-time Recursive Thinking': ('per-problem refinement', 'Screened out: no persistent modification'),
 'Self-Rewarding Language Models': ('weights (iterative DPO)', 'Screened out: two or three updates per run'),
 'LMSI (Large Language Models Can Self-Improve)': ('weights (self-training)', 'Screened out: single update'),
}
missing = [r['method'] for r in recs if r['method'] not in V]
assert not missing, missing

rows = ['| # | Method | Paper (arXiv id; first author; first version) | Venue as found | Repository (license; last push; stars) | Modifies | Verdict |',
        '|---|---|---|---|---|---|---|']
for i, r in enumerate(recs, 1):
    short, verdict = V[r['method']]
    r['modification_short'] = short
    r['verdict'] = verdict
    if r.get('arxiv_id'):
        paper = '%s; %s; %s' % (r['arxiv_id'], r.get('first_author', '?'), r.get('published', '?'))
        if r.get('paper_verified') == 'UNVERIFIED':
            paper += ' (UNVERIFIED)'
    else:
        paper = 'no paper'
    if r.get('repo'):
        lic = r.get('license_detected') or 'none detected'
        if r.get('license_note'):
            lic += ' [' + r['license_note'] + ']'
        repo = '%s (%s; %s; %s)' % (r['repo'].replace('https://', ''), lic, r.get('last_push', '?'), r.get('stars', '?'))
        if r.get('repo_verified') == 'UNVERIFIED':
            repo += ' (UNVERIFIED)'
    else:
        repo = 'none found'
    name = r['method'].replace('^', '^')
    rows.append('| %d | %s | %s | %s | %s | %s | %s |' % (i, name, paper, r.get('venue') or '', repo, short, verdict))
table = '\n'.join(rows)

with open(os.path.join(LIT, 'B_records.jsonl'), 'w', encoding='utf-8') as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

md_path = os.path.join(LIT, 'B_rsi_methods.md')
md = open(md_path, encoding='utf-8').read()
assert '<!--SCREENED_TABLE-->' in md
md = md.replace('<!--SCREENED_TABLE-->', table)
open(md_path, 'w', encoding='utf-8').write(md)
print('rows', len(rows) - 2, 'md chars', len(md))
