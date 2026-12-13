# Replaces the generic "none found" repository label with what was actually checked.
import json, os
LIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = {
 'Self-Developing': 'none found (paper text and one web search)',
 'Revisiting OPRO (small-scale LLMs as optimizers)': 'not searched',
 'PromptBreeder': 'no official code known; not searched in depth',
 'HarnessBank': 'none (paper: code available upon acceptance)',
 'RSEA': 'no URL in the paper text read',
 'Predict Before You Modify (IDM)': 'anonymous.4open.science/r/Predictive-self-evolution/ (link from the paper; not opened, UNVERIFIED)',
 'Aspire (benchmark)': 'project page self-developing-agents.github.io (from arXiv comment; not opened)',
 'Evo-Bench (benchmark)': 'not searched',
 'Test-time Recursive Thinking': 'not searched',
 'Self-Rewarding Language Models': 'not searched',
 'LMSI (Large Language Models Can Self-Improve)': 'not searched',
}
p = os.path.join(LIT, 'B_records.jsonl')
recs = [json.loads(l) for l in open(p, encoding='utf-8')]
for r in recs:
    if r['method'] in L:
        r['repo_verified'] = L[r['method']]
with open(p, 'w', encoding='utf-8') as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
m = os.path.join(LIT, 'B_rsi_methods.md')
lines = open(m, encoding='utf-8').read().split('\n')
n = 0
for i, ln in enumerate(lines):
    if ln.startswith('| ') and ' | none found | ' in ln:
        cells = ln.split(' | ')
        name = cells[1]
        if name in L:
            lines[i] = ln.replace(' | none found | ', ' | ' + L[name] + ' | ')
            n += 1
open(m, 'w', encoding='utf-8').write('\n'.join(lines))
print('patched rows', n, 'of', len(L))
