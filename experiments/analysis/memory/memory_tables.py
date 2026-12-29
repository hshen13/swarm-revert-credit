"""Generate the three booktabs tables for the QA memory comparison. Standard library only."""
import csv,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
if root.name=='build' and not (root/'results').exists():root=root.parent
res=root/'results'
out=root/'tables'
out.mkdir(exist_ok=True)
raw=(res/'metrics.json').read_bytes()
assert len(json.loads(raw))==10500
rows=json.loads(raw)
idx={(r['policy'],r['item'],r['memory']):r for r in rows}
assert len(idx)==10500
with (res/'meter.json').open() as f:prices=json.load(f)
assert sum(x['calls'] for x in rows)==prices['logical']['n']
names={'base':'Untrained','S':'Revert Credit','F-CS':'Card only','S - F-CS':'Interaction'}
modes={'full':'Full','recent':'Last eight','bm25':'BM25','scale':'Weighted','clean':'Cleaner'}
def data(name):
    with (res/'analysis'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(name,fmt,head,lines,caption,wide=True):
    env='table*' if wide else 'table'
    start=[r'\begin{'+env+'}[t]',r'\centering\small',r'\setlength{\tabcolsep}{1.8pt}',
           r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+fmt+'@{}}',r'\toprule',head+r'\\',r'\midrule']
    end=[r'\bottomrule',r'\end{tabular*}',r'\caption{'+caption+'}',r'\label{tab:'+name+'}',r'\end{'+env+'}']
    (out/(name+'.tex')).write_bytes(('\n'.join(start+lines+end)+'\n').encode())
def row(*cells):return ' & '.join(map(str,cells))+r'\\'
def pval(x):
    x=float(x)
    return '$'+('<.0001' if x<1.e-4 else '1' if x==1 else f'{x:.4f}'.lstrip('0'))+'$'
def items(fam,arm):
    return [m for m in rows if m['policy'].startswith(fam) and m['memory']==arm]
a=[]
for r in data('means'):
    fam,mem=r['family'],r['memory']
    g=items(fam,mem)
    assert len(g)==int(r['episodes']) and sum(x['em'] for x in g)==int(r['correct'])
    if mem=='full' and a:a.append(r'\midrule')
    per=' / '.join(r['successes_per_seed_'+str(i)] for i in [1,2,3] if r['successes_per_seed_'+str(i)])
    a.append(row(names[fam] if mem=='full' else '',modes[mem],per,
        *(f"{float(r[k]):.2f}" for k in ['em_pct','f1_pct','calls']),
        *(f"{float(r[k]):.1f}" for k in ['prompt_tokens','completion_tokens']),
        int(float(r['cut_total'])),sum(x['invalid_answer'] for x in g)))
table('memory','llrrrrrrrr','Team & Board & Correct by seed & EM & F1 & Calls & Input & Output & Cut & Fail',a,
r"""Five views of the same first wave on MuSiQue. Each seed covers 300 questions. EM and F1 are percentages.
Calls and token counts are means per episode, including the first wave and any cleaner calls.
Cut counts episodes in which at least one call reached its limit. Fail counts unparseable final answers.
Weighted adapts ScaleMAS and Cleaner adapts LbMAS.""")
b=[]
prev=''
for r in data('contrasts')+data('interactions'):
    fam,mem=r['family'],r['memory']
    if prev!=fam and b:b.append(r'\midrule')
    b.append(row(names[fam] if fam!=prev else '',modes[mem]+' $-$ '+modes[r['reference']],
        '$'+f"{float(r['em_delta_pp']):+.2f}"+'$',
        '$['+f"{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}"+']$',
        '$'+f"{float(r['f1_delta_pp']):+.2f}"+'$',
        ' / '.join(r[k] for k in ['wins','ties','losses']),
        pval(r['p_two_sided']),pval(r['p_holm'])))
    prev=fam
table('memorytests','llrrrrrr',r'Team & Contrast & $\Delta$EM & 95\% interval & $\Delta$F1 & W / T / L & $p$ & Holm $p$',b,
r"""Paired differences in percentage points. Interactions subtract the change for Card only from the change
for Revert Credit. Wins, ties and losses count the 300 questions after averaging over seeds within each question.
Intervals and tests concern EM. The two Holm families cover the first fifteen and the last four rows, respectively.""")
c=[]
for fam,abbr in [('base','Base'),('S','Revert'),('F-CS','Card')]:
    if c:c.append(r'\midrule')
    for mem,key in [('recent','read_changes'),('bm25','read_changes'),('scale','reranked'),('clean','board_drop')]:
        g=items(fam,mem)
        ref='bm25' if mem=='scale' else 'full'
        diff=lambda x:x['em']-idx[x['policy'],x['item'],ref]['em']
        assert all(diff(x)==0 for x in g if x[key]==0)
        c.append(row(abbr if mem=='recent' else '',modes[mem],sum(x[key]>0 for x in g),sum(diff(x)>0 for x in g),sum(diff(x)<0 for x in g)))
table('memoryedits','llrrr',r'Team & Board & Acted & Won & Lost',c,
r"""Episode counts for a post hoc check. Last eight and BM25 act when they change a read relative to the full log.
Weighted acts when the weights change a BM25 list on the same board. Cleaner acts when it deletes a card.
Wins and losses compare final EM with BM25 for Weighted and with Full for the other rows.
Base has 300 episodes. Revert Credit and Card only each have 900.""",False)
print('Wrote three tables to',out)
