"""Build all numerical LaTeX rows from the sealed aggregate files. No private QA fields."""
from pathlib import Path
from csv import DictWriter
import json
D=Path(__file__).resolve().parent
qa=json.loads((D/'out/summary.json').read_bytes())['datasets']
robust=json.loads((D/'out/robust.json').read_bytes())
team=json.loads((D.parent/'team/summary.json').read_bytes())
A=['F-GS','F-CS','S']
names={'base':'Base','F-GS':'Group','F-CS':'Card only','S':r'\textbf{EWR (Ours)}','Solo':'Long single'}
datasets={'hotpot':'HotpotQA','wiki':'2WikiMultiHopQA'}
base=r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"""
def row(*parts):return ' & '.join(str(k) for k in parts)+r'\\'+'\n'
def band(n,s):return r'\midrule'+'\n'+r'\multicolumn{'+str(n)+r'}{@{}l}{\textit{'+s+r'}}\\'+'\n'
def p(h):return '$<.001$' if h<.001 else '$'+f'{h:.3f}'.lstrip('0')+'$'
def gap(v):return '$'+f'{v:+.2f}'+'$'
def ci(v):return f'$[{v[0]:.2f},{v[1]:.2f}]$'
def end(caption,key):
    return '\\bottomrule\n\\end{tabular*}\n\\caption{'+caption+'}\n\\label{tab:'+key+'}\n\\end{table*}\n'
def fmt(x):return f'{x:.2f}'
def val(d,arm,rule,k=0):
    x,=[v for v in d['means']+d['baselines']+d['pooled_means'] if v['arm']==arm and v['rule']==rule and v['k']==k]
    return x
def qa_main():
    s=base+'lrrrrrrrrrr@{}}\n\\toprule\n'
    s+=row('Method','S1','S2','S3','EM','F1','Cards','Input','Output','Cuts','Parsed')
    for ds,key in datasets.items():
        d=qa[ds]
        s+=band(11,key)
        for a in ['base',*A,'Solo']:
            x=val(d,a,'long' if a=='Solo' else 'live')
            seeds=[str(v['correct']) for v in x['per_seed']]
            if a=='base':seeds+=['---','---']
            s+=row(names[a],*seeds,fmt(x['em_pct']),fmt(x['f1_pct']),fmt(x['cards_mean']) if a!='Solo' else '---',
                    round(x['prompt_tokens_mean']),f"{x['completion_tokens_mean']:.1f}",x['cut'],x['parsable'])
    s+=end(r"""Frozen policies on two external samples. S1--S3 count correct answers out of 300.
Base has a single run. We report EM and F1 in percent, and mean cards and tokens per question across all calls.
Cuts count trials with any output at the limit. Parsed counts usable final answers. Both counts are out of 900 for trained
models and 300 for Base. Long single sees every passage and can generate up to 8,192 tokens.""",'crosslive')
    return s
def qa_gap():
    s=base+'lrrrrrrrr@{}}\n\\toprule\n'
    s+=r"& \multicolumn{4}{c}{\textbf{HotpotQA}} & \multicolumn{4}{c}{\textbf{2WikiMultiHopQA}}\\"+'\n'
    s+=r"\cmidrule(lr){2-5}\cmidrule(l){6-9}"+'\n'
    s+=row('Condition',*(['Gap','95\\% CI','Holm $p$','Filtered']*2))
    for a,b in [('S','F-GS'),('F-CS','F-GS'),('S','F-CS')]:
        s+=band(9,names[a]+' minus '+names[b])
        for k,title in [('live','Live'),('full','Full board'),('transfer','Exchange gap'),('average','Matched mean'),('attenuation','Full minus matched')]:
            parts=[title]
            for ds in datasets:
                d=qa[ds]
                v,=[x for x in d['live']+d['primary'] if x['left']==a and x['right']==b and x['rule']==k]
                sk='matched' if k=='average' else k
                h,=[x for x in robust[ds]['strict_support']['gaps'] if x['left']==a and x['right']==b and x['condition']==sk]
                parts+=[gap(v['em_pp']['delta']),ci(v['em_pp']['ci95']),p(v['p_holm']),gap(h['delta'])]
            s+=row(*parts)
    s+=end(r"""Paired exact-match gaps in percentage points. Exchange gap subtracts the gap on a common base
board from the gap with a common base answerer. Matched mean averages the 16 equal-count readouts.
Intervals are pointwise. Filtered repeats each estimate after dropping questions with a title or an eight-word
passage sequence shared with training. Intervals and adjusted tests use the full samples.""",'crossgap')
    return s
def qa_grid():
    s=base+'lrrrrrrrr@{}}\n\\toprule\n'
    s+=r"& \multicolumn{4}{c}{\textbf{HotpotQA}} & \multicolumn{4}{c}{\textbf{2WikiMultiHopQA}}\\"+'\n'
    s+=r"\cmidrule(lr){2-5}\cmidrule(l){6-9}"+'\n'
    s+=row('View',*(['Cards','Group','Card only','EWR']*2))
    def one(k,title,n=0):
        r=[title]
        for ds in datasets:
            d=qa[ds]
            data=[val(d,a,k,n) for a in A]
            cards=[v['cards_total'] for v in data]
            r+=[fmt(data[0]['cards_mean']) if len(set(cards))==1 else '---']+[fmt(v['em_pct']) for v in data]
        return row(*r)
    s+=band(9,'Unrestricted controls')
    for k,title in [('firstwave','Own first'),('own','Own last'),('head','Base board'),('empty','Empty board'),('full','Base answerer')]:s+=one(k,title)
    for k,title in [('first','First'),('recent','Recent'),('random','Random'),('bm25','BM25')]:
        if k=='first':s+=band(9,'Equal counts with the base answerer')
        for n in (1,2,4,8):s+=one(k,title+' $k='+str(n)+'$',n)
    s+='\\midrule\n'+one('average','Mean over limits and rules',None)
    s+=end(r"""Readout EM (\%). Own first and Own last pair each team with its trained answerer.
Base board gives all trained answerers the untrained team's cards. The remaining rows use the untrained
answerer. Cards reports the common mean number of visible cards where it exists. A count below the limit
reflects a shortage on at least one board.""",'crossgrid')
    return s
def allocation():
    def get(a,r):
        hit,=[s for s in team['scores'] if s['arm']==a and s['rule']==r]
        return hit
    s=base+'lrrrrrrr@{}}\n\\toprule\n'
    s+=row('Sender policy','Correct','Exact','Product','Valid','Cut','Two entries','Output')
    for title,arms in [('Base allocator with restricted or complete information',[(n,'base',k) for n,k in [
          ('Stock only','empty'),('All of A','left'),('All of B','right'),('All of A and B','full'),
          ('First field','first'),('Largest unit value','highest')]]),
        ('One field from each sender, base allocator',[(names[a],a,'fixed') for a in ['base',*A]]),
        ('One field from each sender, own allocator',[(names[a],a,'own') for a in A])]:
        s+=band(8,title)
        for name,a,k in arms:
            v=get(a,k)
            s+=row(name,f"{v['correct']}/{v['total']}",*[fmt(v[j]) for j in ['em','relative_product','valid','trunc']],
                fmt(v['both_valid_senders']) if k in ('fixed','own') else '---',f"{v['completion']:.1f}")
    s+=end(r"""Cooperative allocation on 256 selected contexts. Trained rows pool three seeds.
Exact gives optimal allocations and Product gives the mean fraction of the optimum. Valid counts feasible
decisions, Cut counts outputs reaching the limit and Two entries counts cases with both reports valid.
These five columns show percentages. Output is the mean number of allocator tokens.""",'allocexact')
    s+=base+'llrrrrrr@{}}\n\\toprule\n'
    s+=row('Allocator','Contrast','Left','Right','Gap','95\\% CI','Holm $p$','Stock $p$')
    assert len(team['block'])==14
    for t,u in zip(team['block'],team['counts'],strict=True):
        assert t['left']==u['left'] and t['right']==u['right']
        k,a=t['left'];j,b=t['right']
        label=names[a]+' vs. '+(names[b] if k==j else 'erase '+j[-1])
        s+=row('Own' if k=='own' else 'Base',label,fmt(get(a,k)['em']),fmt(get(b,j)['em']),gap(t['delta']),ci(t['ci']),p(t['holm']),p(u['holm']))
    s+=end(r"""Optimal allocation rates (\%) and paired differences (pp). Erasure hides one sender's entry from
the base allocator. Intervals use 64 complete blocks. We correct all 14 tests together.
Stock $p$ repeats the correction with the 20 stock vectors as clusters.""",'allocgaps')
    return s
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    dest=parser.parse_args().output
    dest.mkdir(exist_ok=True,parents=True)
    for name,fn in [('qa_main',qa_main),('qa_gap',qa_gap),('qa_grid',qa_grid),('team_tables',allocation)]:
        (dest/(name+'.tex')).write_text(fn(),'utf8',newline='\n')
    print('Rebuilt five tables.')
