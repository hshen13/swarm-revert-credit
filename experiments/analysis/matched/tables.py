"""Build the equal-card block in Table 3 and both appendix tables, without a model."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parent
a=json.loads((ROOT/'out/summary.json').read_bytes())
ARMS=['F-GS','F-CS','S']
PAIRS=[('S','F-GS'),('F-CS','F-GS'),('S','F-CS')]
GROUPS=[('first','First'),('recent','Last'),('random','Random'),('bm25','BM25')]
means={(r['rule'],r['k'],r['arm']):r for r in a['means']+a['pooled_means']}
gap={(r['rule'],r['k'],r['left'],r['right']):r for r in a['primary']+a['grid']+a['controls']}
def pval(d):
    if 'p_holm' not in d:return '--'
    p=d['p_holm']
    return '$'+(r'<.001' if p<.001 else ('1.000' if p>=.9995 else f'{p:.3f}'.lstrip('0')))+'$'
def interval(d):
    lo,hi=d['em_pp']['ci95']
    return f'$[{lo:.2f},{hi:.2f}]$'
def effect(d):
    return f"${d['em_pp']['delta']:+.2f}$"
def line(items):return ' & '.join(items)+r'\\'
def mainblock():
    lines=[r'\wbstrip{wbBand}\hspace{.28em}\textit{Equal visible cards} & Pairs & Holm $p$ & Gap & 95\% CI & Pairs & Holm $p$ & Gap & 95\% CI\\']
    for rule,k,name in [('full',0,'Full boards, rerun'),('average',None,r'\textbf{Matched mean}'),('attenuation',None,'Full minus matched')]:
        row=[name]
        for i,j in PAIRS[:2]:
            d=gap[rule,k,i,j]
            row+=['900',pval(d),effect(d),interval(d)]
        lines.append(line(row))
    return '\n'.join(lines)
def header():
    return r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{1.55pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}
\toprule"""
def end(caption,label):
    return '\n'.join([r'\bottomrule',r'\end{tabular*}',r'\caption{'+caption+'}',r'\label{tab:'+label+'}',r'\end{table*}'])
def levels():
    lines=[header(),r"""& & \multicolumn{3}{c}{\textbf{Group}} & \multicolumn{3}{c}{\textbf{Card only}} & \multicolumn{3}{c}{\textbf{Ours}}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}
Cards kept & $k$ & EM & F1 & Input & EM & F1 & Input & EM & F1 & Input\\
\midrule"""]
    def add(r,k,name):
        row=[name,str(k or '--')]
        for arm in ARMS:
            m=means[r,k,arm]
            row.extend([format(m[x],'.2f') for x in ['em_pct','f1_pct']]+[format(m['prompt_tokens_mean'],'.1f')])
        lines.append(line(row))
    add('empty',0,'Empty')
    add('full',0,'Full')
    for rule,name in GROUPS:
        lines.append(r'\midrule')
        for k in [1,2,4,8]:add(rule,k,name if k==1 else '')
    lines.append(r'\midrule')
    add('average',None,r'\textbf{Matched mean}')
    lines.append(end(r"""One frozen answerer reads all three teams' final boards. EM and token F1 are percentages.
Input counts the mean tokens in the final prompt. Each row uses 300 questions and three seed pairs per team.
The empty prompt for a question is identical across teams and seeds. The last row weights the 16 capped
settings equally. All rows use the new batch order.""",'equallevels'))
    return '\n'.join(lines)
def contrasts():
    lines=[header(),r"""& & \multicolumn{3}{c}{\textbf{Ours vs.\ Group}} & \multicolumn{3}{c}{\textbf{Card only vs.\ Group}} & \multicolumn{3}{c}{\textbf{Ours vs.\ Card only}}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}
Rule & $k$ & Gap & 95\% CI & $p$ & Gap & 95\% CI & $p$ & Gap & 95\% CI & $p$\\
\midrule"""]
    def add(r,k,name):
        row=[name,str(k or '--')]
        for i,j in PAIRS:
            d=gap[r,k,i,j]
            row.extend([effect(d),interval(d),pval(d)])
        lines.append(line(row))
    add('full',0,'Full')
    add('average',None,'Mean')
    add('attenuation',None,'Drop')
    for rule,name in GROUPS:
        lines.append(r'\midrule')
        for k in [1,2,4,8]:add(rule,k,name if k==1 else '')
    lines.append(end(r"""Paired differences in exact match (percentage points). Mean averages the 16 matched
conditions. Drop subtracts the mean gap from the full gap within the same replay. Intervals are pointwise
over 164 support clusters. The six tests for Mean and Drop share one Holm correction. The 48 remaining
tests share another. The full-board gaps are descriptive. All empty-board differences are zero.""",'equalgaps'))
    return '\n'.join(lines)
if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=True)
    for name,func in [('mainblock',mainblock),('levels',levels),('contrasts',contrasts)]:
        (folder/(name+'.tex')).write_text(func()+'\n',encoding='utf-8',newline='\n')
