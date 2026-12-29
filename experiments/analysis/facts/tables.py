"""Write plain booktabs rows and a Markdown result table from the checked dispatch replay."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
data=json.loads((here/'summary.json').read_bytes())
labels={'base':'Untrained','group':'Group','card':'Card only','repair':'Repair'}
top=r'''\begin{table*}[t]
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}
\toprule
Team & Original & Filtered & Change & 95\% interval & Holm $p$ & Blocked & Empty & Wins / losses\\
\midrule'''
bottom=r'''\bottomrule
\end{tabular*}
\caption{Fact checking at write time in the dispatch task. Accuracy is in percent, changes are in percentage points.
Blocked counts individual reports. Empty counts requests for which neither report survives.
Wins and losses count answers that switch to correct or incorrect, respectively.
Counts cover 256 requests at initialization and 768 request--seed pairs per trained team.
Intervals resample 64 blocks. The six tests share a Holm correction. The final two rows subtract the other team's score from Repair's.}
\label{tab:gate}
\end{table*}'''
md=['|Team|Original EM|Filtered EM|Change (pp)|95% interval|Holm p|Blocked|Empty|Wins / losses|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
tex=[top]
def stats(key):
    t=data['tests'][key]
    a,b=t['ci']
    q=t['holm']
    return [f"{t['gain_pp']:+.2f}", f'[{a:.2f}, {b:.2f}]','<.0001' if q<.0001 else f'{q:.4f}'.removeprefix('0')]
for k,name in labels.items():
    m=data['means'][k]
    cells=[name,f"{m['live']:.2f}",f"{m['filtered']:.2f}",*stats(k),str(m['removed']),str(m['empty']),f"{m['wins']} / {m['losses']}"]
    md.append('|'+'|'.join(cells)+'|')
    tex.append(' & '.join('$'+x+'$' if 3<=i<=5 else x for i,x in enumerate(cells))+r'\\')
tex.append(r'\midrule')
for k in ['card','base']:
    lab='Repair vs. '+labels[k]+' (both filtered)'
    a,b,c=stats('filtered repair - '+k)
    tex.append(r'\multicolumn{3}{@{}l}{'+lab+r'} & $'+a+'$ & $'+b+'$ & $'+c+r'$ & & & \\')
    md.append('|'+lab+'| | |'+a+'|'+b+'|'+c+'| | | |')
tex.append(bottom)
for path,x in [('gate.tex',tex),('scores.md',md)]:
    (here/path).write_bytes(('\n'.join(x)+'\n').encode())
