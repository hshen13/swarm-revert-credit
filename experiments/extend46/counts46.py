"""Summarize differences between edited boards, without outcomes."""
from collections import Counter
from pathlib import Path
import hashlib,json
E=Path(__file__).resolve().parent
p=E/'evidence/checks/opportunities.json'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='aef2170c840d9490b7932b3ba2f36bb5e45b40b191dbcaf2cef5467c0bdabf8e'
data=json.loads(p.read_bytes())
for path,h in data['revision'].items():assert hashlib.sha256((E/path).read_bytes()).hexdigest()==h
out=['# 哪些删除会改变下游回复？','','逐条遮住已发卡，比较固定提案下的编辑差异。每组 300 题 × 3 个种子，未读取答案。末列以 900 条轨迹为分母。','',
     '| 旧策略 | 原卡 | EWR 与直接擦除不同 | RD 与 R0 不同 | RD 与旧 Repair 不同 | 保住的下游回复 | 至少一次级联的轨迹 |',
     '|---|---:|---:|---:|---:|---:|---:|']
for a,name in [('F-GS','Group'),('F-GP','Posted Group'),('F-CS','Card only'),('S','EWR')]:
    c=Counter()
    for i in range(1,4):
        t=data['by_head'][a+'-s'+str(i)]
        assert t['episodes']==300 and t['RD_ne_Repair']==t['saved_child']
        assert t['RD_ne_R0']==t['EWR_ne_Card']-t['saved_child']+t['saved_any_but_not_all']
        c.update(t)
    def frac(k,n=c['accepted']):return f"{c[k]:,} ({c[k]/n:.2%})"
    out.append(f"| {name} | {c['accepted']:,} | {frac('EWR_ne_Card')} | {frac('RD_ne_R0')} | {frac('RD_ne_Repair')} | {c['saved_children']} | {frac('episodes_EWR_ne_Card',900)} |")
out+=['','EWR 的 508 次级联共删去 622 条下游回复。17 次能靠替补保住至少一条，涉及 22 条回复，其中 3 次只保住部分分支。RD 与 R0 仍有 494 次不同。只有其他读者在上一轮给出同一触发值才能接替。近义改写不计入。','',
      '真实读者看得到整块板，仍可能因旁支变化而改变回答。此表不能证明训练增益。','',
      '[匿名计数](evidence/checks/opportunities.json) · [逐帖检查](opportunities.py) · [汇总复算](counts46.py)']
(E/'FINDINGS_zh.md').write_bytes(('\n'.join(out)+'\n').encode())
