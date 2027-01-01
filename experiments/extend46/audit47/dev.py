"""Recalculate the development eligibility decision from anonymous item counters."""
from pathlib import Path
import hashlib,json,sys,math
assert __debug__
base=Path(__file__).resolve().parents[1]/"evidence"
def verify(root,seal,expected):
    rows={}
    for entry in (root/seal).read_text().splitlines():
        h,f=entry.split('  ')
        if not f.endswith('.json') or '/dev/' not in '/'+f:continue
        b=(base/f).read_bytes()
        assert hashlib.sha256(b).hexdigest()==h
        x=json.loads(b)
        key=x['model']+'-'+x['dataset']
        assert key==Path(f).stem and key in expected and key not in rows
        o=x['observations']
        assert x['n']==len(o)==50 and [r['item'] for r in o]==list(range(50))
        right=sum(i['em'] for i in o)
        assert all(i['em'] in [0,1] and 0<=i['f1']<=1 for i in o)
        assert right==x['correct'] and right/50==x['em']
        assert math.isclose(sum(r['f1'] for r in o)/50,x['f1'])
        assert sum(not r['parsable'] for r in o)==x['unparsable']
        assert sum(r['cut_calls']>0 for r in o)==x['any_cut_questions']
        t=x['truncation']
        cut=sum(r['cut_calls'] for r in o)
        n=sum(r['calls'] for r in o)
        final=sum(r['final_cut'] for r in o)
        assert all(0<=r['final_cut']<=r['cut_calls']<=r['calls'] for r in o)
        assert (cut,n,final,50)==(t['all']['cut'],t['all']['n'],t['final']['cut'],t['final']['n'])
        for field in ('n','cut','prompt_tokens','completion_tokens'):
            assert t['all'][field]==t['reader'][field]+t['answerer'][field]
        for c in t.values():assert c['cut_rate']==c['cut']/c['n']
        passed=10<=right<=40 and final<3 and cut*20<n
        assert passed==x['passed']
        rows[key]=(x['inputs_sha256'],x['split_audit_sha256'],x['revision'],cut*20>=n or final>=3)
        print(key,right,cut,n,final,x['unparsable'],passed)
    assert set(rows)==expected
    return rows

old=verify(base,"dev46.done",{'mini-musique','qwen-musique','qwen-hotpot','qwen-wiki'})
if (base/'cal47/dev47.done').exists():
    new=verify(base/'cal47','dev47.done',{k for k,v in old.items() if v[3]})
    for k in new:assert new[k][:3]==old[k][:3]
