"""Offline arithmetic and exact test reproduction from anonymous aggregate records."""
from pathlib import Path
from fractions import Fraction
from hashlib import sha256
from collections import Counter
from itertools import product
import json, math

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def close(a,b):
    assert math.isclose(a,b,abs_tol=1e-10),(a,b)

def signflip(counts,observed):
    # Independently convolve the two equally weighted signs for every nonzero cluster.
    weights=[int(k) for k,v in counts.items() for _ in range(v)]
    assert len(weights)==164 and all(m>=0 for m in weights)
    dist={0:1}
    for w in weights:
        freq=Counter()
        for z,v in dist.items():
            freq[z-w]+=v
            freq[z+w]+=v
        dist=freq
    assert sum(dist.values())==2**164 and observed in dist
    return Fraction(sum(v for z,v in dist.items() if abs(z)>=abs(observed)),2**164)

def main():
    for line in (ROOT/'freeze.sha256').read_text().splitlines():
        pin,file=line.split()
        assert digest(ROOT/file)==pin
    result=read(OUT/'summary.json')
    audit=read(OUT/'audit.json')
    receipt=read(OUT/'receipt.json')
    assert digest(OUT/'summary.json')==audit['summary_sha256']
    plan=receipt['design']
    assert plan['freeze']==digest(ROOT/'freeze.sha256')
    assert plan['distinct']==receipt['manifest']['count']==receipt['seal']['verified']==20602
    assert plan['rows']==receipt['seal']['slots']==audit['verified_rows']==48600
    assert not receipt['seal']['labels_opened'] and plan['empty']==24
    assert result['design']['n_questions']==300 and result['design']['n_clusters']==164
    def key(r):return r['rule'],r['k'],r['arm']
    def pair(r):return r['rule'],r['k'],r['left'],r['right']
    data={key(r):r for r in result['means']+result['pooled_means']}
    checks={pair(r):r for r in audit['contrasts']}
    assert len(data)==57 and len(checks)==60
    arms=['S','F-GS','F-CS']
    grid=list(product(('first','recent','random','bm25'),(1,2,4,8)))
    for arm in arms:
        for rule,k in grid+[('full',0),('empty',0),('average',None)]:
            r=data[rule,k,arm]
            assert r['n']==(14400 if rule=='average' else 900)
            for name in ['n','correct','parsable','cut','cards_total','prompt_tokens_total','empty_boards']:
                assert r[name]==sum(m[name] for m in r['per_seed'])
                if rule=='average':assert r[name]==sum(data[t,x,arm][name] for t,x in grid)
            close(r['em_pct'],100*r['correct']/r['n'])
            close(r['cards_mean'],r['cards_total']/r['n'])
            close(r['prompt_tokens_mean'],r['prompt_tokens_total']/r['n'])
            for name in ['f1_pct','prompt_tokens_mean','em_pct','completion_tokens_mean']:
                close(r[name],sum(m[name] for m in r['per_seed'])/3)
                if rule=='average':close(r[name],sum(data[t,x,arm][name] for t,x in grid)/16)
            if k:
                assert r['cards_total']==plan['visible'][str(k)] and r['empty_boards']==24
                assert 900-r['underfilled']==plan['filled'][str(k)]
            if rule in ('full','empty'):
                assert r['correct']==receipt['controls'][rule+'_'+arm]['new']
    assert [receipt['controls']['full_'+a]['old'] for a in arms]==[391,292,400]
    for family,count in [('grid',48),('primary',6),('controls',6)]:
        comparisons=result[family]
        assert len(comparisons)==len(set(map(pair,comparisons)))==count
        for r in comparisons:
            rule,k,a,b=pair(r)
            check=checks[pair(r)]
            diff=rule=='attenuation'
            def vector(arm,metric):
                x=data['average' if diff else rule,k,arm][metric]
                return data['full',0,arm][metric]-x if diff else x
            for metric,column in [('em_pct','em_pp'),('f1_pct','f1_pp'),('prompt_tokens_mean','prompt_tokens')]:
                close(r[column]['delta'],vector(a,metric)-vector(b,metric))
                close(r[column]['delta'],sum(r[column]['per_seed'])/3)
            num=r['em_numerator']
            close(100*num/r['em_denominator'],r['em_pp']['delta'])
            if family!='controls':
                p=signflip(check['absolute_cluster_counts'],num)
                assert p==Fraction(r['exact_p']) and float(p)==r['p_two_sided']
        if family!='controls':
            ps=sorted(comparisons,key=lambda r:Fraction(r['exact_p']))
            for i,q in enumerate(ps):
                adjusted=min(Fraction(1),max((count-j)*Fraction(t['exact_p']) for j,t in enumerate(ps[:i+1])))
                assert Fraction(q['exact_holm'])==adjusted and float(adjusted)==q['p_holm']
    print('PASS: 54 cells, 3 pooled summaries, 60 contrasts, 54 exact tests and both Holm families.')
    print('Cluster intervals require the private numerical rows. Their independent on-host check is recorded in audit.json.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    main()
