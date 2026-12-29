"""Post-score analysis, never invoked by any GPU job. Writes anonymous numbers only.
Run from the intervention parent on the experiment host after closure of the requested module.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np
import sys,json
root=Path.cwd()
assert root.name=="acl_interventions_20261224" and __debug__
old=root.parent/"clean_qa_20261221"
sys.path[:0]=[str(root/'relay'),str(root/'residual'/'residual'),str(root/'residual'),str(root/'relay/eval')]
from summarize import ci
from clean_io import commit, read, sha, digest
from estimate import audit
seeds=(1,2,3)
modes=('direct-512','default-1024','default-8192','thinking-8192')
n=300
R=root/'derived'
def ready(k):
    d=root/k
    assert (d/'queue/study.exit').read_text().strip()=='0'
    assert not (d/'queue/study.running').exists()
    return d/'results'
def interval(x,c):
    assert len(x)==n
    return dict(pp=100*float(np.mean(x)),ci_pp=[100*y for y in ci(x)],cluster_pp=[100*y for y in ci(x,c)],
                wins=int(np.sum(x>0)),losses=int(np.sum(x<0)))
def scores(p,ids):
    z=read(p/'scores.json')
    assert z['predictions_sha256']==sha(p/'generated.json') and z['n']==300 and z['role']=='held'
    assert [q['problem'] for q in z['rows']]==ids and z['labels_sha256']=='153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2'
    assert z['correct']==sum(q['em'] for q in z['rows'])
    return [{k:q[k] for k in ('em','f1','cut','cut_calls','calls','parsable','prompt_tokens','completion_tokens',
        'cached_prompt_tokens','wall_seconds_per_item','exact_first_wave','reader_calls','hop_first_wave',
        'accepted_cards','unclosed_reasoning') if k in q} for q in z['rows']]
def summarize(data):
    assert len(data) in (1,3) and all(len(run)==n for run in data)
    cols=['em','f1','cut','parsable','prompt_tokens','completion_tokens']
    if 'calls' in data[0][0]: cols.extend(['calls','cached_prompt_tokens','wall_seconds_per_item'])
    ans={k:float(np.mean([row[k] for run in data for row in run])) for k in cols}
    ans['correct_counts']=[sum(row['em'] for row in run) for run in data]
    if 'exact_first_wave' in data[0][0]:
        wave=np.array([[r['exact_first_wave'] for r in run] for run in data])
        ans.update(first=float(np.mean(wave==1)),ever=float(np.mean(wave>0)))
    return ans
def vec(data):
    return np.mean([[q['em'] for q in run] for run in data],axis=0)
def closed(k):
    d=ready(k)
    base=old/'results'
    if k=='residual':
        p=d/'residual_audit'
        rows=read(p/'scores.json')
        assert len(rows)==read(p/'receipt.json')['cards']==600 and [v['index'] for v in rows]==list(range(600))
        assert [sum(v['seed']==i for v in rows) for i in seeds]==[182,172,246] and sum(v['dup'] for v in rows)==70
        for v in rows:
            assert len(v['rerun_credits'])==4 and all(t in [-1,0,1] for t in v['rerun_credits'])
            assert v['edit_credit']==v['factual_em']-v['edit_em'] and v['repair_credit']==v['factual_em']-v['repair_em']
            assert v['rerun_credits']==[v['factual_em']-t for t in v['rerun_em']]
        def report(rs,group):
            arr=lambda f:np.array([q[f] for q in rs])
            return audit(arr(group),arr('dup')==1,arr('edit_credit'),arr('rerun_credits'),arr('repair_credit'))
        res=dict(question=report(rows,'question'),support=report(rows,'cluster'),receipt=sha(p/'receipt.json'),
                 any_reinsertion=sum(q['reinsertions']>0 for q in rows),
                 cut=np.sum([q['cut'] for q in rows],axis=0).tolist(),
                 unparsable=np.sum([q['unparsable'] for q in rows],axis=0).tolist())
        return res,rows
    if k=='mechanism':
        p=d/'worlds'
        s=read(p/'scores.json')
        assert s['seal_sha256']==sha(p/'seal.json') and s['block_scores_sha256']==sha(p/'block_scores.json')
        return s,read(p/'block_scores.json')
    o=read(base/'observations.json')
    ids=read(old/'plan/clean/split.json')['held']
    clusters=o['clusters']
    assert len(clusters)==n and len(set(clusters))==164
    out={}
    aligned={}
    if k=='relay':
        p=d/'readout'
        m=read(p/'matrix.json')
        assert m['total']==17400 and len(m['runs'])==58 and all(len(v)==n for v in m['runs'].values())
        cells=m['runs']
        aligned=m
        out['receipt']=sha(p/'blind_receipt.json')
        out['means']={};out['contrasts']={}
        for a in ['base','F-GS','F-CS','S']:
            heads=[a] if a=='base' else [a+'-s'+str(i) for i in seeds]
            use={v:[cells[f'{h}__{h}__{v}'] for h in heads] for v in ('first','full','no_quotes','empty')}
            if a!='base':
                use.update(base_writer=[cells[f'base__{h}__full'] for h in heads],
                           base_answerer=[cells[f'{h}__base__full'] for h in heads])
            out['means'][a]={v:summarize(y) for v,y in use.items()}
            x={v:vec(y) for v,y in use.items()}
            dlt={'full - '+v:interval(x['full']-z,clusters) for v,z in x.items() if v!='full'}
            if a!='base':
                for v in ('base_writer','base_answerer'): dlt[v+' - base']=interval(x[v]-base_em,clusters)
                dlt['interaction']=interval(np.rint(3*(x['full']-x['base_writer']-x['base_answerer']+base_em))/3,clusters)
            else: base_em=x['full']
            out['contrasts'][a]=dlt
        return out,aligned
    oldruns=o['runs']
    by={a:[oldruns[a+'-s'+str(i)] for i in seeds] for a in ('S','F-CS','F-GS')}
    by['base']=[oldruns['base']]
    if k=='gate':
        assert read(d/'verify_training.json')['complete_runs']==3 and read(d/'verify.json')['passed']
        assert read(d/'blind_receipt.json')['verified_rows']==900
        out['receipt']=sha(d/'blind_receipt.json')
        for i in seeds:
            name='F-GP-s'+str(i)
            aligned[name]=scores(d/'eval'/name,ids)
        by['F-GP']=list(aligned.values())
        comparisons=[('F-GP','F-GS'),('F-CS','F-GP'),('S','F-GP'),('S','F-CS')]
    else:
        assert k=='solo'
        p=d/'solo_eval'
        assert read(p/'receipt.json')['rows']==3600
        out['receipt']=sha(p/'receipt.json')
        comparisons=[]
        for mode in modes:
            tag='solo-'+mode
            by[tag]=[]
            by[mode]=[oldruns[mode]]
            for i in seeds:
                name='RLOO-s'+str(i)+'-'+mode
                aligned[name]=scores(p/'runs'/name,ids)
                by[tag].append(aligned[name])
            comparisons.extend([(tag,mode)]+[(a,tag) for a in ('S','F-CS','F-GS')])
    out['means']={a:summarize(b) for a,b in by.items()}
    out['contrasts']={a+' - '+b:interval(vec(by[a])-vec(by[b]),clusters) for a,b in comparisons}
    return out,aligned
if __name__=='__main__':
    for k in sys.argv[1:]:
        assert k in ('residual','relay','solo','gate','mechanism')
        report,aligned=closed(k)
        commit(R/f'{k}_observations.json',aligned)
        commit(R/f'{k}_summary.json',report)
        print(k,sha(R/f'{k}_observations.json'),sha(R/f'{k}_summary.json'))
