"""Descriptive, post hoc: compare exact downstream messages to blinded continuations.
No new samples. No model calls. Original records and answers remain on worker.
"""
from pathlib import Path
import sys,os,json
from collections import defaultdict
J=Path(__file__).resolve().parent
sys.path.insert(0,str(J))
import audit_branches as a
import opportunities as op
def keys(cards,wave):
    return {(x["wave"],x["reader"],x["value"]) for x in cards if x["wave"]>wave}
def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    assert a.sha(a.__file__)=='661e396e4a99100c32ad862665487992a9dd4e52dea6b32845510e7a2939b5d6'
    assert a.sha(J/'learning/learning46.py')==a.read(J/'checks/opportunities.json')['revision']['learning/learning46.py']
    assert (a.OUT/'sample.json').is_file()
    # Disable every write in the historical driver. The frozen inventory must agree.
    def verify_only(p,o):assert a.read(p)==json.loads(json.dumps(o))
    a.commit=verify_only
    inputs=a.prepare()
    receipt,records=a.reconstruct(inputs)
    assert receipt==a.read(a.OUT/'receipt.json')
    items,allrows,_,_,samples,_=inputs
    result=[]
    for t in samples:
        i,seed,q,k=t['index'],t['seed'],t['problem'],a.key(t)
        fact=allrows[seed][q]
        task=items[q].policy_input()
        assert not task.supporting
        numbered=[a.sentences(task,h) for h in task.policy_evidence_indices(fact['share_count'])]
        board=fact['waves'][-1]['board']
        pos=[a.key(c) for c in board].index(k)
        v0,_=op.m.reconstruct(task,numbered,fact,pos,False)
        vd,rd=op.m.reconstruct(task,numbered,fact,pos,True)
        rec=records[i]
        old=rec['boards']
        simple=board[:pos]+board[pos+1:]
        variants={'Card':simple,'EWR':old['edit'],'Repair':old['repair'],'R0':v0,'RD':vd}
        wave,reader=k
        C=keys(simple,wave)
        hard=keys(old['edit'],wave)
        assert hard<=C and len(C-hard)==len(old['removed'])-1
        rescue=keys(vd,wave)&(C-hard)
        reports=[]
        for r in rec['reruns']:
            actual=keys(r['board'],wave)
            same=lambda b:[x for x in b if x['wave']<=wave]
            assert same(v0)==same(vd)==same(r['board'])
            reports.append(dict(factual=len(C),actual=len(actual),removed_original=len(C-actual),
                new_post=len(actual-C),lost_predicted=len((C-hard)-actual),regained=len((C-hard)&actual),
                saved_correct=len(rescue&actual),triggering_reader_changed=sum(x[1]!=reader for x in C^actual),
                by_edit={name:[len(keys(b,wave)-actual),len(actual-keys(b,wave))] for name,b in variants.items()}))
        result.append(dict(index=i,seed=seed,wave=wave,cascade=len(C-hard),saved=len(rescue),reruns=reports))
    assert len(result)==600 and sum(r['cascade']>0 for r in result)==30
    out=dict(source=a.sha(a.OUT/'receipt.json'),checks=a.sha(J/'checks/opportunities.json'),
             code=a.sha(__file__),scripts={p:a.sha(J/p) for p in ('historical_repair.py','opportunities.py','learning/learning46.py')},
             rows=result,scope='post hoc card sample. Four coupled continuation offsets, zero first. Counts exclude the edited wave.')
    target=J/'checks/branches46.json'
    with target.open('x') as h:json.dump(out,h,separators=(',',':'))
    print('blind continuations verified',len(result),receipt['continuations'],a.sha(target))
if __name__=='__main__':main()
