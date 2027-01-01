"""Scripted native integration. First 48 synthetic development views.
No reference answers, model inference, stored raw prompts or replies.
"""
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import sys,os,json,zlib
import paired
D=Path(__file__).resolve().parent
J=D.parent
sys.path.insert(0,str(J/'relay54'))
from identity54 import runtime,snapshot,read,file_sha
from check_native53 import Simulated
from execute53 import assignments,INPUT
from engine53 import native_stops,digest

def exercise(api,tok,stops,caps,items,p):
    total=Counter()
    structures=Counter()
    traces=[]
    seals=[]
    pins=[]
    statuses=Counter()
    for idx,item in enumerate(items):
        t=item.policy_input()
        view=dict(id=t.id,question=t.question,evidence=list(t.evidence))
        plan=[dict(question=idx,seed=1,rollout=0,wave=w,reader=r,draw=0,cluster=idx)
              for w in range(1,paired.END[p]) for r in range(16)]
        # Identity and cluster numbers are opaque fixture indices only.
        pin=digest(dict(schema=1,mode='reader',protocol=p,caps=list(caps),stops=list(stops),
                   plan=digest(plan),view=digest(view),read_wave=paired.END[p]))
        pins.append(pin)
        engine=Simulated(tok,stops,'reader')
        args=api,tok,stops,'reader',caps,view,plan,p
        records,blob=paired.block(*args,commitment=pin,engine=engine)
        raw=zlib.compress((json.dumps(blob,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode(),1)
        seal=digest(blob)
        seals.append(seal)
        saved=json.loads(zlib.decompress(raw))
        reconstructed,rebuilt=paired.block(*args,commitment=pin,saved=saved,seal=seal)
        assert records==reconstructed and rebuilt==blob and len(records)==len(plan)
        stats=blob['calls']['stats']
        actions=[[r['action'],r['seed'],r['text'],r['adapter']] for g in blob['calls']['groups'] for r in g]
        traces.append([actions,records])
        total.update({k:stats[k] for k in ('calls','adapted_calls','prompt_tokens','completion_tokens','cut')})
        total.update(positions=len(plan),views=1,compressed_bytes=len(raw),groups=len(blob['calls']['groups']),
                     readers=stats['roles']['reader']['calls'],answerers=stats['roles']['answerer']['calls'])
        for row,proof in zip(records,blob['proof']['rows'],strict=True):
            structures[row['structure']]+=1
            statuses[row['status']]+=1
            assert row['answers']['factual']==row['answers']['repeat']
            for k,x in proof['probes'].items():
                assert x['answer']==row['answers'][k]
            if row['status']=='posted':
                assert row['boards']['factual']==row['boards']['sham']
                total['static_readout_saved']+=6-len({proof['probes'][k]['request_id'] for k in ('factual',*paired.RULES)})
    assert sum(statuses.values())==sum(structures.values())==total['positions']==48*16*(paired.END[p]-1)
    assert total['adapted_calls']==total['readers'] and total['calls']==total['readers']+total['answerers']
    return dict(plan=digest(pins),seals=digest(seals),scripted_trace=digest(traces),
                counts=total,structures=structures,statuses=statuses)

def main(name):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
    assert name in ('qwen','mini')
    from swarm.tasks import TaskInput
    from swarm.ours_v4 import check_card
    import swarm.ours_a13_relay as a13
    from transformers import AutoTokenizer
    ds='wiki' if name=='qwen' else 'musique'
    ref=read(J/f'relay55/{name}.json')
    assert runtime(Path.cwd(),name,ds,None)==ref['runtime']
    path=snapshot(name)
    assert path.name==ref['revision'] and file_sha((path/'tokenizer.json').resolve())==ref['tokenizer']
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    stops=native_stops(path,tok)
    assert stops==ref['stops']
    api=SimpleNamespace(**{**vars(a13),'TaskInput':TaskInput,'check_card':check_card})
    items,_=assignments(api)
    report=dict(scope='Scripted development rehearsal only, do not interpret as model results.',name=name,
                manifest=file_sha(D/'native.sha256'),input_sha256=INPUT,runtime=ref['runtime'],revision=path.name,
                caps=ref['caps'],tokenizer=ref['tokenizer'],stops=stops,protocols={})
    for protocol in ('natural','fixed'):
        h=exercise(api,tok,stops,ref['caps'],items[:48],protocol)
        print(name,protocol,dict(h['counts']),dict(h['statuses']),dict(h['structures']),flush=True)
        report['protocols'][protocol]=h
    buf=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    target=D/f'{name}.json'
    if target.exists():assert target.read_bytes()==buf
    else:
        with target.open('xb') as f:f.write(buf)
    print(file_sha(target))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main(sys.argv[1])
