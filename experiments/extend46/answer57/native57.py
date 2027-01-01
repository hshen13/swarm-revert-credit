"""CPU only. Test identity *files* and a separate scripted, blinded call path.
Never start an inference engine, accept a live activation, or touch scoring labels.
"""
from collections import Counter
from pathlib import Path
import json,os,sys,shutil,tempfile
import bound as b
from bound import identity54 as ident,digest,D,J
from execute53 import assignments,INPUT
from check_native53 import Simulated

def scripted(api,tok,profile,views,pack):
    # Explicit fixture marker keeps the simulated profile out of live/replay.
    fixture=dict(profile,simulation='Rule output. Never an active model.')
    sheet,index=b.sheet(fixture,pack,views,design_pin=pack['commitment_sha256'],seed=2,
                        activation_pin=digest('No activation, rehearsal only.'),split_pin=INPUT)
    pin=digest(sheet)
    refs={};protocols={}
    for p,blocks in index.items():
        totals=Counter()
        refs[p]=[]
        trace=[]
        for i,plan in enumerate(blocks):
            engine=Simulated(tok,fixture['tokenizer']['stops'],fixture['mode'])
            args=api,tok,sheet,pin,fixture,views[plan[0]['question']],plan,p,i
            rows,blob,stats=b._block(*args,engine=engine)
            raw=json.dumps(blob,sort_keys=True,allow_nan=False)
            seal=digest(blob)
            assert b._block(*args,old=json.loads(raw),seal=seal)==(rows,blob,stats)
            refs[p].append(dict(archive=seal,plan=digest(plan),policy=pin,rows=digest(rows)))
            totals.update(stats['observed'])
            totals.update(assigned=len(rows),posted=sum(stats['posted']),upper=stats['upper']['calls'],
                          static_reused=stats['static_reused'])
            trace.append([rows,[[z['action'],z['text'],z['seed']] for g in blob['calls']['groups'] for z in g]])
        protocols[p]=dict(counts=totals,trace=digest(trace))
    return dict(policy=pin,inventory=b.inventory(sheet,pin,refs),protocols=protocols)

def main(model):
    from transformers import AutoTokenizer
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['HF_HUB_OFFLINE']=='1'
    root=Path.cwd()
    ram=Path('/dev/shm/arr_swarm_extend46')
    ds,folder={'qwen':('wiki','fit50/wiki'),'mini':('musique','mini50/mini')}[model]
    assert root==ram/folder and shutil.disk_usage(ram).free>8*10**9
    api=b.api_for(root)
    items,_=assignments(api)
    views={}
    for i,item in enumerate(items[:8]):
        t=item.policy_input()
        views[i]=dict(id=t.id,question=t.question,evidence=list(t.evidence))
    pack=b.design.design([dict(question=i,cluster=i) for i in views],salt=digest('CPU rehearsal only'),
                         seeds=[2],ordinals=[0],readers_per_wave=4)
    tok=AutoTokenizer.from_pretrained(ident.model_files(model),local_files_only=True,trust_remote_code=False)
    params=dict(root=root,tokenizer=tok,model=model,dataset=ds)
    report=dict(scope='Scripted development rehearsal, only CPU export checks and accounting. No model replies.',
                source=b.source_hash(),manifest=ident.file_sha(D/'native.sha256'),
                split=INPUT,design=pack['commitment_sha256'],profiles={},simulated={})
    def check_one(kw):
        profile=ident.preflight(**kw)
        key=profile['run']
        assert key not in report['profiles']
        report['profiles'][key]=profile
        result=scripted(api,tok,profile,views,pack)
        assert profile==ident.preflight(**kw)
        report['simulated'][key]=result
        print(model,key,result['policy'],[v['counts']['calls'] for v in result['protocols'].values()],flush=True)
    check_one(params)
    if model=='qwen':
        from swarm.ours_a42 import qwen_serving_adapter
        receipts=J/'fit50/verified/wiki'
        pins=ident.read(D/'pins-wiki-s2.json')
        assert set(pins)=={a+'-s2' for a in ('F-CS','S','R0','RD','F-GS','F-GP')}
        for ix,(run,pin) in enumerate(sorted(pins.items()),1):
            src=ident.source(root,receipts,run,receipt_sha256=pin)
            with tempfile.TemporaryDirectory(dir=ram/'tmp',prefix='export57-') as temp:
                for k in (ident.CONFIG,ident.WEIGHT):shutil.copyfile(src/k,Path(temp)/k)
                out=qwen_serving_adapter(Path(temp))
                check_one(dict(**params,mode='reader',receipts=receipts,run=run,receipt_sha256=pin,
                               export=out,adapter_id=ix))
    target=D/f'{model}.json'
    data=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if target.exists():assert data==target.read_bytes()
    else:
        with target.open('xb') as stream:stream.write(data)
    print(ident.file_sha(target))
if __name__=='__main__':main(sys.argv[1])
