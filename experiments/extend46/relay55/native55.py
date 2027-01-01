"""Offline CPU rehearsal. Only scripted responses and the frozen development projection."""
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import json,os,sys,zlib
D=Path(__file__).resolve().parent
J=D.parent
sys.path[:0]=[str(J/"relay54"),str(J/"relay53")]
import synth,activation,identity54 as identity,partners
from check_native53 import Simulated
from execute53 import assignments,BRANCHES,PROTOCOLS

def profile(name,tok,api,stops,caps,out,ref):
    items,pairs=assignments(api)
    baseline=ref['simulation']['counts']
    reports={}
    for mode in partners.MODES:
        dest=out/mode
        stack=dict(scripted=True,mode='reader',tokenizer=ref['revision'])
        args=api,tok,stops,mode,caps
        kw=dict(stack=stack,n=48,batch=24)
        test=Simulated(tok,stops,'reader')
        seal=partners.run(*args,test,dest,**kw)
        counts=defaultdict(Counter)
        roles=defaultdict(Counter)
        traces=[]
        bytes_used=sum(p.stat().st_size for p in dest.iterdir())
        for start,schedule,rows,budget in partners.replay(*args,dest,seal,**kw):
            archive=json.loads(zlib.decompress((dest/f'{start:04}-{schedule}.z').read_bytes()))
            group=slice(start,start+24)
            by_id=partners.branches.scope(items[group],pairs[group],0,False)
            # Routing check uses a sentinel, not a claimed inference identity.
            sentinel=dict(mode="reader",adapter=dict(simulation=True),train_answerer=False,
                          tokenizer=dict(stops=stops),caps=list(caps))
            roles[schedule].update(identity.check_archive(sentinel,archive,pairs=by_id,partner_mode=mode))
            for branch in BRANCHES:
                counts[schedule].update(budget[branch])
                for r in rows[branch]:
                    assert r["em"] is r["f1"] is None
                    calls=r["audit52"]["calls"]
                    traces.append([schedule,branch,r["problem"],[(x["action"],x["seed"],x["response"]["text"]) for x in calls]])
        assert synth.digest(traces)==ref['simulation']['trace']
        for p in PROTOCOLS:
            assert {k:v for k,v in counts[p].items() if k!='adapted_calls'}=={
                    k:v for k,v in baseline[p].items() if k!='adapted_calls'}
            assert sum(roles[p].values())==counts[p]['calls']
            assert 0<counts[p]['adapted_calls']<=roles[p]['reader']
        reports[mode]=dict(seal=seal,counts=counts,roles=roles,trace=synth.digest(traces),bytes_used=bytes_used)
        print(name,mode,[(k,v['calls'],v['adapted_calls']) for k,v in counts.items()],flush=True)
    for p in PROTOCOLS:
        n=[reports[mode]['counts'][p]['adapted_calls'] for mode in ('sources','others','all')]
        assert n[0]+n[1]==n[2]==reports['all']['roles'][p]['reader']
    return reports

def main(name):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ['HF_HUB_OFFLINE']=='1'
    assert name in ('qwen','mini')
    from swarm.tasks import TaskInput
    import swarm.ours_a13_relay as original
    from transformers import AutoTokenizer
    ds='wiki' if name=='qwen' else 'musique'
    root=Path.cwd()
    ref=identity.read(J/'relay53'/(name+'.json'))
    assert identity.runtime(root,name,ds,None)==ref['runtime']
    path=identity.snapshot(name)
    assert path.name==ref['revision'] and identity.file_sha((path/'tokenizer.json').resolve())==ref['tokenizer']
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    stops=synth.native_stops(path,tok)
    caps=identity.caps(name,ds)
    assert stops==ref['stops'] and caps==ref['caps']
    api=SimpleNamespace(**{**vars(original),"TaskInput":TaskInput})
    batch=synth.build(api,tok,stops,caps)
    manifest=synth.manifest(batch)
    pin=activation.digest(manifest)
    activation.validate_manifest(manifest,pin)
    assert synth.build(api,tok,stops,caps)==batch
    summary=dict(scope='CPU tokenizer only. Synthetic suffixes and scripted responses to 48 development assignments.',
                 runtime=ref['runtime'],revision=ref['revision'],tokenizer=ref['tokenizer'],caps=caps,stops=stops,
                 plan=identity.file_sha(D/'native.sha256'),manifest=manifest,manifest_sha256=pin,
                 probes_sha256=synth.digest(batch),roles=Counter(r['role'] for r in batch),
                 prompt_tokens=sum(r['prompt_tokens'] for r in batch),
                 completion_tokens=sum(r['completion_tokens'] for r in batch))
    print(name,summary['roles'],pin,summary['prompt_tokens'],summary['completion_tokens'],flush=True)
    with TemporaryDirectory(dir=os.environ['TMPDIR'],prefix='sim55-') as tmp:
        summary['simulation']=profile(name,tok,api,stops,caps,Path(tmp),ref)
    path=D/f'{name}.json'
    raw=(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():assert path.read_bytes()==raw
    else:
        with path.open('xb') as f:f.write(raw)
    print(identity.file_sha(path),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    main(sys.argv[1])
