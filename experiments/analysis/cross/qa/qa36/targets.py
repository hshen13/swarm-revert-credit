"""Target-only live generation and fixed reader swaps. Same CPU and GPU code as source transfer."""
import os,sys,json,shutil,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
QA=D.parent
sys.path.insert(0,str(QA))
import run as R
import follow as F
from run import r,sha,commit,read,digest,checkpoint_digest,BASE,ARMS
SHM=(Path(__import__('os').environ['EWR_SCRATCH'])/'fit36')
src=QA/'out'
def configure(ds):
    global dsname,root,out
    assert ds in R.SETS
    dsname=ds
    root=D/ds
    out=root/'target'
    R.OUT=F.OUT=out
    R.source=source
def source(h):
    if h==BASE:return None,None,None
    assert h in r.TRAINED
    p=SHM/dsname/'adapters/clean_train'/h/'update_8'
    receipt=read(root/'verified'/(h+'.json'))
    assert receipt['dataset']==dsname and receipt['head']==h
    assert receipt['code']==sha(root/'runtime.sha256')
    assert receipt['source']==sha(D/'stratified'/dsname/'plan/clean/split_audit.json')
    frozen=receipt['checkpoint']
    assert checkpoint_digest(p)==frozen
    export=read(out/'heads.json')[h]['export']
    return p,frozen,export
def bind():
    import torch
    from swarm.ours_a42 import qwen_serving_adapter
    from safetensors.torch import load_file
    heads={}
    for h in r.TRAINED:
        p=SHM/dsname/'adapters/clean_train'/h/'update_8'
        saved=read(root/'verified'/(h+'.json'))
        assert checkpoint_digest(p)==saved['checkpoint']
        assert saved['initial']=='58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71'
        with tempfile.TemporaryDirectory(prefix='bind36-') as tmp:
            for n in saved['checkpoint']:shutil.copyfile(p/n,Path(tmp)/n)
            exp=qwen_serving_adapter(Path(tmp))
            old,new=[load_file(x/'adapter_model.safetensors') for x in (p,exp)]
            assert len(old)==len(new)==256
            assert all(torch.equal(new[k.replace('model.model.layers.','model.model.language_model.layers.')],v) for k,v in old.items())
            heads[h]=dict(source=saved['checkpoint'],export=checkpoint_digest(exp))
    commit(out/'heads.json',heads)
def preflight():
    from swarm.runtime import SEED,MODEL_CATALOG
    assert SEED==20261126 and MODEL_CATALOG[r.BASE]['revision']==r.REV
    assert read(D/'stratified'/dsname/'plan/clean/split.json')['held']==[q.id for q in R.items(dsname)]
    for q in R.items(dsname):R.ev.first_deal(q)
    print('inputs verified',dsname,flush=True)
def baseline():
    folder=src/'live'/dsname/BASE
    files=sorted(folder.glob('*.gz'))
    check=read(folder/'done.json')
    assert digest([sha(f) for f in files])==check['sha']
    rows=[x for f in files for x in R.load(f)['results']]
    assert len(rows)==300 and digest(rows)==check['out']
    return rows
def train_inventory():
    report=read(root/'reports/final.json')
    assert not report['errors'] and report['complete_runs']==9 and not report['review']
    assert report['verified_updates']==72 and report['verified_optimizer_steps']==576 and report['verified_rollouts']==4608
    assert report['retokenized_factual_prompts']>0
    for h in r.TRAINED:source(h)
    commit(out/'plan.json',dict(dataset=dsname,model=r.REV,inputs=sha(QA/'inputs'/dsname/'items.json'),
          heads=sha(out/'heads.json'),base_inventory=digest(baseline()),training=sha(D/'completed.sha256'),
          code=sha(D/'evaluation.sha256'),seeds=[1,2,3],live_batch=6,read_batch=48,settings=sha(QA/'freeze.sha256')))
def live(engine):
    for h in r.TRAINED:
        if (out/'live'/dsname/h/'done.json').exists():continue
        with R.route(engine,h):R.live(h,dsname,engine)
def boards():
    b={BASE:baseline()}
    for h in r.TRAINED:
        p=out/'live'/dsname/h
        b[h]=[x for f in sorted(p.glob('*.gz')) for x in R.load(f)['results']]
        assert digest(b[h])==read(p/'done.json')['out'] and len(b[h])==300
    return b
def replay(engine):
    b=boards()
    for h in r.ARMS:
        if (out/'read'/dsname/h/'done.json').exists():continue
        with R.route(engine,h):F.replay(h,dsname,b,engine)
def proof():
    return dict(plan=sha(out/'plan.json'),stack=sha(out/'stack.json'),predictions=sha(out/'decisions.gz'),
                batches=digest(sorted((str(p.relative_to(out)),sha(p)) for p in out.glob('*/*/*/*.gz'))),
                base=sha(src/'sealed.json'),source_metrics=sha(src/(dsname+'.json')))
def seal():
    from verify_runs import tokenizer_setup
    F.runtime.prompt_ids=F.render
    tok,stops=tokenizer_setup()
    assert read(out/'stack.json')==read(src/'stack.json') and r.probe(tok)==read(out/'stack.json')['template']
    b={BASE:baseline()}
    rows=[]
    for h in r.TRAINED:
        b[h]=R.live(h,dsname,tok=(tok,stops))
        for i,x in enumerate(b[h]):
            n=len(x['last'])
            rows.append((dict(arm=h[:-3],item=i,seed=int(h[-1]),rule='live',k=0,cards=n,available=n),
                         dict(problem=x['id'],text=x['text'],prompt_tokens=x['prompt_tokens'],
                         completion_tokens=x['completion_tokens'],finish='length' if x['cut'] else 'stop')))
    for h in r.ARMS:rows.extend(F.replay(h,dsname,b,tok=(tok,stops)))
    assert len(rows)==59700
    ids=[q.id for q in R.items(dsname)]
    assert all(ids[v['item']]==x['problem'] for v,x in rows)
    p=out/'decisions.gz'
    if not p.exists():R.write(p,rows)
    assert digest(R.load(p))==digest(rows)
    commit(out/'sealed.json',proof())
    print('sealed',dsname,sha(out/'sealed.json'),flush=True)
def grade():
    import pyarrow.parquet as pq
    assert all((D/d/'target/sealed.json').exists() for d in R.SETS)
    assert read(out/'sealed.json')==proof()
    goldfile=(Path(__import__('os').environ['EWR_HUB'])/'datasets--hotpotqa--hotpot_qa/snapshots/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet') if dsname=='hotpot' else QA.parent.parent/'data/raw/2wiki/dev.parquet'
    assert sha(goldfile)==read(QA/'inputs'/dsname/'receipt.json')['source']
    key='id' if dsname=='hotpot' else '_id'
    answers={dsname+':'+x[key]:x['answer'] for x in pq.read_table(goldfile,columns=[key,'answer']).to_pylist()}
    sourcefile=src/(dsname+'.json')
    assert sha(sourcefile)==read(src/'receipt.json')['metrics'][dsname]
    original=read(sourcefile)
    baselines=[v for v in original['baselines'] if v['rule']!='full']
    rows=[]
    for m,c in R.load(out/'decisions.gz'):
        k=c['problem']
        scores=r.grade(c,dict(id=k,answers=[answers[k]]))
        (baselines if m['arm']==BASE else rows).append(dict(**m,**scores))
    assert len(rows)==59400 and len(baselines)==1500
    commit(out/'metrics.json',dict(rows=rows,clusters=original['clusters'],baselines=baselines))
    commit(out/'receipt.json',dict(sha=sha(out/'metrics.json'),seal=sha(out/'sealed.json')))
    print('graded',dsname,sha(out/'metrics.json'),flush=True)
def main():
    if not __debug__:raise RuntimeError()
    mode,ds=sys.argv[1:]
    configure(ds)
    preflight()
    if mode=='check':return
    R.guard()
    if mode not in ('live','read'):assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if mode=='bind':bind()
    train_inventory()
    if mode=='bind':return
    if mode=='live':R.gpu('live',live)
    elif mode=='read':R.gpu('read',replay)
    elif mode=='seal':seal()
    elif mode=='grade':grade()
    else:raise ValueError(mode)
if __name__=='__main__':main()
