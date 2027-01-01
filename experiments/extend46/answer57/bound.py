"""One writer, training seed and blind dataset per sheet. No labels or scoring.
Build on CPU from relay54.preflight. Pin sheet + activation receipt externally
before starting a real run. Only run_live and replay use live identities.
"""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import re,sys,inspect
D=Path(__file__).resolve().parent
J=D.parent
sys.path[:0]=[str(D),str(J/'answer56'),str(J/'relay54')]
import design,budget,paired,identity54,cycle57
from engine53 import Grouped,check,digest
from paired import live,static

def source_hash():
    modules=[design,budget,paired,identity54,cycle57,live,static,sys.modules['engine53']]
    paths=[Path(__file__).resolve(),J/'relay52/branches.py',J/'relay53/fixed.py']
    for mod in modules:
        p=Path(mod.__file__).resolve()
        check(p.parent in {D,J/'answer56',J/'relay54',J/'relay53'} and p.stem==mod.__name__,'wrong module')
        paths.append(p)
    return digest({p.relative_to(J).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths})

def _pin(s):
    return type(s) is str and bool(re.fullmatch('[0-9a-f]{64}',s))

def sheet(profile,bundle,views,*,design_pin,seed,activation_pin,split_pin):
    """Give each question a unique blind stand-in for its cluster. Never pass support IDs."""
    check(_pin(activation_pin) and _pin(split_pin) and _pin(design_pin),'missing external receipt')
    check(type(seed) is int and seed in bundle['metadata']['seeds'],'unassigned seed')
    check(type(views) is dict and all(type(i) is int for i in views),'invalid blind index')
    check(all(type(v) is dict and set(v)=={'id','question','evidence'} for v in views.values()),'nonblind view')
    check(len(set(v['id'] for v in views.values()))==len(views),'repeated id')
    check(profile['mode'] in ('base','reader') and profile['train_answerer'] is False,'unexpected policy')
    if profile['mode']=='reader':
        check(profile['run'].endswith('-s'+str(seed)) and _pin(profile['adapter_sha256'])
              and _pin(profile['adapter']['receipt_sha256']),'wrong checkpoint or training seed')
    else:check(profile['run']=='base' and profile['adapter'] is None,'unexpected base adapter')
    index={}
    for p in ('natural','fixed'):
        groups=design.blocks(bundle,p,commitment_sha256=design_pin)
        check(all(r['question']==r['cluster'] for b in groups for r in b),'support-derived clusters forbidden')
        check(set(b[0]['question'] for b in groups)==set(views),'wrong roster')
        index[p]=[b for b in groups if b[0]['seed']==seed]
    check(index['natural'] and len(index['fixed'])==len(index['natural']) and
          all([r for r in n if r['wave']<4]==f for n,f in zip(index['natural'],index['fixed'],strict=True)),
          'changed common positions')
    commitment=dict(version=57,profile=digest(profile),design=design_pin,seed=seed,activation=activation_pin,
                    input_partition=split_pin,source=source_hash(),read_wave=5,
                    views=[[i,digest(views[i])] for i in sorted(views)],
                    blocks={k:list(map(digest,v)) for k,v in index.items()})
    return commitment,index

def _check(sheet,policy_pin,profile,view,plan,p,number):
    paired.validate(plan,p)
    check(_pin(policy_pin) and digest(sheet)==policy_pin and sheet['source']==source_hash()
          and sheet['version']==57 and sheet['read_wave']==5,'source drift')
    check(type(number) is int and 0<=number<len(sheet['blocks'][p])
          and sheet['blocks'][p][number]==digest(plan) and sheet['seed']==plan[0]['seed']
          and dict(sheet['views'])[plan[0]['question']]==digest(view),'changed view or schedule')
    check(sheet['profile']==digest(profile),'model or tokenizer differs')
    return dict(schema=1,mode=profile['mode'],protocol=p,caps=profile['caps'],stops=profile['tokenizer']['stops'],
                plan=digest(plan),view=digest(view),read_wave=5,policy_pin=policy_pin)

def _block(api,tokenizer,sheet,policy_pin,profile,view,plan,p,number,*,engine=None,old=None,seal=None):
    """Pure core also used by tests. Never accept its unauthenticated output for scoring."""
    meta=_check(sheet,policy_pin,profile,view,plan,p,number)
    if old is not None:
        check(engine is None and digest(old)==seal and old['meta']==meta,'wrong archive seal')
    else:check(seal is None and engine is not None,'missing engine')
    runner=Grouped(tokenizer,meta['stops'],meta['mode'],engine=engine,caps=meta['caps'],
                   saved=None if old is None else old['calls'])
    rows,proof=cycle57.cycle(api,runner,paired.bind(api,view),plan,p)
    arc=runner.finish()
    identity54.check_archive(profile,arc)
    blob=dict(meta=meta,records_sha256=digest(rows),calls=arc,proof=proof)
    if old is not None:check(old==blob and digest(blob)==seal,'replay mismatch')
    check(_check(sheet,policy_pin,profile,view,plan,p,number)==meta,'changed inputs')
    bill=budget.audit(plan,rows,blob,seal=digest(blob))
    return rows,blob,bill

def api_for(root):
    import swarm.ours_a13_relay as a13
    from swarm.tasks import TaskInput
    from swarm.ours_v4 import check_card
    for obj,filename in [(a13,'ours_a13_relay'),(TaskInput,'tasks'),(check_card,'ours_v4')]:
        check(Path(inspect.getfile(obj)).resolve()==Path(root).resolve()/f'code/swarm/{filename}.py',
              'unbound A13 import')
    return SimpleNamespace(**{**vars(a13),'TaskInput':TaskInput,'check_card':check_card})

def _base(record):
    check(record['scripted'] is False and record['inference_stack'],'simulation rejected')
    return {k:v for k,v in record.items() if k not in {'scripted','inference_stack'}}

def run_live(engine,settings,sheet,policy_pin,view,plan,p,number):
    """Use a qualified engine only. Scheduler independently authenticates activation_pin."""
    record=identity54.bind(engine,**settings)
    api=api_for(settings['root'])
    rows,blob,bill=_block(api,engine.tokenizer,sheet,policy_pin,_base(record),view,plan,p,number,engine=engine)
    check(record==identity54.bind(engine,**settings),'live policy drift')
    return rows,dict(identity=record,block=blob),bill

def replay(tokenizer,settings,sheet,policy_pin,view,plan,p,number,*,saved,seal):
    check(digest(saved)==seal and set(saved)=={'identity','block'},'unverified archive')
    record=identity54.verify(saved['identity'],tokenizer=tokenizer,**settings)
    api=api_for(settings['root'])
    rows,blob,bill=_block(api,tokenizer,sheet,policy_pin,_base(record),view,plan,p,number,
                          old=saved['block'],seal=digest(saved['block']))
    check(digest(dict(identity=record,block=blob))==seal,'wrong full replay')
    return rows,bill

def inventory(sheet,policy_pin,refs):
    """Require all ordered replay receipts for BOTH schedules before a label-side handoff."""
    check(digest(sheet)==policy_pin and set(refs)=={'natural','fixed'},'wrong inventory')
    seen=set()
    for p,blocks in sheet['blocks'].items():
        check(len(refs[p])==len(blocks),'missing blocks')
        for h,z in zip(blocks,refs[p],strict=True):
            check(set(z)=={'plan','policy','archive','rows'} and z['plan']==h and z['policy']==policy_pin
                  and _pin(z['archive']) and _pin(z['rows']) and z['archive'] not in seen,
                  'invalid block receipt')
            seen.add(z['archive'])
    return digest(refs)
