"""Exploratory four-arm readout. cwd = existing frozen relay, script in a new study.
One process per job. Only the score phase may open evaluation labels.
"""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
import os
import shutil
import sys
import tempfile

from inventory46 import (ARMS, HEADS, D, SEEDS, base_inventory, check, checkpoint, checkpoint_digest,
                         digest, head_id, r, read, sha)
from clean_io import commit, lines

OUT = Path(os.environ.get('EWR46_REPLAY_OUT', D/'out'))
PLAN, STACK, GEN, SEAL, MET, RECEIPT = [OUT/(name+'.json') for name in
                                      ('plan','stack','generated','sealed','metrics','receipt')]
BATCH = 64
PRIOR_METRICS = 'e54a0006fd61308953f4bb82dc0dc80deac84197b325df532200d2cbe37b8c3a'
PRIOR_SCHEDULE = '36c87ee2bd8a0b84c105df774b561fb5cdb6a2bdf93f44023794f81c429b3c23'


def guard():
    check(not any((folder/'STOP').exists() for folder in (D,D.parent)), 'stop requested')
    check(shutil.disk_usage(D).free > 40400000000, 'persistent disk reserve')
    check(shutil.disk_usage(OUT).free > 2*1024**3, 'output volume reserve')


def prepare():
    items, episodes, boards, checkpoints, provenance, shared, base = base_inventory()
    bank = {head:{} for head in HEADS}
    bank['base'] = base
    slots = [(meta, 'base', key, ix) for meta,key,ix in shared]
    for i,q in enumerate(items):
        source = boards['base'][i][1]
        for arm in ARMS:
            for seed in SEEDS:
                head = head_id(arm, seed)
                first, final = boards[head][i]
                for rule,b in (('head',source), ('own',final), ('firstwave',first)):
                    req = r.make_request(q, episodes[i], b, head)
                    check(req.adapter is True, 'unrouted trained request')
                    key = digest(asdict(req))
                    check(bank[head].setdefault(key,req) == req, 'ambiguous adapted key')
                    if rule == 'own':
                        neutral = replace(req, adapter=False)
                        check(base[digest(asdict(neutral))] == neutral, 'crossed prompt changed')
                    meta = dict(arm=arm, seed=seed, item=i, rule=rule, k=0, cards=len(b),
                                available=len(source if rule=='head' else final))
                    slots.append((meta, head, key, list(range(len(b)))))
    check(len(slots)==75600 and len(HEADS)==13, 'incomplete design')
    schedule = {h:sorted(bank[h]) for h in HEADS}
    plan = dict(provenance,
                scripts={k:sha(D/k) for k in ('inventory46.py','select46.py','replay.py')},
                checkpoints=checkpoints, heads=list(HEADS), batch_size=BATCH,
                base_slots=digest(shared), base_schedule=digest(schedule['base']),
                slots=digest(slots), schedule=digest(schedule), rows=len(slots),
                distinct={h:len(keys) for h,keys in schedule.items()})
    if PLAN.exists():
        check(plan == read(PLAN), 'frozen plan mismatch')
    else:
        check(sys.argv[1] == 'check', 'run check before any inference')
        commit(PLAN,plan)
    print('design',digest(plan),plan['rows'],sum(plan['distinct'].values()),plan['visible'],
          'base',plan['base_slots'],plan['base_schedule'],flush=True)
    return plan, slots, bank, schedule


def batches(bank,schedule):
    idx = 0
    for head in HEADS:
        for start in range(0,len(schedule[head]),BATCH):
            idx += 1
            keys = schedule[head][start:start+BATCH]
            requests = [bank[head][k] for k in keys]
            block = (idx,'read',head,start,requests)
            yield OUT/'batches'/f'{idx:05d}.json',block,keys


def validate(record, pid, block, export, tok=None, stops=()):
    idx,name,head,start,requests = block
    check((record['plan_id'], record['index'], record['cell'], record['head'],record['start'])
          == (pid,idx,name,head,start), 'batch allocation mismatch')
    check(record['adapter_id'] == HEADS.index(head) and record['export_sha256'] == export,
          'wrong answerer')
    rows = record['rows']
    check(len(rows)==len(requests) and digest(rows)==record['sha256'], 'corrupt batch')
    fields = {'problem','action','seed','cap','thinking','adapter','temperature','prompt_tokens',
              'cached_prompt_tokens','completion_tokens','finish','prompt_sha256','completion_sha256',
              'completion_ids','text'}
    for req,c in zip(requests,rows,strict=True):
        check(set(c)==fields and all(c[k]==getattr(req,k) for k in
              ('problem','action','seed','cap','thinking','adapter','temperature')),
              'request metadata mismatch')
        ids = c['completion_ids']
        check(c['finish'] in ('length','stop') and 0<len(ids)==c['completion_tokens']<=16 and
              all(type(x) is int and x>=0 for x in ids) and digest(ids)==c['completion_sha256'] and
              0<c['prompt_tokens']<=40960-16 and 0<=c['cached_prompt_tokens']<=c['prompt_tokens']
              and isinstance(c['text'],str), 'response mismatch')
        if tok is not None:
            from swarm.runtime import prompt_ids
            prompt = list(prompt_ids(tok,req.text,False,system=req.system))
            check(len(prompt)==c['prompt_tokens'] and digest(prompt)==c['prompt_sha256'], 'prompt mismatch')
            shown = ids[:-1] if ids[-1] in stops else ids
            check(tok.decode(shown,skip_special_tokens=False)==c['text'], 'text mismatch')
    return rows


def audit(plan,bank,schedule,tok=None,stops=()):
    guard()
    pid = digest(plan)
    check(read(PLAN)==plan, 'plan drift')
    hashes, lookup = [], {}
    for path,block,part in batches(bank,schedule):
        head = block[2]
        rows = validate(read(path),pid,block,plan['source_exports'][head],tok,stops)
        for key,row in zip(part,rows,strict=True):
            check((head,key) not in lookup, 'duplicate batch key')
            lookup[head,key] = row
        hashes.append(sha(path))
    check(len(list((OUT/'batches').glob('*.json')))==len(hashes)
          and len(lookup)==sum(plan['distinct'].values()),'batch coverage')
    manifest = dict(plan_id=pid,plan=sha(PLAN),stack=sha(STACK),batches=digest(hashes),
                    count=len(lookup),n_batches=len(hashes))
    return manifest,lookup


@contextmanager
def route(engine,head,plan):
    from swarm.ours_a12 import select_adapter
    from swarm.ours_a42 import qwen_serving_adapter
    check(engine.lora is None, 'stale adapter')
    if head == 'base':
        check(engine.reset_cache(), 'base cache reset failed')
        yield None
        return
    step = HEADS.index(head)
    with tempfile.TemporaryDirectory(prefix='posted46-'+head+'-') as tmp:
        stage = Path(tmp)
        for name in ('adapter_config.json','adapter_model.safetensors'):
            shutil.copyfile(checkpoint(head)/name, stage/name)
        frozen = plan['checkpoints'][head]
        check(checkpoint_digest(stage)==frozen, 'checkpoint changed during copy')
        exported = qwen_serving_adapter(stage)
        weights = plan['source_exports'][head]
        check(checkpoint_digest(exported)=={**frozen,'adapter_model.safetensors':weights},
              'serving adapter mismatch')
        select_adapter(engine,exported,step)
        try:
            check(engine.lora.lora_int_id==step and engine.lora.lora_path==str(exported),
                  'adapter selection failed')
            yield weights
        finally:
            select_adapter(engine,None,step)


def gpu(plan,bank,schedule):
    from swarm.ours_a12 import resident_engine
    from itertools import groupby
    guard()
    check(not any(p.exists() for p in (SEAL,MET,RECEIPT)), 'sealed results already exist')
    if GEN.exists():
        check(read(GEN)==audit(plan,bank,schedule)[0], 'unexpected completed results')
        print('already generated',sha(GEN),flush=True)
        return
    pid = digest(plan)
    engine = resident_engine(r.BASE,async_scheduling=False,max_num_seqs=64,
                             logits_processors=['swarm.ours_a16_logits:FirstTokenProcessor'])
    try:
        commit(STACK,dict(stack=engine.stack,template=r.probe(engine.tokenizer)))
        for head,group in groupby(batches(bank,schedule),key=lambda x:x[1][2]):
            blocks = list(group)
            if all(p.exists() for p,_,_ in blocks):
                for p,block,_ in blocks:
                    validate(read(p),pid,block,plan['source_exports'][head])
                continue
            with route(engine,head,plan) as export:
                for p,block,keys in blocks:
                    guard()
                    n,cell,h,start,requests = block
                    check(h==head and ((engine.lora is None and h=='base') or
                          (engine.lora is not None and engine.lora.lora_int_id==HEADS.index(h))),
                          'adapter changed')
                    if p.exists():
                        validate(read(p),pid,block,export)
                    else:
                        generated = engine.generate(requests)
                        rows = [r.record(req,c) for req,c in zip(requests,generated,strict=True)]
                        blob = dict(plan_id=pid,index=n,cell=cell,head=h,start=start,rows=rows,
                                    sha256=digest(rows),adapter_id=HEADS.index(h),export_sha256=export)
                        validate(blob,pid,block,export)
                        commit(p,blob)
                    if not start or n%25==0 or start+len(keys)==len(bank[h]):
                        print('saved',h,start+len(keys),'/',len(bank[h]),flush=True)
    finally:
        engine.close()
    commit(GEN,audit(plan,bank,schedule)[0])
    print('generated',sha(GEN),flush=True)


def seal_value(plan):
    return dict(generated=sha(GEN),verified=sum(plan['distinct'].values()),slots=plan['rows'],
                labels_opened=False)


def seal(plan,bank,schedule):
    from verify_runs import tokenizer_setup
    check(not MET.exists() and not RECEIPT.exists(), 'scores already present')
    tok,stops = tokenizer_setup()
    stack = read(STACK)
    required = dict(model_revision=r.REV,tokenizer_revision=r.REV,stop_token_ids=stops,seed=20261126,
                    dtype='bfloat16',enable_lora=True,enable_prefix_caching=True,
                    max_model_len=40960,batch_invariant=False,async_scheduling=False)
    check(required.items()<=stack['stack'].items() and r.probe(tok)==stack['template'], 'stack mismatch')
    check(read(GEN)==audit(plan,bank,schedule,tok,stops)[0], 'incomplete generation')
    commit(SEAL,seal_value(plan))
    print('sealed',sha(SEAL),flush=True)


def historical_controls(rows):
    """Never use historical outputs for the new paired comparisons."""
    root = r.OLD.parent/'replay34/out'
    check(sha(root/'metrics.json') == PRIOR_METRICS, 'historical replay inventory mismatch')
    check(read(root/'plan.json')['schedule']==PRIOR_SCHEDULE, 'historical schedule mismatch')
    old = read(root/'metrics.json')
    check(old['clusters']==read(D/'clusters.json'), 'historical ordering drift')
    key = lambda x: tuple(x[k] for k in ('arm','seed','item','rule','k'))
    prior = {key(x):x for x in old['rows']}
    check(len(prior)==48600, 'partial historical coverage')
    report = {}
    for a in ARMS[:-1]:
        for rule in ('full','empty','matched'):
            pairs = [(x,prior[key(x)]) for x in rows if x['arm']==a and
                      (x['k']>0 if rule=='matched' else x['rule']==rule)]
            check(len(pairs)==(14400 if rule=='matched' else 900), 'paired control missing')
            check(all(x['available']==y['available'] and x['cards']<=y['cards'] for x,y in pairs),
                  'non-nested historical card counts')
            same = [(x,y) for x,y in pairs if x['cards']==y['cards']]
            check(all(x['prompt_tokens']==y['prompt_tokens'] for x,y in same), 'anchor token mismatch')
            report[a+'_'+rule] = dict(total=len(pairs),unchanged_count=len(same),
                old_correct=sum(y['em'] for x,y in pairs),new_correct=sum(x['em'] for x,y in pairs),
                differences_at_same_count={k:sum(x[k]!=y[k] for x,y in same)
                    for k in ('em','f1','cut','parsable','completion_tokens')})
    return report


def score(plan,slots,bank,schedule):
    check(read(SEAL)==seal_value(plan),'missing or changed seal')
    manifest,lookup = audit(plan,bank,schedule)
    check(manifest==read(GEN), 'sealed inventory changed')
    label = r.OLD/'plan/clean/held.labels.jsonl'
    check(sha(label)==r.LABEL_SHA, 'label digest mismatch')
    gold = list(lines(label))
    check(len(gold)==300 and [g['id'] for g in gold]==read(r.SPLIT)['held'], 'label order drift')
    grades,rows = {},[]
    for meta,head,key,_ in slots:
        g = gold[meta['item']]
        pair = (head,key)
        check(lookup[pair]['problem']==g['id'], 'label mismatch')
        if pair not in grades:
            grades[pair] = r.grade(lookup[pair],g)
        rows.append(dict(meta,**grades[pair]))
    check(len(grades)==len(lookup) and sha(label)==r.LABEL_SHA, 'incomplete score')
    controls = historical_controls(rows)
    check(audit(plan,bank,schedule)[0]==manifest and read(SEAL)==seal_value(plan)
          and read(GEN)==manifest, 'input drift during scoring')
    commit(MET,dict(rows=rows,clusters=read(D/'clusters.json')))
    commit(RECEIPT,dict(design=plan,manifest=manifest,seal=sha(SEAL),metrics=sha(MET),
                        controls_vs_replay34=controls,prior_metrics=PRIOR_METRICS,
                        prompt_total=sum(x['prompt_tokens'] for x in lookup.values()),
                        completion_total=sum(x['completion_tokens'] for x in lookup.values()),
                        cuts=sum(x['finish']=='length' for x in lookup.values())))
    print('scored',len(rows),sha(MET),flush=True)


def main():
    import argparse
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('check','gpu','seal','score'))
    phase = parser.parse_args().phase
    if phase!='gpu':
        check(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU phase needs CUDA_VISIBLE_DEVICES empty')
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        plan, slots, bank, schedule = prepare()
        if phase=='gpu':
            gpu(plan,bank,schedule)
        elif phase=='seal':
            seal(plan,bank,schedule)
        elif phase=='score':
            score(plan,slots,bank,schedule)


if __name__=='__main__':
    main()
