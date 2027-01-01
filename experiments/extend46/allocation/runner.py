"""Exploratory zero-shot information relay. No optimizer or training."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import task as t
import relay46 as relay

D = Path(__file__).resolve().parent
BASE = "qwen35_9b"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SEED = 20261126
CAP = 8
BATCH = 64
LABEL = "exploratory, previously inspected synthetic blocks"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    p.parent.mkdir(exist_ok=True,parents=True)
    content = (json.dumps(value,sort_keys=True,ensure_ascii=True,indent=2,allow_nan=False)+"\n").encode()
    if p.exists():
        t.check(p.read_bytes()==content, "refusing to overwrite "+p.name)
        return
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    if os.name=="nt":
        os.rename(f.name,p)
    else:
        try:
            os.link(f.name,p)
        finally:
            os.unlink(f.name)


def guard(out):
    t.check(not any((p/"STOP").exists() for p in (D,D.parent,out)), "requested stop")


def sources():
    return {name:sha(D/name) for name in ("task.py","relay46.py","runner.py")}


def encoding(split):
    worlds = [w for block in t.generate()[split] for w in block]
    worlds.sort(key=lambda w:t.stable((split,w.stock,w.route,w.ledgers)))
    return [{"stock":w.stock, **{key:t.private_inputs(w,s) for s,key in enumerate(t.SIDES)}}
            for w in worlds],relay.strata(worlds)


def decode(items):
    def parse(item):
        def slot(side):
            rows = item[side]["router"]["records"]
            return next(r["slot"] for r in rows if r["order"]=="current")
        return t.World(tuple(item["stock"]),tuple(slot(s) for s in t.SIDES),
                       tuple(tuple(map(tuple,item[s]["ledger"]["values"])) for s in t.SIDES))
    return [parse(item) for item in items]


def plan(views, split, policy, bounds):
    t.check(sorted(policy)==sorted(relay.ROLES) and set(policy.values()) <= {"rule","model"},
            "bad policy")
    model = "model" in policy.values()
    return dict(label=LABEL, sources=sources(), split=split, n=len(views),
                views_sha=digest(views), structural_bounds=bounds, policy=policy,
                base=BASE if model else None, revision=REV if model else None,
                seed=SEED, cap=CAP, batch=BATCH, temperature=0.0, adapters=False)


def prepare(out,split,policy):
    data,bounds = encoding(split)
    out.mkdir(exist_ok=False,parents=True)
    write(out/"views.json",data)
    write(out/"plan.json",plan(data,split,policy,bounds))


def load(out, regenerate=False):
    guard(out)
    cfg = read(out/"plan.json")
    views = read(out/"views.json")
    t.check(cfg==plan(views,cfg["split"],cfg["policy"],cfg["structural_bounds"]), "plan drift")
    if regenerate:
        data,bounds = encoding(cfg["split"])
        t.check(digest(data)==cfg["views_sha"] and bounds==cfg["structural_bounds"], "task drift")
    worlds = decode(views)
    return cfg,worlds


def check(out,cfg,worlds):
    up = relay.upstream(worlds)
    rules = {k:q.rule for role in up.values() for k,q in role.items()}
    prompts = relay.downstream(worlds,rules)
    info = dict(plan=sha(out/"plan.json"),worlds=len(worlds),blocks=len(worlds)//16,
                role_queries={k:len(b) for k,b in up.items()},
                answerer_queries_under_rule_upstream=len(prompts),
                policy=cfg["policy"],label=LABEL)
    write(out/"checked.json",info)
    print(json.dumps(info),flush=True)


def runtime():
    sys.path.insert(0,str(Path.cwd()))
    from relay import readout as r
    from swarm.runtime import MODEL_CATALOG, SEED as fixed_seed
    t.check(__debug__ and fixed_seed==SEED and MODEL_CATALOG[BASE]["revision"]==r.REV==REV
            and r.BASE==BASE, "unrecognized model")
    return r


def request(q):
    from swarm.engine import Request
    # These metadata are outside the chat messages. No world or prompt identifier is passed.
    return Request(problem="relay",episode="relay",action=q.role,text=q.text,seed=SEED,
                   cap=CAP,thinking=False,adapter=False,system=relay.SYSTEM,temperature=0.0)


def validate(q,c,tok=None,stops=()):
    from clean_io import digest
    fields = set("problem action seed cap thinking adapter temperature prompt_tokens cached_prompt_tokens "
                 "completion_tokens finish prompt_sha256 completion_sha256 completion_ids text".split())
    req = request(q)
    t.check(set(c)==fields and all(c[k]==getattr(req,k) for k in
            ("problem","action","seed","cap","thinking","adapter","temperature")),"metadata drift")
    ids = c["completion_ids"]
    t.check(c["finish"] in ("stop","length") and 0<len(ids)==c["completion_tokens"]<=CAP and
            all(type(i) is int and i>=0 for i in ids) and digest(ids)==c["completion_sha256"] and
            0<c["prompt_tokens"]<=40960-CAP and isinstance(c["text"],str) and
            0<=c["cached_prompt_tokens"]<=c["prompt_tokens"], "generation mismatch")
    if tok is not None:
        from swarm.runtime import prompt_ids
        tokens = list(prompt_ids(tok,req.text,False,system=req.system))
        shown = ids[:-1] if ids[-1] in stops else ids
        t.check(len(tokens)==c["prompt_tokens"] and digest(tokens)==c["prompt_sha256"] and
                tok.decode(shown,skip_special_tokens=False)==c["text"], "token verification failed")


def run(out,cfg,worlds,r=None,engine=None,tok=None,stops=()):
    guard(out)
    pred, summaries, paths = {},{},{}
    up = relay.upstream(worlds)
    for role in relay.ROLES:
        bank = up[role] if role in up else relay.downstream(worlds,pred)
        keys = sorted(bank)
        counts = Counter()
        if cfg["policy"][role]=="rule":
            pred.update({k:q.rule for k,q in bank.items()})
        else:
            for i in range(0,len(keys),BATCH):
                guard(out)
                path = out/"batches"/f"{role}_{i:06d}.json"
                names = keys[i:i+BATCH]
                meta = dict(plan=sha(out/"plan.json"),role=role,start=i,keys=names)
                if not path.exists():
                    t.check(engine is not None and engine.lora is None,"missing batch or unexpected adapter")
                    req = [request(bank[k]) for k in names]
                    rows = [r.record(x,c) for x,c in zip(req,engine.generate(req),strict=True)]
                    for k,c in zip(names,rows,strict=True):
                        validate(bank[k],c)
                    write(path, dict(meta,rows=rows,hash=digest(rows)))
                data = read(path)
                rows = data.pop("rows")
                t.check(data==dict(meta,hash=digest(rows)), "batch drift")
                for k,c in zip(names,rows,strict=True):
                    validate(bank[k],c,tok,stops)
                    counts.update({"length":int(c["finish"]=="length"),"input":c["prompt_tokens"],
                                   "output":len(c["completion_ids"])})
                    pred[k] = c["text"]
                paths[path.name] = sha(path)
                if engine is not None:
                    print(role,min(i+BATCH,len(keys)),len(keys),flush=True)
        counts.update({"unique":len(bank),"malformed":sum(q.read(pred) is None for q in bank.values())})
        summaries[role] = dict(counts)
    t.check(sorted(paths)==sorted(p.name for p in (out/"batches").glob("*.json")), "unexpected batches")
    return pred,dict(plan=sha(out/"plan.json"),stack=sha(out/"stack.json"),files=paths,
                     queries=summaries,checked=sha(out/"checked.json"))

def gpu(out,cfg,worlds):
    t.check(not any((out/f).exists() for f in ("sealed.json","summary.json")), "already sealed")
    r = runtime() if cfg["base"] else None
    if (out/"generated.json").exists():
        t.check(run(out,cfg,worlds,r)[1]==read(out/"generated.json"),"completed data drift")
        return
    engine = None
    try:
        if r:
            from swarm.ours_a12 import resident_engine
            engine = resident_engine(r.BASE,async_scheduling=False,max_num_seqs=64,
                                     logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
            write(out/"stack.json",dict(stack=engine.stack,template=r.probe(engine.tokenizer)))
        else:
            write(out/"stack.json",{"type":"rule-only CPU self-test"})
        _,info = run(out,cfg,worlds,r,engine)
    finally:
        if engine is not None:
            engine.close()
    write(out/"generated.json",info)
    print("generated",info["queries"],flush=True)


def seal_receipt(out):
    return dict(plan=sha(out/"plan.json"),generated=sha(out/"generated.json"),label=LABEL)


def seal(out,cfg,worlds):
    r = runtime() if cfg["base"] else None
    tok,stops = None,()
    stack = read(out/"stack.json")
    if r:
        from verify_runs import tokenizer_setup
        tok,stops = tokenizer_setup()
        required = dict(model_revision=r.REV,tokenizer_revision=r.REV,stop_token_ids=stops,seed=SEED,
                        dtype="bfloat16",enable_lora=True,enable_prefix_caching=True,
                        max_model_len=40960,batch_invariant=False,async_scheduling=False)
        t.check(required.items()<=stack["stack"].items() and stack["template"]==r.probe(tok),"stack drift")
    else:
        t.check(stack=={"type":"rule-only CPU self-test"},"stack drift")
    t.check(run(out,cfg,worlds,r,tok=tok,stops=stops)[1]==read(out/"generated.json"),"incomplete data")
    write(out/"sealed.json",seal_receipt(out))
    print("sealed",sha(out/"sealed.json"),flush=True)


def score(out,cfg,worlds):
    t.check(seal_receipt(out)==read(out/"sealed.json"),"seal mismatch")
    r = runtime() if cfg["base"] else None
    predictions,info = run(out,cfg,worlds,r)
    t.check(read(out/"generated.json")==info,"generation drift")
    result = relay.summarize(worlds,predictions)
    result.update(policy=cfg["policy"],label=LABEL,base=cfg["base"],revision=cfg["revision"],
                  split=cfg["split"], queries=info["queries"], source_hashes=cfg["sources"])
    write(out/"summary.json",result)
    write(out/"receipt.json",dict(seal=sha(out/"sealed.json"),summary=sha(out/"summary.json")))
    print("scored",sha(out/"summary.json"),flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for op in ("prepare","check","gpu","seal","score"):
        cmd = sub.add_parser(op)
        cmd.add_argument("out",type=Path)
        if op=="prepare":
            cmd.add_argument("--split",choices=("dev","held"),default="held")
            for role in relay.ROLES:
                cmd.add_argument("--"+role,choices=("model","rule"),default="model")
    a = parser.parse_args(argv)
    out = a.out.resolve()
    if a.command=="prepare":
        prepare(out,a.split,{k:getattr(a,k) for k in relay.ROLES})
        print("prepared",sha(out/"plan.json"),flush=True)
        return
    cfg,worlds = load(out,regenerate=a.command in ("check","score"))
    if a.command!="check":
        t.check(read(out/"checked.json")["plan"]==sha(out/"plan.json"),"run check first")
    {"check":check,"gpu":gpu,"seal":seal,"score":score}[a.command](out,cfg,worlds)


if __name__=="__main__":
    main()

