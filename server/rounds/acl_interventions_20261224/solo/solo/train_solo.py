"""Independent all-evidence direct-answer RLOO control. Invoke from the NEW study root."""
from pathlib import Path
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import argparse
import os
import stat
import sys
from time import monotonic

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT/"eval"), str(ROOT/"code")]
import run_eval as ev
from clean_io import check, commit, digest, read, sha, checkpoint_digest
from swarm import clean_train as t
from swarm.engine import Engine
from swarm.tasks import stable_seed

SPLIT = ROOT/"plan/clean/split.json"
SPLIT_SHA = "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
TRAIN_SHA = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
INITIAL = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
SEEDS = (1,2,3)
CAP = 512

def safe(p):
    check(p.is_absolute() and p.resolve()==p and ROOT in p.parents and
          not any(a.is_symlink() for a in (p,*p.parents) if a!=ROOT), "unsafe output path")
    return p

def paths(seed):
    check(seed in SEEDS, "seed index")
    return tuple(safe(ROOT/k/"solo_train"/f"RLOO-s{seed}") for k in ("results","adapters"))

@contextmanager
def lock(folder):
    import fcntl
    safe(folder).mkdir(mode=0o700,parents=True,exist_ok=True)
    with safe(folder/"run.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def sanitize_tree(folder):
    safe(folder)
    if folder.exists():
        for path in folder.rglob("*"):
            s=path.lstat()
            check(stat.S_ISDIR(s.st_mode) or (stat.S_ISREG(s.st_mode) and s.st_nlink==1),
                  "links or special files in experiment outputs")

def retire(seed,done):
    """Delete only superseded tensor/optimizer files under this fit, via no-follow directory fds."""
    check(1<=done<=8 and seed in SEEDS, "bad retirement request")
    if done==1:
        return
    folder,ck=paths(seed)
    current=read(safe(folder/f"update_{done}"/"summary.json"))
    check(current["step"]==done and current["seed_index"]==seed and current["arm"]=="RLOO","wrong fit")
    t.verify_checkpoint(ck,current)
    flags=os.O_DIRECTORY|os.O_NOFOLLOW|os.O_RDONLY
    for step in range(1,done):
        for name in ("optimizer.pt","adapter_model.safetensors","vllm/adapter_model.safetensors"):
            target=ck/f"update_{step}"/name
            parts=target.relative_to(ROOT).parts
            fd=os.open(ROOT,flags)
            try:
                for part in parts[:-1]:
                    nxt=os.open(part,flags,dir_fd=fd)
                    os.close(fd)
                    fd=nxt
                try:
                    st=os.stat(parts[-1],dir_fd=fd,follow_symlinks=False)
                except FileNotFoundError:
                    continue
                check(stat.S_ISREG(st.st_mode) and st.st_nlink==1,"refusing linked or special file")
                os.unlink(parts[-1],dir_fd=fd)
            finally:
                os.close(fd)

def inputs(seed):
    check(ROOT==t.ROOT and seed in SEEDS and __debug__, "new root, seed, or assertions")
    check(sha(SPLIT)==SPLIT_SHA and sha(t.RAW)==TRAIN_SHA,"unexpected data")
    config,items=t.inputs("RLOO",seed,SPLIT)
    for k in ("initial_board","allocation","width","reader_cap","answerer_cap"):
        config.pop(k)
    config.update(schema="solo-rloo-1",mode="direct",cap=CAP,thinking=False,
                  allocation="all evidence",reward="alias EM minus other three mean",
                  optimizer_divisor=64,train_sha256=sha(__file__),
                  reference_sha256=sha(ev.__file__),io_sha256=sha(ROOT/"eval/clean_io.py"))
    check(config["updates"]==8 and config["optimizer_steps_per_update"]==8 and
          config["questions_per_update"]==16 and config["rollouts_per_question"]==4 and
          config["lr"]==2e-5 and config["temperature"]==0.7 and config["padding"]=="right",
          "training schedule drift")
    return config,items

def queries(item,step,offset):
    visible=ev.Visible(item.id,item.question,item.evidence)
    q=ev.reference(visible,"direct",CAP)
    check(not q.thinking and q.adapter and q.input_ids is None, "unexpected direct request")
    return [replace(q,episode=f"RLOO:train:{step}:{item.id}:{i}",
                    seed=stable_seed(t.SEED,"solo-train",step,item.id,i)+offset)
            for i in range(4)]

def validate(group,item,step,offset,tokenizer=None,stops=()):
    reqs=queries(item,step,offset)
    check(len(group)==len({q.seed for q in reqs})==4,"rollout inventory")
    ids=Engine.input_ids(SimpleNamespace(tokenizer=tokenizer),reqs[0]) if tokenizer else None
    for i,(row,q) in enumerate(zip(group,reqs,strict=True)):
        c=row["call"]
        check(row["problem"]==c["problem"]==item.id and row["replicate"]==i and
              c["episode"]==q.episode and c["action"]==q.action and c["seed"]==q.seed and
              c["cap"]==CAP and c["temperature"]==.7 and not c["thinking"] and
              c["adapter"]==(step>1) and c["finish"] in ("length","stop"),"request changed")
        tokens=c["completion_ids"]
        check(0<len(tokens)==c["completion_tokens"]<=CAP and
              len(c["prompt_ids"])==c["prompt_tokens"] and c["prompt_ids"]==group[0]["call"]["prompt_ids"]
              and (c["finish"]!="length" or len(tokens)==CAP),"token accounting")
        if tokenizer:
            visible=tokens[:-1] if tokens[-1] in stops else tokens
            check(ids==c["prompt_ids"] and tokenizer.decode(visible,skip_special_tokens=False)==c["text"],
                  "prompt or decoding changed")
        answer=ev.parse_single(c)
        check(answer==row["answer"] and (row["em"],row["f1"])==t.score_problem(answer,item),
              "training reward drift")

def collect(engine,items,folder,config,step):
    rows=[]
    costs=[]
    offset=config["seed_offset"]
    fingerprint=digest(config)
    for index,item in enumerate(items.values()):
        path=safe(folder/"batches"/f"{index:02}.json")
        if not path.exists():
            start=monotonic()
            calls=engine.generate(queries(item,step,offset))
            elapsed=monotonic()-start
            group=[]
            for i,c in enumerate(calls):
                call={k:v for k,v in c.items() if k!="inference_stack"}
                answer=ev.parse_single(call)
                em,f1=t.score_problem(answer,item)
                group.append(dict(call=call,problem=item.id,replicate=i,answer=answer,em=em,f1=f1))
            validate(group,item,step,offset,engine.tokenizer,engine.stops)
            commit(path,dict(rows=group,sha256=digest(group),config=fingerprint,step=step,
                             stack=digest(engine.stack),seconds=elapsed))
        block=read(path)
        check(block["config"]==fingerprint and block["step"]==step and
              block["stack"]==digest(engine.stack) and block["sha256"]==digest(block["rows"]),
              "resume drift")
        validate(block["rows"],item,step,offset,engine.tokenizer,engine.stops)
        rows.extend(block["rows"])
        costs.append(block["seconds"])
    check(len(rows)==len({x["call"]["seed"] for x in rows})==64,"duplicate sampling seed")
    cost={k:sum(r["call"][k] for r in rows)
          for k in ("prompt_tokens","completion_tokens","cached_prompt_tokens")}
    cost["gpu_seconds"]=sum(costs)
    commit(safe(folder/"rollout.json"),dict(rows=rows,stack=engine.stack,cost=cost))
    return rows,cost

def objective(rows):
    check(len(rows)==64 and len({x["problem"] for x in rows})==16,"expected 16 groups")
    by_task=defaultdict(list)
    outputs=[]
    for i in range(0,64,4):
        group=rows[i:i+4]
        check(len({row["problem"] for row in group})==1 and
              [row["replicate"] for row in group]==list(range(4)),"crossed group")
        total=sum(row["em"] for row in group)
        for row in group:
            check(row["em"] in (0,1),"nonbinary reward")
            weight=(4*row["em"]-total)/3
            by_task[row["problem"]].append((row["call"],weight))
            outputs.append(dict(problem=row["problem"],seed=row["call"]["seed"],advantage=weight))
    shards=t.a12.minibatches(rows,by_task)
    check(len(shards)==4 and all(len(keys)==4 for keys,_ in shards),"wrong minibatches")
    batch=t.a19.PolicyBatch([a for group in by_task.values() for a in group],64)
    return outputs,batch,shards

def parity(trainer,rows,folder):
    import torch
    from swarm.policy import completion_logprobs
    policy,_,_,pad=trainer
    samples=[(r["call"],None) for r in rows]
    groups=list(t.a12.training_replay_batches(t.BASE,samples))
    def size(a):
        return len(a[0]["prompt_ids"])+len(a[0]["completion_ids"])
    # Long evidence often makes every real microbatch a singleton.
    extra=not any(len({size(x) for x in g})>1 for g in groups)
    if extra:
        ordered=sorted(samples,key=size)
        second=next((x for x in ordered if size(x)>size(ordered[0])),None)
        check(second is not None, "no variable-length padding probe")
        groups.append([ordered[0],second])
    errors=[]
    with torch.no_grad():
        for group in groups:
            expected=torch.cat([completion_logprobs(policy,c["prompt_ids"],c["completion_ids"],c["temperature"])
                                for c,_ in group])
            logp,valid=t.a12.replay(policy,group,pad,"right")
            errors.append((logp[valid]-expected).abs().cpu())
    metrics=t.a12.distribution(torch.cat(errors).numpy())
    out=dict(right=metrics,limit=t.a12.PAD_LIMIT,extra_pair=extra,outputs=64,
             passed=metrics["mean"]<=t.a12.PAD_LIMIT)
    commit(safe(folder/"padding.json"),out)
    check(out["passed"],"right-padding parity")

def export_verified(ck):
    from safetensors import safe_open
    import torch
    export=t.a19.qwen_serving_adapter(ck)
    check(sha(ck/"adapter_config.json")==sha(export/"adapter_config.json"),"bad export config")
    with safe_open(ck/"adapter_model.safetensors",framework="pt",device="cpu") as src, \
            safe_open(export/"adapter_model.safetensors",framework="pt",device="cpu") as dest:
        mapping={k:k.replace("model.model.layers.","model.model.language_model.layers.") for k in src.keys()}
        check(len(mapping)==256 and set(mapping.values())==set(dest.keys()),"export name mismatch")
        for k,v in mapping.items():
            a,b=src.get_tensor(k),dest.get_tensor(v)
            check(a.dtype==b.dtype and a.shape==b.shape and
                  torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)),
                  "serving tensor drift")
    return checkpoint_digest(export)

def run_update(trainer,config,step,items,folder,ck,prior):
    import torch
    start=monotonic()
    seed=config["seed_index"]
    dest=safe(folder/f"update_{step}")
    target=safe(ck/f"update_{step}")
    before=t.trainer_signature(trainer,step-1)
    check(before==prior["after"] if prior else before["weights"]==INITIAL,"optimizer state mismatch")
    engine=t.a19.resident_engine(t.BASE,training=True,async_scheduling=False,logits_processors=[t.a19.PROCESSOR])
    try:
        if prior:
            previous=safe(ck/f"update_{step-1}"/"vllm")
            check(prior["export"]==checkpoint_digest(previous),"old export changed")
            t.a19.select_adapter(engine,previous,step-1)
        rows,cost=collect(engine,items,dest,config,step)
    finally:
        engine.close()
        del engine
        torch.cuda.empty_cache()
    if step==1:
        parity(trainer,rows,dest)
    outputs,batch,shards=objective(rows)
    commit(safe(dest/"advantages.json"),dict(outputs=outputs))
    old_bench=torch.backends.cudnn.benchmark
    old_det=torch.are_deterministic_algorithms_enabled()
    old_warn=torch.is_deterministic_algorithms_warn_only_enabled()
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    try:
        result=t.a24.train_policy(trainer,"right",batch,shards)
    finally:
        torch.use_deterministic_algorithms(old_det,warn_only=old_warn)
        torch.backends.cudnn.benchmark=old_bench
    t.check_steps(result["optimizer_steps"],list(items))
    after=t.trainer_signature(trainer,step)
    checkpoint=t.save_checkpoint(trainer,target,step)
    exported=export_verified(target)
    files=["rollout.json","advantages.json"]+(["padding.json"] if step==1 else [])
    files.extend(f"batches/{i:02}.json" for i in range(16))
    out=dict(arm="RLOO",seed_index=seed,step=step,config_digest=digest(config),
             questions=list(items),rollouts=64,before=before,after=after,checkpoint=checkpoint,
             export=exported,export_tensor_count=256,rollout_cost=cost,**result,
             files={k:sha(dest/k) for k in files},elapsed_this_attempt=monotonic()-start)
    t.verify_checkpoint(ck,out)
    commit(safe(dest/"summary.json"),out)
    print(dict(seed=seed,update=step,seconds=out["elapsed_this_attempt"],
               nonzero_actions=sum(bool(o["advantage"]) for o in outputs),
               zero_norm_steps=sum(d["gradient_norm"]==0 for d in result["optimizer_steps"])),flush=True)
    return out

def audit(config,items,folder,ck):
    from verify_runs import tokenizer_setup
    tokenizer,stops=tokenizer_setup()
    keys=list(items)
    prior=None
    seen=set()
    zero=0
    for step in range(1,9):
        dest=folder/f"update_{step}"
        rec=read(dest/"summary.json")
        order=t.stepslice(keys,step)
        check(rec["questions"]==order and rec["step"]==step and rec["seed_index"]==config["seed_index"]
              and rec["arm"]=="RLOO" and rec["export_tensor_count"]==256 and
              rec["after"]["steps"]==step*8 and rec["config_digest"]==digest(config),"training inventory")
        check(rec["before"]==prior if prior else rec["before"]["weights"]==INITIAL,"Adam discontinuity")
        prior=rec["after"]
        if step==1:
            parity_probe=read(dest/"padding.json")
            check(parity_probe["passed"] and parity_probe["right"]["mean"]<=t.a12.PAD_LIMIT,"padding")
        rollout=read(dest/"rollout.json")
        rows=rollout["rows"]
        for i,key in enumerate(order):
            block=read(dest/"batches"/f"{i:02}.json")
            group=rows[4*i:4*i+4]
            check(group==block["rows"] and digest(group)==block["sha256"] and
                  block["stack"]==digest(rollout["stack"]) and block["step"]==step and
                  block["config"]==digest(config),"batch binding")
            validate(group,items[key],step,config["seed_offset"],tokenizer,stops)
            seen.update(row["call"]["seed"] for row in group)
        outputs,_,shards=objective(rows)
        check(read(dest/"advantages.json")=={"outputs":outputs},"incorrect RLOO credit")
        t.check_steps(rec["optimizer_steps"],order)
        for (_,actions),detail in zip(shards*2,rec["optimizer_steps"],strict=True):
            check(detail["actions"]==len(actions) and all(
                detail[k+"_tokens"]==sum(len(c[k+"_ids"]) for c,_ in actions)
                for k in ("prompt","completion")),"optimizer accounting")
            zero+=int(detail["gradient_norm"]==0)
    check(len(seen)==512 and rec["export"]==checkpoint_digest(ck/"update_8/vllm"),"final audit")
    artifact=dict(config=digest(config),steps=64,rollouts=512,zero_gradient_steps=zero,
                  summaries=[sha(folder/f"update_{i}"/"summary.json") for i in range(1,9)],
                  checkpoint=rec["checkpoint"],export=rec["export"],retokenized=True)
    commit(safe(folder/"audit.json"),artifact)
    print("Audit passed",config["seed_index"],"zero norm steps",zero,flush=True)

def execute(args):
    os.umask(0o077)
    folder,ck=paths(args.seed)
    config,items=inputs(args.seed)
    check(args.seconds>0,"time budget")
    deadline=monotonic()+args.seconds
    sanitize_tree(folder)
    sanitize_tree(ck)
    with lock(folder):
        cfg=safe(folder/"config.json")
        if not cfg.exists():
            check(not ck.exists() and not (folder/"update_1").exists(),"untracked fit")
        else:
            check(read(cfg)==config,"changed fit configuration")
        if args.mode=="train":
            check(os.environ.get("PYTHONHASHSEED")=="0" and
                  os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","deterministic environment")
            commit(cfg,config)
        prior=t.completed(folder,ck,config,list(items))
        done=prior["step"] if prior else 0
        print(dict(seed=args.seed,completed=done,config=digest(config)),flush=True)
        if args.mode=="check":
            return
        if args.mode=="audit":
            check(done==8,"incomplete training")
            audit(config,items,folder,ck)
            return
        if done:
            retire(args.seed,done)
        if done>=args.max_updates:
            return
        trainer=t.a19.load_trainer(t.BASE,ck/f"update_{done}" if done else None)
        for step in range(done+1,args.max_updates+1):
            if step>done+1 and monotonic()+prior["elapsed_this_attempt"]+120>=deadline:
                print("Paused at update",step-1,flush=True)
                break
            check(not (ROOT/"STOP").exists(),"STOP requested")
            use={k:items[k] for k in t.stepslice(list(items),step)}
            prior=run_update(trainer,config,step,use,folder,ck,prior)
            retire(args.seed,step)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("check","train","audit"))
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--seconds",type=int,default=6200)
    p.add_argument("--max-updates",type=int,choices=range(1,9),default=8)
    execute(p.parse_args())

if __name__=="__main__":
    t.guarded(main)
