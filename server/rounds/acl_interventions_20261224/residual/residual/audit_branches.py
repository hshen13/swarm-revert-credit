"""Blinded matched-board sensitivity study. Use check, generate, seal, score in that order."""
import argparse
from dataclasses import asdict, replace
from itertools import islice
import os
from pathlib import Path
from random import Random
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

ROOT=Path.cwd()
OLD=ROOT.parent.parent/"clean_qa_20261221"
OUT=ROOT/"results/residual_audit"
SPLIT=ROOT/"plan/clean/split.json"
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"eval")]
from clean_io import check,commit,read,lines,digest,sha,checkpoint_digest,predictions
import run_eval as ev
from swarm.runtime import ROOT as CODE_ROOT, guarded
from swarm.engine import Engine
from swarm.ours_a12 import resident_engine,select_adapter
from swarm.ours_a13_relay import episode,is_answerer
from swarm.ours_a16 import PROCESSOR
from swarm.ours_a21 import cone
from swarm.ours_a21_response import final_board_request
from swarm.ours_a42 import qwen_serving_adapter
from swarm.ours_v3 import check_answer,compact
from swarm.ours_v4 import check_card,sentences
from swarm.scoring import score

SEEDS=(1,2,3)
OFFSETS=(0,1,2,3)
DRAW=20261224
N=600
BATCH=4
DUP=("duplicate_value","duplicate_pair","duplicate_reader_value")
SPLIT_SHA="e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
INPUT_SHA="5a98c1f8697471b27c44aafe99401bdaedcbef484997fa4ea7636b8cd00877ff"
LABEL_SHA="153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2"
CLUSTER_SHA="40b635b5473086c3d632dae9abd5006366bb9880f99b29e377a98b89b7d1e020"
# Original sealed manifests pin the pre-score predictions, plan and inference stack.
MANIFEST={
    1:"215c45f4a32e70963ba5f9e348144b1121610d4a09d08a47c2eadf1595cced33",
    2:"b9fc45c17b28ef99e85d7d2491a26efde9b8107b2a201bfedbd7dc8d66762efa",
    3:"420b8ca0930a4a3da4a2104cff1f825bc502b51cefab682a3085fad5a8be897c"}
EXPORT={
    1:"745e752b238a755723198df64d0036b3b4558de8b52fa33e5a4306f6d7520e0b",
    2:"10896321069110c47fde760844417834bd45d888abea59c68f6bf9066ccf1e62",
    3:"5655360b4219fe9937c2065f534702f1e4591ae19163be68177c5ede292632ba"}

def key(c):
    return c["wave"],c["reader"]

def layers(factual):
    return {(w["wave"],r["reader"]):r for w in factual["waves"] for r in w["readers"]}

def check_saved(item,row):
    """Reconstruct the original policy's entire decision tree from recorded calls, with no grader."""
    check(row["width"]==row["share_count"]==16 and row["replicate"]==0 and
          row["problem"]==item.id and digest(ev.first_deal(item))==row["allocation_sha256"] and
          not row["waves"][0]["board_before"],"unexpected deal or initial board")
    flow=episode(item,16,triggered_relay=True,train_answerer=True,score_outcome=False)
    metadata=iter(row["generated_calls"])
    requests=next(flow)
    while True:
        wave=int(requests[0].action.split(":")[1])
        layer=row["waves"][wave-1]
        calls=([layer["answerer"]] if is_answerer(requests[0]) else
               [w["call"] for w in layer["readers"]])
        for q,c in zip(requests,calls,strict=True):
            meta=next(metadata)
            check(q.problem==meta["problem"]==item.id and q.action==c["action"]==meta["action"]
                  and q.seed==c["seed"]==meta["seed"] and q.cap==c["cap"]==meta["cap"]
                  and meta["adapter"] and q.adapter and not meta["thinking"]
                  and meta["temperature"]==c["temperature"]==.7,"original request mismatch")
        try:
            requests=flow.send(calls)
        except StopIteration as stop:
            rebuilt=stop.value
            break
    check(next(metadata,None) is None and all(row[k]==v for k,v in rebuilt.items()
          if k not in ("em","f1")),"original relay replay mismatch")
    board=row["waves"][-1]["board"]
    writes=layers(row)
    check(len({key(c) for c in board})==len(board)==sum(w["posted"] for w in writes.values())
          and all(writes[key(c)]["posted"] for c in board),"accepted-card inventory")

def validator(item,numbered,write,prior,accepted):
    return check_card(write["call"]["text"],write["reader"],numbered[write["share"]],
                      item.question,prior,accepted,value_only=True,reject_duplicate_value=True)[:2]

def legacy_dup(item,row,root,numbered):
    """Match ours_a25_cpu.audit_rollout. This flag uses root-only exclusion without re-routing."""
    slots=[]
    for wave in row["waves"]:
        w=wave["wave"]
        for write in wave["readers"]:
            slot=write["reader"]
            if write["check"] not in DUP or (w,slot)<=root:
                continue
            prior=[c for c in wave["board_before"] if key(c)!=root]
            accepted=[c for c in wave["board"] if c["wave"]==w and c["reader"]<slot and key(c)!=root]
            if validator(item,numbered,write,prior,accepted)[0]=="posted":
                slots.append([w,slot])
    return slots

def edit_boards(item,row,root):
    """Apply the recorded trigger cone, then revalidate only previously rejected duplicates."""
    board=row["waves"][-1]["board"]
    writes=layers(row)
    task=item.policy_input()
    numbered=[sentences(task,h) for h in task.policy_evidence_indices(row["share_count"])]
    index=next(i for i,c in enumerate(board) if key(c)==root)
    removed,shared=cone(board,writes,index)
    edit=[c for i,c in enumerate(board) if i not in removed]
    keep={key(c):c for c in edit}
    repair=[]
    inserted=[]
    for layer in row["waves"]:
        w=layer["wave"]
        additions=[]
        for write in layer["readers"]:
            slot=write["reader"]
            k=(w,slot)
            if k in keep:
                additions.append(keep[k])
            elif k>root and write["check"] in DUP:
                # Wave one has no trigger requirement. Later calls need an original trigger
                # still present in the preceding repaired wave, from another reader.
                if w>1 and not any(c["wave"]==w-1 and c["reader"]!=slot and
                                   c["value"] in write["triggers"] for c in repair):
                    continue
                status,card=validator(item,numbered,write,repair,additions)
                if status=="posted":
                    additions.append(dict(card,wave=w,share=write["share"]))
                    inserted.append([w,slot])
        repair.extend(additions)
    check([c for c in repair if key(c) in keep]==edit and root not in {key(c) for c in repair},
          "repair lost survivors or restored the target")
    slots=legacy_dup(item,row,root,numbered)
    return dict(edit=edit,repair=repair,inserted=inserted,legacy_slots=slots,
                duplicate_re_admitted=bool(slots),removed=sorted(removed),shared=sorted(shared))

def continuation(item,row,root,offset):
    """Freeze all earlier decisions and the other same-wave calls. Resample every later request."""
    wave,slot=root
    layer=row["waves"][wave-1]
    fixed=dict(layer,readers=[dict(r,call=dict(r["call"],text="NONE")) if r["reader"]==slot else r
                              for r in layer["readers"]])
    saved={m["action"]:m for m in row["generated_calls"]}
    check(len(saved)==len(row["generated_calls"]),"ambiguous saved action")
    flow=episode(item,row["width"],label=row["cell"],ordinal=row["replicate"],triggered_relay=True,
                 train_answerer=True,score_outcome=False,factual_prefix=row["waves"][:wave-1],edited_wave=fixed)
    queries=next(flow)
    while True:
        requests=[]
        for q in queries:
            check(int(q.action.split(":")[1])>wave and q.adapter,"unexpected branch request")
            m=saved.get(q.action)
            if m is None:
                requests.append(replace(q,seed=q.seed+offset))
            else:
                check(m["seed"]==q.seed and m["cap"]==q.cap and m["thinking"]==q.thinking,
                      "inconsistent existing request")
                requests.append(replace(q,seed=m["seed"]+offset,cap=m["cap"],
                                        thinking=m["thinking"],temperature=m["temperature"]))
        replies=yield requests
        try:
            queries=flow.send(replies)
        except StopIteration as stop:
            outcome=stop.value
            changed=outcome["waves"][wave-1]
            edited=next(r for r in changed["readers"] if r["reader"]==slot)
            check(edited["check"]=="none" and not edited["posted"] and
                  outcome["episode"]==row["episode"] and outcome["em"] is None and
                  root not in {key(c) for c in outcome["waves"][-1]["board"]},"failed root removal")
            return dict(board=outcome["waves"][-1]["board"],final_wave=outcome["waves"][-1]["wave"],
                        natural_answer=outcome["answer"])

def run_branches(engine,branches):
    """Equivalent synchronous answerer-first scheduler to ours_a16.run_branches."""
    pending={k:(g,next(g)) for k,g in branches.items()}
    results={}
    while pending:
        answering=any(is_answerer(q[0]) for _,q in pending.values())
        group=[(k,g,qs) for k,(g,qs) in pending.items() if is_answerer(qs[0])==answering]
        calls=iter(engine.generate([q for _,_,qs in group for q in qs]))
        for k,g,qs in group:
            chunk=list(islice(calls,len(qs)))
            check(len(chunk)==len(qs),"short response batch")
            try:
                pending[k]=(g,g.send(chunk))
            except StopIteration as stop:
                results[k]=stop.value
                del pending[k]
        check(next(calls,None) is None,"excess responses")
    return results

class Trace:
    """Append generated batches or replay their exact requests, token IDs and decoded outputs."""
    def __init__(self,engine=None,*,history=None,tokenizer=None,stops=None):
        self.engine=engine
        self.history=[] if history is None else history
        self.cursor=0
        self.tokenizer=tokenizer
        self.stops=stops

    def generate(self,requests):
        check(requests and all(q.adapter and not q.thinking and q.temperature in (None,.7)
              and q.input_ids is None and q.stop_text is None and
              q.cap==(16 if is_answerer(q) else 32) for q in requests),"incorrect branch settings")
        if self.engine is not None:
            calls=self.engine.generate(requests)
            records=[compact(c)|ev.serial_metadata(c)|dict(completion_ids=c["completion_ids"],
                     request_sha256=digest(asdict(q))) for q,c in zip(requests,calls,strict=True)]
            self.history.append(records)
        else:
            check(self.cursor<len(self.history),"incomplete recorded continuation")
            records=self.history[self.cursor]
        self.cursor+=1
        for q,c in zip(requests,records,strict=True):
            ids=c["completion_ids"]
            check(c["request_sha256"]==digest(asdict(q)) and c["adapter"] and c["seed"]==q.seed
                  and c["problem"]==q.problem and c["action"]==q.action and not c["thinking"]
                  and c["temperature"]==.7 and c["cap"]==q.cap and c["finish"] in ("length","stop")
                  and c["completion_sha256"]==digest(ids) and 0<len(ids)==c["completion_tokens"]<=q.cap
                  and (c["finish"]!="length" or len(ids)==q.cap)
                  and 0<=c["cached_prompt_tokens"]<=c["prompt_tokens"]<=40960-q.cap,
                  "trace mismatch")
            if self.tokenizer is not None:
                prompt=Engine.input_ids(SimpleNamespace(tokenizer=self.tokenizer),q)
                visible=ids[:-1] if ids[-1] in self.stops else ids
                check(c["prompt_sha256"]==digest(prompt) and len(prompt)==c["prompt_tokens"]
                      and self.tokenizer.decode(visible,skip_special_tokens=False)==c["text"],
                      "prompt tokenization or decoded reply mismatch")
        return records

def readout(item,row,board):
    # Use the original terminal wave for every board, including shorter/longer reruns.
    # This fixes the seed and forces the same final-only instruction.
    req=final_board_request(item,row,board)
    return replace(req,adapter=True,temperature=.7)

def process_batch(trace,events,items,rows,cache):
    branches={}
    for event in events:
        row=rows[event["problem"]]
        item=items[event["problem"]]
        for offset in OFFSETS:
            branches[event["index"],offset]=continuation(item,row,key(event),offset)
    reruns=run_branches(trace,branches)
    todo={}
    result=[]
    for event in events:
        row=rows[event["problem"]]
        item=items[event["problem"]]
        controls=edit_boards(item,row,key(event))
        check(controls["duplicate_re_admitted"]==event["dup"] and
              digest(controls)==event["control_sha256"],"frozen board edit mismatch")
        runs=[reruns[event["index"],offset] for offset in OFFSETS]
        boards=[row["waves"][-1]["board"],controls["edit"],controls["repair"],
                *[r["board"] for r in runs]]
        queries=[readout(item,row,b) for b in boards]
        check(len({(q.seed,q.action,q.cap,q.system) for q in queries})==1,"unpaired readout")
        fingerprints=[]
        for q in queries:
            k=digest(asdict(q))
            if k not in cache:
                todo.setdefault(k,q)
            fingerprints.append(k)
        result.append(dict(index=event["index"],boards=controls,reruns=runs,
                           readout_keys=fingerprints))
    if todo:
        for k,c in zip(todo,trace.generate(list(todo.values())),strict=True):
            cache[k]=c
    for rec in result:
        rec["answers"]=[check_answer(cache[k]["text"]) for k in rec["readout_keys"]]
        rec["truncated"]=[cache[k]["finish"]=="length" for k in rec["readout_keys"]]
    check(len(trace.history)==trace.cursor,"recorded batches left over")
    return result

def checkpoint(seed):
    return OLD/"adapters/clean_train"/f"S-s{seed}"/"update_8"

def prepare():
    check(__debug__ and ROOT==CODE_ROOT and ROOT!=OLD and OLD not in ROOT.parents,"wrong study root")
    check(sha(SPLIT)==SPLIT_SHA,"changed split")
    role,source,qs=ev.load_inputs(SimpleNamespace(split=SPLIT,dev=False,limit=None))
    check(role=="held" and sha(source)==INPUT_SHA and len(qs)==300,"unexpected held inputs")
    items={x.id:x for x in qs}
    inventory=[]
    all_rows={}
    plans={}
    stacks={}
    for seed in SEEDS:
        name=f"S-s{seed}"
        folder=OLD/"results/eval"/name
        check(sha(folder/"generated.json")==MANIFEST[seed],"unsealed source")
        plan,rows=predictions(folder)
        check(plan["arm"]==name and plan["role"]=="held" and plan["mode"]=="swarm" and
              plan["revision"]==ev.REV and plan["split_sha256"]==SPLIT_SHA and
              plan["inputs_sha256"]==INPUT_SHA and plan["ids"]==list(items) and
              plan["adapter"]==checkpoint_digest(checkpoint(seed)) and
              sha(folder/"stack.json")==read(folder/"generated.json")["stack_sha256"],
              "source checkpoint, inputs or stack mismatch")
        plans[seed]=plan
        stacks[seed]=read(folder/"stack.json")
        all_rows[seed]={r["problem"]:r for r in rows}
        for row in rows:
            check_saved(items[row["problem"]],row)
            inventory.extend((seed,row["problem"],*key(card)) for card in row["waves"][-1]["board"])
    check(len(set(map(digest,stacks.values())))==1,"original serving stacks differ")
    population=sorted(inventory)
    check(len(population)==len(set(population))>=N,"duplicate card or short population")
    sizes=[sum(x[0]==s for x in population) for s in SEEDS]
    check(sizes==[2656,2677,3761],"source card counts disagree with the sealed follow-up")
    selected=Random(DRAW).sample(population,N)
    samples=[]
    for index,(seed,problem,wave,reader) in enumerate(selected):
        controls=edit_boards(items[problem],all_rows[seed][problem],(wave,reader))
        samples.append(dict(index=index,seed=seed,problem=problem,wave=wave,reader=reader,
                            dup=controls["duplicate_re_admitted"],control_sha256=digest(controls)))
    snapshot=dict(sample_seed=DRAW,sample_size=N,offsets=list(OFFSETS),batch_cards=BATCH,
                  sort=["seed","problem","wave","reader"],population=len(population),by_fit=sizes,
                  population_sha256=digest(population),manifests=list(MANIFEST.values()),
                  adapters=[plans[s]["adapter"] for s in SEEDS],stack_sha256=digest(stacks[1]),
                  split=SPLIT_SHA,inputs=INPUT_SHA,script=sha(__file__),
                  code={str(p.relative_to(ROOT)):sha(p) for root in ("code/swarm","eval")
                        for p in sorted((ROOT/root).glob("*.py"))},samples=samples)
    commit(OUT/"sample.json",snapshot)
    print("Locked cards",len(population),"draw",len(samples),"legacy duplicates",sum(x["dup"] for x in samples),
          "by fit",[sum(x["seed"]==s for x in samples) for s in SEEDS],flush=True)
    return items,all_rows,plans,stacks,samples,sha(OUT/"sample.json")

def chunks(samples,seed):
    selected=[x for x in samples if x["seed"]==seed]
    for start in range(0,len(selected),BATCH):
        yield OUT/"batches"/f"s{seed}-{start//BATCH:04}.json",selected[start:start+BATCH]

def verify_block(path,trace,events,seed,binding):
    rec=read(path)
    check(digest(rec["payload"])==rec["sha256"],"corrupt batch")
    payload=rec["payload"]
    check(payload["seed"]==seed and payload["sample"]==binding and
          payload["indexes"]==[e["index"] for e in events] and
          payload["serving_sha256"]==EXPORT[seed],"stale batch")
    trace.history=payload["trace"]
    return payload

def generate(data,seeds,max_batches,deadline):
    items,all_rows,plans,stacks,samples,binding=data
    check(not (OUT/"receipt.json").exists() and not (OUT/"scores.json").exists(),"already sealed")
    made=0
    for seed in seeds:
        batches=list(chunks(samples,seed))
        cache={}
        pending=[]
        for path,events in batches:
            if path.exists():
                check(not pending,"hole in committed batch prefix")
                trace=Trace()
                payload=verify_block(path,trace,events,seed,binding)
                rebuilt=process_batch(trace,events,items,all_rows[seed],cache)
                check(rebuilt==payload["results"],"resume replay failed")
            else:
                pending.append((path,events))
        if not pending:
            continue
        with TemporaryDirectory(dir=OUT) as td:
            staging=Path(td)
            for file in plans[seed]["adapter"]:
                check(file in ("adapter_config.json","adapter_model.safetensors"),"invalid adapter field")
                shutil.copyfile(checkpoint(seed)/file,staging/file)
            check(checkpoint_digest(staging)==plans[seed]["adapter"],"adapter changed while staging")
            export=qwen_serving_adapter(staging)
            check(sha(export/"adapter_model.safetensors")==EXPORT[seed] and
                  sha(export/"adapter_config.json")==plans[seed]["adapter"]["adapter_config.json"],
                  "serving export drift")
            engine=resident_engine(ev.BASE,async_scheduling=False,logits_processors=[PROCESSOR])
            try:
                select_adapter(engine,export,8)
                check(engine.reset_cache() and digest(engine.stack)==digest(stacks[seed]["stack"]) and
                      ev.probe(engine.tokenizer)==stacks[seed]["template"],"runtime differs from original")
                for path,events in pending:
                    check(not (ROOT/"STOP").exists(),"STOP requested")
                    if made and monotonic()>=deadline:
                        print("Paused between batches",flush=True)
                        return
                    started=monotonic()
                    trace=Trace(engine)
                    results=process_batch(trace,events,items,all_rows[seed],cache)
                    payload=dict(seed=seed,sample=binding,indexes=[e["index"] for e in events],
                                 results=results,trace=trace.history,serving_sha256=EXPORT[seed],
                                 seconds=monotonic()-started)
                    commit(path,dict(payload=payload,sha256=digest(payload)))
                    made+=1
                    print("Committed",path.name,"cards",len(events),"calls",sum(map(len,trace.history)),
                          "seconds",round(payload["seconds"],2),flush=True)
                    if max_batches and made>=max_batches:
                        return
            finally:
                engine.close()
                del engine

def reconstruct(data):
    """Read-only full replay from blind inputs, frozen source trajectories and saved continuations."""
    from verify_runs import tokenizer_setup
    items,all_rows,_,_,samples,binding=data
    expected={path for s in SEEDS for path,_ in chunks(samples,s)}
    check(set((OUT/"batches").glob("*.json"))==expected,"incomplete or extra batches")
    tok,stops=tokenizer_setup()
    receipts={}
    matched={}
    count=0
    for seed in SEEDS:
        cache={}
        for path,events in chunks(samples,seed):
            trace=Trace(tokenizer=tok,stops=stops)
            payload=verify_block(path,trace,events,seed,binding)
            rebuilt=process_batch(trace,events,items,all_rows[seed],cache)
            check(rebuilt==payload["results"],"replay changed boards or answers")
            for rec in rebuilt:
                check(rec["index"] not in matched and len(rec["answers"])==7 and len(rec["reruns"])==4,
                      "duplicate or missing sample")
                matched[rec["index"]]=rec
            count+=sum(map(len,trace.history))
            receipts[path.name]=sha(path)
    check(set(matched)==set(range(N)),"incomplete card inventory")
    receipt=dict(sample=binding,batches=receipts,requests=count,cards=N,continuations=N*4,
                 readout_slots=N*7,adapter_digests=[EXPORT[s] for s in SEEDS])
    return receipt,matched

def grade(sample,record,gold,cluster,qindex):
    check(sample["index"]==record["index"] and sample["problem"]==gold["id"] and
          sample["dup"]==record["boards"]["duplicate_re_admitted"] and gold["answers"],
          "misaligned labels or sample")
    hits=[int(score(a,gold["answers"],"T1")[0]) for a in record["answers"]]
    check(len(hits)==7 and len(record["truncated"])==7,"missing readouts")
    factual,edited,repaired,*continued=hits
    return dict(index=sample["index"],seed=sample["seed"],question=qindex,cluster=cluster,
                wave=sample["wave"],dup=int(sample["dup"]),removed=len(record["boards"]["removed"]),
                reinsertions=len(record["boards"]["inserted"]),factual_em=factual,edit_em=edited,
                repair_em=repaired,rerun_em=continued,edit_credit=factual-edited,repair_credit=factual-repaired,
                rerun_credits=[factual-x for x in continued],cut=[int(v) for v in record["truncated"]],
                unparsable=[int(a is None) for a in record["answers"]])

def score_sealed(data):
    receipt=read(OUT/"receipt.json")
    actual,matched=reconstruct(data)
    check(actual==receipt,"receipt changed")
    labels=SPLIT.parent/"held.labels.jsonl"
    clusters=OLD/"results/clusters.json"
    check(sha(labels)==LABEL_SHA and sha(clusters)==CLUSTER_SHA,"changed labels or support components")
    refs=list(lines(labels))
    meta=read(clusters)
    check([g["id"] for g in refs]==meta["ids"]==list(data[0]) and
          len(meta["clusters"])==300 and len(set(meta["clusters"]))==164,"label or cluster order")
    lookup={g["id"]:(g,c) for g,c in zip(refs,meta["clusters"],strict=True)}
    rows=[]
    question_code={}
    for sample in data[4]:
        problem=sample["problem"]
        code=question_code.setdefault(problem,len(question_code))
        gold,cluster=lookup[problem]
        rows.append(grade(sample,matched[sample["index"]],gold,cluster,code))
    check(len(rows)==600 and sha(labels)==LABEL_SHA and sha(clusters)==CLUSTER_SHA,"score inventory")
    commit(OUT/"scores.json",rows)
    print("Scored",len(rows),"cards",len(question_code),"distinct questions",sha(OUT/"scores.json"),flush=True)

def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("check","generate","seal","score"))
    p.add_argument("--seed",type=int,choices=SEEDS,help="generate one adapter's subset")
    p.add_argument("--max-batches",type=int,default=0,help="pause after this many new batches")
    p.add_argument("--seconds",type=int,default=6200,help="soft generation budget")
    args=p.parse_args()
    check(args.max_batches>=0 and args.seconds>0 and
          (args.mode=="generate" or (not args.seed and not args.max_batches)),"invalid controls")
    deadline=monotonic()+args.seconds
    os.umask(0o077)
    check(OUT.resolve()==OUT and ROOT in OUT.parents and OLD not in OUT.parents and
          not OUT.is_symlink() and not OUT.parent.is_symlink(),"unsafe destination")
    OUT.mkdir(parents=True,exist_ok=True)
    check(not any(p.is_symlink() or (p.is_file() and p.stat().st_nlink!=1) for p in OUT.rglob("*")),
          "unsafe output links")
    with (OUT/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=prepare()
        if args.mode=="generate":
            generate(data,[args.seed] if args.seed else SEEDS,args.max_batches,deadline)
        elif args.mode=="seal":
            check(not (OUT/"scores.json").exists(),"scores already exist")
            receipt,_=reconstruct(data)
            commit(OUT/"receipt.json",receipt)
            print("Sealed",receipt["cards"],"cards",receipt["requests"],"generated calls",flush=True)
        elif args.mode=="score":
            score_sealed(data)

if __name__=="__main__":
    guarded(main)
