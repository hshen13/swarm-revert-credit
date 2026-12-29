"""Blinded Qwen3.5-9B evaluation. Run from the new experiment root. No scoring by default."""
import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import os
import sys
import time
import re
import random
import json
import tempfile
import shutil
import uuid

from clean_io import (batch_path, check, checkpoint_digest, commit, digest, lines,
                      predictions, read, sha, stats, verify_batch)

BASE = "qwen35_9b"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
WIDTH = 16
VERSION = 1
CAPS = {"direct": (512,4096,8192), "default": (1024,4096,8192), "thinking": (1024,4096,8192)}
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path.cwd() / "code"))


@dataclass(frozen=True)
class Visible:
    id: str
    question: str
    evidence: tuple
    task: str = "T1"

    def policy_input(self):
        from swarm.tasks import TaskInput
        return TaskInput(id=self.id, task=self.task, question=self.question,
                         evidence=self.evidence, supporting=())


def load_inputs(args):
    spec = read(args.split)
    all_ids = []
    for role in ("train","dev","held"):
        check(isinstance(spec[role],list), "expected a list of IDs")
        all_ids += spec[role]
    check(len(set(all_ids)) == len(all_ids), "duplicated or overlapping split IDs")
    role = "dev" if args.dev else "held"
    source = args.split.parent / f"{role}.inputs.jsonl"
    rows = {}
    for row in lines(source):
        check(set(row)=={"id","question","evidence"}, "forbidden input fields")
        key = row["id"]
        check(key.startswith("musique:") and key not in rows and isinstance(row["question"],str)
              and isinstance(row["evidence"],list) and row["evidence"] and
              all(isinstance(e,str) and "\n" in e for e in row["evidence"]), "malformed policy input")
        rows[key] = Visible(key,row["question"],tuple(row["evidence"]))
    check(set(rows)==set(spec[role]), "mismatched split inputs")
    if args.limit is not None:
        check(0 < args.limit <= len(rows), "invalid limit")
    items = [rows[key] for key in spec[role][:args.limit]]
    check(items, "empty split")
    return role,source,items


def classify(arm,checkpoint):
    if arm == "base":
        check(checkpoint is None, "base must not receive an adapter")
        return "swarm",None
    for name,caps in CAPS.items():
        if arm.startswith(name+"-"):
            check(checkpoint is None and arm in [f"{name}-{cap}" for cap in caps], "invalid reference arm")
            return name,int(arm.split("-")[1])
    check(checkpoint is not None, "trained swarm requires checkpoint")
    return "swarm",None


def reference(item,mode,cap):
    from swarm.ours_v3 import reference_request, PROMPTS
    plan = {"reference_settings": {BASE: {"no_thinking_cap":512,"default_cap":1024}},
            "prompts":{"reference_default_suffix":PROMPTS["reference_default_suffix"]}}
    original = reference_request(BASE,"no_thinking" if mode=="direct" else "default",item,plan)
    check(not original.thinking, "legacy reference thinking flag changed")
    return replace(original,cap=cap,thinking=(mode=="thinking"))


def parse_single(call):
    from swarm.scoring import parse
    text = call["text"]
    # Qwen's reasoning opener is normally in the assistant prompt. An incomplete
    # reasoning trace is not a final response, even if it contains an ANSWER line.
    if (call["thinking"] and "</think>" not in text) or text.rfind("<think>") > text.rfind("</think>"):
        return None
    return parse(text,"T1")


def probe(tokenizer):
    from swarm.runtime import prompt_ids
    test = "Problem:\nSynthetic template check."
    result={}
    for flag in (False,True):
        ids=list(prompt_ids(tokenizer,test,flag))
        tail=tokenizer.decode(ids[-32:],skip_special_tokens=False)
        status="open" if tail.rfind("<think>")>tail.rfind("</think>") else "closed"
        check((status=="open")==flag, f"unexpected Qwen thinking template: {status} for {flag}")
        result[str(flag)]={"prefix_state":status,"tail":tail,"sha256":digest(ids)}
    return result


def first_deal(item):
    from swarm.tasks import stable_seed
    from swarm.runtime import SEED
    indices=list(range(len(item.evidence)))
    random.Random(stable_seed(SEED,item.id,WIDTH,"evidence")).shuffle(indices)
    expected=tuple(tuple(indices[i::WIDTH]) for i in range(WIDTH))
    check(item.policy_input().policy_evidence_indices(WIDTH)==expected,"not a first, label-blind deal")
    return expected


def serial_metadata(call):
    check(call["finish"] in ("stop","length"), "failed generation")
    check(0 < call["completion_tokens"] <= call["cap"], "unexpected completion length")
    return {k:call[k] for k in ("problem","action","seed","cap","thinking","adapter","temperature",
                                   "prompt_tokens","cached_prompt_tokens","completion_tokens","finish")} | {
          "prompt_sha256":digest(call["prompt_ids"]),"completion_sha256":digest(call["completion_ids"])}


def summarize(calls,wall):
    return {key:sum(c[key] for c in calls) for key in
               ("prompt_tokens","cached_prompt_tokens","completion_tokens")} | {
           "calls":len(calls),"cut":any(c["finish"]=="length" for c in calls),
           "cut_calls":sum(c["finish"]=="length" for c in calls),"wall_seconds_per_item":wall}


def single_batch(engine,items,mode,cap):
    from swarm.ours_v3 import compact
    requests=[reference(q,mode,cap) for q in items]
    start=time.monotonic()
    calls=engine.generate(requests)
    elapsed=time.monotonic()-start
    rows=[]
    for q,request,call in zip(items,requests,calls,strict=True):
        check(call["problem"]==q.id and call["seed"]==request.seed and call["cap"]==cap
              and call["thinking"]==request.thinking and not call["adapter"]
              and call["temperature"]==0.7,"mismatched single-agent call")
        tail=engine.tokenizer.decode(call["prompt_ids"][-24:],skip_special_tokens=False)
        check((tail.rfind("<think>")>tail.rfind("</think>"))==request.thinking,
              "rendered single-agent template differs from requested mode")
        record=compact(call) | serial_metadata(call)
        record.update(request_without_cap_sha256=digest(asdict(replace(request,cap=0))),
                      completion_ids=call["completion_ids"])
        answer=parse_single(call)
        rows.append({"problem":q.id, "call":record, "answer":answer, "parsable":answer is not None,
                     "seconds":record["sequence_end"]-record["start"],
                     "unclosed_reasoning":request.thinking and "</think>" not in call["text"],
                     **summarize([call],elapsed/len(items))})
    return rows


class AuditEngine:
    def __init__(self,engine,adapter):
        self.engine=engine
        self.adapter=adapter
        self.calls=[]

    def generate(self,queries):
        calls=self.engine.generate(queries)
        for q,c in zip(queries,calls,strict=True):
            check(c["problem"]==q.problem and c["seed"]==q.seed and c["adapter"]==self.adapter
                  and not c["thinking"] and c["temperature"]==0.7, "swarm adapter or generation mismatch")
            self.calls.append(serial_metadata(c))
        return calls


def swarm_row(engine,item,adapter):
    from swarm.ours_a13_relay import run_item
    hands=first_deal(item)
    proxy=AuditEngine(engine,adapter)
    start=time.monotonic()
    row=run_item(proxy,item,WIDTH,triggered_relay=True,initial_board=(),
                 score_outcome=False,train_answerer=adapter)
    elapsed=time.monotonic()-start
    check(row.pop("em") is None and row.pop("f1") is None,"inference scored outcomes")
    check(not row["waves"][0]["board_before"] and len(row["waves"][0]["readers"])==WIDTH,
          "unexpected initial board or incomplete first wave")
    for w in row["waves"]:
        for c in w["board"]:
            check(c["paragraph"] in hands[c["reader"]],"wrong owner")
    row.update(generated_calls=proxy.calls,allocation_sha256=digest(hands),**summarize(proxy.calls,elapsed))
    return row


def plan_for(args,role,source,items):
    from swarm.runtime import MODEL_CATALOG
    mode,cap=classify(args.arm,args.checkpoint)
    check(MODEL_CATALOG[BASE]["revision"]==REV, "incorrect Qwen base revision")
    code=Path.cwd()/"code"/"swarm"
    fingerprints={name:sha(code/(name+".py")) for name in
        ("engine","ours_a13_relay","ours_v3","ours_v4","episodes","tasks","scoring","runtime","ours_a12","ours_a42")}
    return {"version":VERSION,"arm":args.arm,"mode":mode,"cap":cap,"thinking":mode=="thinking",
            "description":{"default":"legacy step-by-step suffix, thinking disabled",
                           "thinking":"legacy step-by-step suffix, native thinking enabled",
                           "direct":"direct answer, thinking disabled","swarm":"16 readers, blind first deal"}[mode],
            "role":role,"model":BASE,"revision":REV,"adapter":checkpoint_digest(args.checkpoint),
            "split_sha256":sha(args.split),"inputs_sha256":sha(source),"ids":[q.id for q in items],
            "driver_sha256":sha(Path(__file__)),"io_sha256":sha(Path(__file__).with_name("clean_io.py")),
            "source_sha256":fingerprints,"batch_size":1 if mode=="swarm" else args.batch_size}


def check_only(plan,items):
    from transformers import AutoTokenizer
    from swarm.engine import Engine
    from swarm.runtime import snapshot
    from types import SimpleNamespace
    tokenizer=AutoTokenizer.from_pretrained(snapshot(BASE),local_files_only=True)
    probe_data=probe(tokenizer)
    context=[]
    for item in items:
        first_deal(item)
        if plan["mode"]=="swarm":
            continue
        req=reference(item,plan["mode"],plan["cap"])
        ids=Engine.input_ids(SimpleNamespace(tokenizer=tokenizer),req)
        for cap in CAPS[plan["mode"]]:
            check(reference(item,plan["mode"],cap)==replace(req,cap=cap),"cap pairing failed")
        context.append(len(ids)+req.cap)
    check(max(context,default=0)<=40960,"context overflow")
    print(json.dumps({"status":"checked","n":len(items),"max_context":max(context,default=0),
                      "template":probe_data,"mode":plan["mode"],"cap":plan["cap"]}),flush=True)


def generate(args,plan,items):
    from swarm.ours_a12 import resident_engine,select_adapter
    from swarm.ours_a42 import qwen_serving_adapter
    dest=args.out
    commit(dest/"plan.json",plan)
    if (dest/"generated.json").is_file():
        _,rows=predictions(dest)
        print(f"{args.arm} already complete {len(rows)}",flush=True)
        return
    size=plan["batch_size"]
    plan_id=digest(plan)
    blocks=[items[i:i+size] for i in range(0,len(items),size)]
    bank=[]
    # An interrupted request is regenerated with its entire deterministic batch.
    for index,block in enumerate(blocks,1):
        f=batch_path(dest,index)
        if f.exists():
            verify_batch(read(f),plan_id,[q.id for q in block])
        else:
            bank.append((index,block))
    if bank:
        session=uuid.uuid4().hex
        # Use one model runner with and without an adapter. The processor has
        # no effect without an explicit request to force the initial token.
        options={"async_scheduling":False,"logits_processors":["swarm.ours_a16_logits:FirstTokenProcessor"]}
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            if args.checkpoint:
                # Never modify an archived checkpoint or silently trust a stale serving export.
                for filename in plan["adapter"]:
                    shutil.copyfile(args.checkpoint/filename,Path(temp)/filename)
                check(checkpoint_digest(Path(temp))==plan["adapter"],"adapter changed during staging")
                export=qwen_serving_adapter(Path(temp))
            engine=resident_engine(BASE,**options)
            try:
                if args.checkpoint:
                    select_adapter(engine,export,8)
                check(engine.reset_cache(),"prefix reset failed")
                commit(dest/"stack.json",{"stack":engine.stack,"template":probe(engine.tokenizer)})
                commit(dest/"sessions"/(session+".json"),{"load_seconds":engine.load_seconds,
                          "started_utc":time.time(),"from_batch":bank[0][0],
                          "export":checkpoint_digest(export) if args.checkpoint else None})
                for index,block in bank:
                    if (dest/"STOP").exists():
                        raise RuntimeError("STOP requested")
                    rows=([swarm_row(engine,block[0],args.checkpoint is not None)] if plan["mode"]=="swarm"
                          else single_batch(engine,block,plan["mode"],plan["cap"]))
                    blob={"plan_id":plan_id,"session":session,"rows":rows,"sha256":digest(rows)}
                    verify_batch(blob,plan_id,[q.id for q in block])
                    commit(batch_path(dest,index),blob)
                    if index in (1,len(blocks)) or index%10==0 or size>1:
                        print(f"{args.arm} saved {min(len(items),size*index)}/{len(items)}",flush=True)
            finally:
                engine.close()
    paths=[batch_path(dest,i) for i in range(1,len(blocks)+1)]
    check(sorted((dest/"batches").glob("*.json"))==paths,"unexpected batch files")
    rows=[r for i,path in enumerate(paths) for r in verify_batch(
        read(path),plan_id,[q.id for q in blocks[i]])]
    commit(dest/"generated.json",{"plan_id":plan_id,"arm":args.arm,
        "stack_sha256":sha(dest/"stack.json"),"batch_sha256":[sha(p) for p in paths],**stats(rows)})
    print(f"{args.arm} generated {len(rows)} validated predictions",flush=True)


def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",required=True)
    parser.add_argument("--split",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--dev",action="store_true")
    parser.add_argument("--limit",type=int)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only",action="store_true")
    mode.add_argument("--score-only",action="store_true")
    args=parser.parse_args()
    check(1<=args.batch_size<=64,"invalid reference batch size")
    role,source,items=load_inputs(args)
    if args.score_only:
        from score_eval import score_saved
        score_saved(args,role,source,items)
        return
    plan=plan_for(args,role,source,items)
    if args.check_only:
        check_only(plan,items)
        return
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".generation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args,plan,items)


if __name__=="__main__":
    from swarm.runtime import guarded
    guarded(main)
