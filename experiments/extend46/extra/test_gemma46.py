"""Synthetic CPU test. Run with Python -B from the original relay directory."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import sys
import types

# Windows import-only stand-ins. This test never calls the Linux lock functions.
if os.name == "nt":
    sys.modules.setdefault("resource",types.ModuleType("resource"))
    sys.modules.setdefault("fcntl",types.SimpleNamespace(LOCK_EX=0,flock=None))
import gemma46 as m
from run_eval import Visible
from select46 import views
from clean_io import digest,commit,read,sha


class SyntheticTokenizer:
    def apply_chat_template(self,messages,**options):
        assert options["tokenize"] and options["add_generation_prompt"] and not options["enable_thinking"]
        if messages[0]["content"] == "Use evidence.":
            return [2,13]
        return [2]+list(messages[1]["content"].encode())

    def decode(self,ids,skip_special_tokens=False):
        assert not skip_special_tokens
        if ids == [2,13]: return m.PROMPT
        assert ids == [91]
        return "ANSWER: orange"


def synthetic():
    items = [Visible("q"+str(i),"Test "+str(i),("Unused",)) for i in range(m.N)]
    slots,bank = [],{}
    for i,q in enumerate(items):
        for s in (1,2,3):
            boards = [[{"key":"Fruit","value":str(k),"sentence":"Synthetic test"}
                       for k in range(n)] for n in ((0,1,2,3) if i%2 else (2,3,4,6))]
            cached = {}
            for rule,k,ixs in views(q.question,boards,i,s):
                for arm,b,ix in zip(m.ARMS,boards,ixs,strict=True):
                    if tuple(ix) not in cached:
                        req = m.r.make_request(q,f"I8:A1:16:{q.id}:0",[b[j] for j in ix],"base")
                        key = digest(asdict(req))
                        bank[key] = req
                        cached[tuple(ix)] = key
                    meta = dict(arm=arm,item=i,seed=s,rule=rule,k=k,cards=len(ix),available=len(b))
                    slots.append((meta,cached[tuple(ix)],ix))
    return items,slots,bank,sorted(bank)


def fail_if_accepted(fn):
    try:
        fn()
    except (ValueError,AssertionError):
        return
    raise AssertionError("accepted corrupt fixture")


def test_cycle():
    items,slots,bank,keys = synthetic()
    m.validate_inventory(items,slots,bank)
    fail_if_accepted(lambda:m.validate_inventory(items,slots[:-1]+[slots[0]],bank))
    t = SyntheticTokenizer()
    def render(req):
        return m.prompt_ids(t,req.text,False,system=req.system)
    prompts = [render(bank[key]) for key in keys]
    plan = dict(prompts=digest([digest(x) for x in prompts]),prompt_tokens=sum(map(len,prompts)),
                template=m.probe(t),distinct=len(keys),rows=len(slots),versions={},
                base_schedule=digest(keys),base_slots=digest(slots))
    commit(m.PLAN,plan)
    stack = dict(model_revision=m.REV,tokenizer_revision=m.REV,stop_token_ids=m.EOS,seed=m.SEED,
                 dtype="bfloat16",enable_lora=False,enable_prefix_caching=True,
                 max_model_len=m.CONTEXT,batch_invariant=False,async_scheduling=False,
                 enforce_eager=False,max_num_seqs=m.OPTIONS["max_num_seqs"],max_num_batched_tokens=16384,
                 trust_remote_code=False,generation_config="vllm",gpu_memory_utilization=.92)
    commit(m.STACK,dict(stack=stack,template=m.probe(t)))
    for p,pid,block,part in m.blocks(plan,bank,keys):
        n,name,head,start,requests = block
        rows = []
        for req in requests:
            prompt = render(req)
            output = dict(asdict(req),completion_ids=[91,106],prompt_ids=prompt,
                          cached_prompt_tokens=0,completion_tokens=2,prompt_tokens=len(prompt),finish="stop")
            output["text"] = "ANSWER: orange"
            rows.append(m.r.record(req,output))
        commit(p,dict(plan_id=pid,index=n,cell=name,head=head,start=start,rows=rows,
                      sha256=digest(rows),adapter_id=0,export_sha256=None))
    commit(m.GEN,m.audit(plan,bank,keys)[0])
    assert not m.SEAL.exists()
    fail_if_accepted(lambda:m.audit(dict(plan,prompts="corrupt"),bank,keys))
    with patch.object(m,"tokenizer",lambda:t):
        m.seal(plan,bank,keys)
    assert read(m.SEAL)["labels_opened"] is False

    gold = m.OUT/"plan/clean/held.labels.jsonl"
    gold.parent.mkdir(parents=True,exist_ok=True)
    import json
    gold.write_text("".join(json.dumps(dict(id=q.id,answers=["orange" if i%2 else "pear"]))+"\n"
                            for i,q in enumerate(items)),encoding="utf-8")
    split = gold.parent/"split.json"
    commit(split,dict(held=[q.id for q in items]))
    with patch.multiple(m.r,OLD=m.OUT,LABEL_SHA=sha(gold),SPLIT=split):
        m.score(plan,slots,bank,keys)
    metrics = read(m.MET)
    assert len(metrics["rows"]) == 64800 and len(set(metrics["clusters"])) == 164
    assert sum(row["em"] for row in metrics["rows"]) == 32400
    assert read(m.RECEIPT)["metrics"] == sha(m.MET)
    print("Synthetic CPU verification passed.")


if __name__=="__main__":
    with TemporaryDirectory(prefix="test-",dir=m.D) as tmp:
        assert Path(tmp).resolve().parent == m.D
        files = {k:Path(tmp)/getattr(m,k).name for k in ("PLAN","STACK","MET","GEN","SEAL","RECEIPT")}
        with patch.multiple(m,OUT=Path(tmp),**files):
            test_cycle()
