"""No model, label file or development input. Synthetic A13 control and round trip."""
import argparse
from copy import deepcopy
from dataclasses import asdict,replace
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import partners as p

ROOT54 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT54/"relay53"),str(ROOT54/"relay52")]
import execute53
from score53 import score
from test_branches import ROOT,Scripted,as_item,examples,frozen,make,reject
from test_engine53 import Live,STOPS,Tokenizer,req,reseal

CAPS = (32,16)


def engine(**kw):
    return Live("reader",predict=Scripted().predict,**kw)


def assignments(api,n):
    refs,items,pairs = examples(api)
    keys = [dict(key,id=item.id,kind=kind) for item,(kind,_,key) in zip(items,refs,strict=True)]
    return items[:n],pairs[:n],keys[:n]


def bare(archive):
    inner = {k:v for k,v in archive.items() if k!="partners"}
    inner["sha256"] = archive["partners"]["grouped_sha256"]
    return inner


def verify(api,protocol):
    items,pairs,keys = assignments(api,10)
    slots = {it.id:pair for it,pair in zip(items,pairs,strict=True)}
    common = api,items,pairs,protocol,Tokenizer(),STOPS
    base = engine()
    expected,original,charge = execute53.cycle(*common,"reader",CAPS,engine=base)
    assert execute53.cycle is not p.cycle and p._job.cycle is p.cycle
    adapted = {}
    for mode in p.MODES:
        live = engine()
        rows,arc,cost = p.cycle(*common,mode,CAPS,engine=live)
        assert score(rows,keys,protocol=protocol)["n"]==len(items)
        assert arc["mode"]=="reader" and arc["partners"]["mode"]==mode
        assert arc["stats"]["roles"]["answerer"]["adapted_calls"]==0
        assert [len(g) for g in live.calls]==[len(g) for g in base.calls]==arc["stats"]["submissions"]
        assert len(live.calls)==len(arc["groups"])==len(arc["partners"]["submitted_sha256"])
        active = 0
        native_hashes = arc["partners"]["submitted_sha256"]
        for j,(original_batch,actual_batch,group) in enumerate(zip(base.calls,live.calls,arc["groups"],strict=True)):
            for i,(oq,q,c) in enumerate(zip(original_batch,actual_batch,group,strict=True)):
                reader = ":reader:" in q.action
                source = reader and int(q.action.split(":")[-1]) in slots[q.problem]
                on = reader and (mode=="all" or (mode=="sources")==source)
                active += int(on)
                assert q==replace(oq,adapter=on) and c["adapter"] is on and oq.adapter is reader
                assert oq.text==q.text and q.seed==oq.seed
                assert c["request"]==p.digest(asdict(oq))
                assert native_hashes[j][i]==p.digest(asdict(q))
        for name,group in rows.items():
            for row,old in zip(group,expected[name],strict=True):
                assert row["answer"]==old["answer"]
                for entry in row["audit52"]["calls"]:
                    c = entry["response"]
                    assert c["request"]==entry["request_sha256"]
                    assert c["submitted_sha256"]==native_hashes[c["group"]][c["position"]]
                    assert entry["adapter"]==(":reader:" in c["action"])
        assert arc["stats"]["adapted_calls"]==active==sum(x["adapted_calls"] for x in cost.values())
        adapted[mode] = active
        if mode=="all":
            assert live.calls==base.calls and bare(arc)==original and cost==charge
        saved = json.loads(json.dumps(arc,allow_nan=False))
        assert p.cycle(*common,mode,CAPS,saved=saved)==(rows,arc,cost)
        reject(lambda:p.cycle(*common,"all" if mode!="all" else "sources",CAPS,saved=saved))
    assert adapted["sources"] and adapted["others"] and sum(adapted.values())==2*adapted["all"]
    assert adapted["all"]==original["stats"]["roles"]["reader"]["calls"]
    print(protocol,"synthetic calls",original["stats"]["calls"],"adapted",adapted)


def altered_behavior(api):
    # This responder depends only on the actual LoRA flag and visible text.
    # A disabled reader abstains. Routing must follow the new board; the
    # controller cannot fill missing links or supply a privileged answer.
    items,pairs,_ = assignments(api,5)
    def predict(q):
        if ":reader:" in q.action and not q.adapter:
            return "NONE"
        return Scripted().predict(q)
    for policy in p.MODES:
        native = Live("reader",predict=predict)
        rows,arc,_ = p.cycle(api,items,pairs,"fixed_readout_w4",Tokenizer(),STOPS,policy,CAPS,engine=native)
        for i,r in enumerate(rows["factual"]):
            assert bool(r["waves"][0]["board"])==(policy!="others")
            assert bool(r["answer"])==(policy=="all")
            assert not r["audit52"]["calls"][-1]["response"]["adapter"]
            for name in ("sham","drop_both","drop_first_accepted"):
                row = rows[name][i]
                assert all(not m["action"].startswith("wave:1:") for m in row["audit52"]["calls"])
                for w in row["waves"][0]["readers"]:
                    if w["reader"] not in row["audit52"]["suppressed"]:
                        assert w["call"]==r["waves"][0]["readers"][w["reader"]]["call"]
        assert arc["stats"]["roles"]["answerer"]["calls"]==len(items)*len(rows)


def failures():
    def grouped(live=None,saved=None,pair=(0,1),mode="sources",caps=CAPS):
        return p.PartnerGrouped(Tokenizer(),STOPS,mode,caps,{"q5":pair},engine=live,saved=saved)
    r = req("reader")
    q = req("reader","wave:2:reader:3")
    a = req("reader","wave:4:answerer")
    reject(lambda:grouped(Live("base")))
    reject(lambda:grouped(engine(),mode="both"))
    for bad in [replace(r,seed=r.seed+1),replace(r,adapter=False),replace(r,thinking=True),
                replace(a,adapter=True),replace(r,cap=64),replace(r,problem="unknown")]:
        eng = engine()
        reject(lambda:grouped(eng).generate([bad]))
        assert not eng.calls
    for field,x in (("prompt_ids",[11]),("completion_ids",[2]),("cached_prompt_tokens",-1),
                    ("temperature",.8),("adapter",False),("seed",9),("finish","length"),("text","bad")):
        eng = Live("reader",mutate=lambda rows:rows[0].update({field:x}))
        g = grouped(eng)
        reject(lambda:g.generate([r,q]))
        reject(g.finish)
    for frozen in (q,a):
        eng = Live("reader",mutate=lambda rows:rows[0].update(adapter=True))
        reject(lambda:grouped(eng).generate([frozen]))
    eng = Live("reader")
    g = grouped(eng)
    eng.lora.lora_int_id += 1
    reject(lambda:g.generate([r]))
    for caps in (CAPS,(64,32)):
        group = [replace(x,cap=caps[1 if x is a else 0]) for x in (r,q,a)]
        g = grouped(Live("reader"),caps=caps)
        calls = g.generate(group)
        saved = g.finish()
        replay = grouped(saved=saved,caps=caps)
        assert replay.generate(group)==calls and replay.finish()==saved
        assert [x["adapter"] for x in calls]==[True,False,False]
    g = grouped(Live("reader"))
    g.generate([r,q])
    arc = g.finish()
    reject(lambda:grouped(saved=arc,pair=(0,2)))
    reject(lambda:grouped(saved=arc).finish())
    reject(lambda:grouped(saved=arc).generate([q,r]))
    bad = deepcopy(arc)
    bad["partners"]["submitted_sha256"][0][0] = "0"*64
    reseal(bad)
    reject(lambda:grouped(saved=bad).generate([r,q]))
    for name,value in (("request","0"*64),("adapter",False),("completion_ids",[1]),("prompt_tokens",0)):
        bad = deepcopy(arc)
        bad["groups"][0][0][name] = value
        inner = bare(bad)
        reseal(inner)
        bad["partners"]["grouped_sha256"] = inner["sha256"]
        reseal(bad)
        reject(lambda:grouped(saved=bad).generate([r,q]))


class MemoryPath:
    """Small in-memory replica of the write-once archive surface used by execute53."""
    def __init__(self,files=None,name=None):
        self.files = {} if files is None else files
        self.name = name

    def mkdir(self):
        assert self.name is None and not self.files

    def __truediv__(self,name):
        return MemoryPath(self.files,name)

    def open(self,mode):
        assert mode=="xb" and self.name not in self.files
        class File(BytesIO):
            def close(stream):
                if not stream.closed:
                    self.files[self.name] = stream.getvalue()
                super().close()
        return File()

    def read_bytes(self):
        return self.files[self.name]

    def iterdir(self):
        return [self/name for name in self.files]

    def is_file(self):
        return self.name in self.files

    def is_symlink(self):
        return False


def smoke_schedule(api):
    # Do not call execute53.assignments or read any real projection.
    items,pairs = [],[]
    for n in range(48):
        v,k = make("same_title",n,n%3,[0,2,1],[1,0,2],reverse=bool(n%2))
        items.append(as_item(v,f"opaque{n}",task_type=api.TaskInput))
        pairs.append((k["primary"],k["backup"]))
    # Empty replies still force every scheduled terminal request.
    out = MemoryPath()
    args = api,Tokenizer(),STOPS,"sources",CAPS
    stack = dict(scripted=True,mode="reader",adapter_sha256="synthetic")
    with patch.object(p._job,"assignments",return_value=(items,pairs)) as assigned:
        seal = p.run(*args,Live("reader"),out,stack=stack,n=48)
        info = json.loads(out.files["seal.json"])
        assert info["stack"]==stack and info["mode"]=="sources" and info["batch"]==24
        rows = list(p.replay(*args,out,seal,stack=stack,n=48))
        assert [(start,name) for start,name,_,_ in rows]==[
            (i,protocol) for i in (0,24) for protocol in ("natural","fixed_readout_w4")]
        assert assigned.call_count==2
        reject(lambda:list(p.replay(*args,out,seal,stack=dict(stack,mode="both"),n=48)))
        reject(lambda:list(p.replay(*args,out,"0"*64,stack=stack,n=48)))
        out.files["0000-natural.z"] += b"!"
        reject(lambda:list(p.replay(*args,out,seal,stack=stack,n=48)))


def main():
    if not __debug__:
        raise RuntimeError("tests require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT,help="pinned original swarm source directory")
    api = frozen(parser.parse_args().source)
    failures()
    for protocol in p.PROTOCOLS:
        verify(api,protocol)
    altered_behavior(api)
    smoke_schedule(api)
    print("PASS: three policies, two answer schedules, A13 replay, score53, token checks and in-memory archive")


if __name__=="__main__":
    main()
