"""Synthetic CPU checks only. No native weights, questions, or scoring labels."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import live

ROOT56 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT56/"relay53"),str(ROOT56/"relay52")]
from test_branches import ROOT,Scripted,Recorder,examples,frozen,make,as_item,reject
from test_engine53 import Grouped,Tokenizer,Live,STOPS,digest


def actions(row,cut):
    groups = []
    for w in row["waves"][cut:]:
        if w["answerer"] is not None:
            groups.append([w["answerer"]["action"]])
        if w["readers"]:
            groups.append([r["call"]["action"] for r in w["readers"]])
    return groups


def exercise(api,item,protocol,ordinal,predict,mode="reader"):
    def collect(g):
        def fact():
            return live.factual(api,g,item,ordinal,protocol)
        parent = fact()
        saved = deepcopy(parent)
        repeat = fact()
        assert repeat==parent
        trace = [(parent,0),(repeat,0)]
        interventions = {}
        for card in parent["waves"][-1]["board"]:
            n,j = card["wave"],card["reader"]
            old = parent["waves"][n-1]
            for flag in (False,True):
                r = live.resume(api,g,item,parent,n,j,protocol,suppress=flag)
                interventions[n,j,flag] = r
                trace.append((r,n))
                assert r["waves"][:n-1]==parent["waves"][:n-1]
                target = r["waves"][n-1]
                if not flag:
                    assert r==parent
                    continue
                assert target["answerer"]==old["answerer"] and target["board_before"]==old["board_before"]
                for x,y in zip(target["readers"],old["readers"],strict=True):
                    assert x["reader"]==y["reader"]
                    if x["reader"]<j:
                        assert x==y
                    if x["reader"]==j:
                        assert x["check"]=="none" and not x["posted"] and x["card"] is None
                        assert x["call"]==dict(action=f"wave:{n}:reader:{j}",text="NONE",suppressed=True)
                    else:
                        assert x["call"]==y["call"]
        assert saved==parent
        return parent,interventions,trace

    engine = Live(mode,predict=predict)
    group = Grouped(Tokenizer(),STOPS,mode,engine=engine)
    parent,changes,trace = collect(group)
    archive = group.finish()
    assert not archive["stats"]["roles"]["answerer"]["adapted_calls"]
    actual = [[q.action for q in requests] for requests in engine.calls]
    assert actual==[batch for row,n in trace for batch in actions(row,n)]
    seeds,idx = {},0
    for r,n in trace:
        assert r["em"] is r["f1"] is None and r["replicate"]==ordinal
        for _ in actions(r,n):
            for q,c in zip(engine.calls[idx],archive["groups"][idx],strict=True):
                assert q.episode==f"I8:A1:16:{item.id}:{ordinal}"
                assert int(q.action.split(":")[1])>n
                assert q.seed==seeds.setdefault(q.action,q.seed)
                assert c["adapter"]==(":reader:" in q.action and mode=="reader")
                assert q.adapter==(":reader:" in q.action)
                assert c["request"]==digest(asdict(q))
            idx += 1
    assert idx==len(archive["groups"])
    saved = json.loads(json.dumps(archive,allow_nan=False))
    g = Grouped(Tokenizer(),STOPS,mode,saved=saved)
    assert collect(g)==(parent,changes,trace)
    assert g.finish()==archive
    return parent,changes


def cases(api):
    refs,items,pairs = examples(api)
    scripted = Scripted().predict
    for protocol in ("natural","fixed"):
        for i in range(10):
            kind,_,key = refs[i]
            p,changes = exercise(api,items[i],protocol,5,scripted)
            assert p["answer"]==key["answer"]
            if kind=="same_title":
                first,second = sorted(pairs[i])
                drop = changes[1,first,True]
                assert p["waves"][0]["readers"][second]["check"]=="duplicate_pair"
                assert drop["waves"][0]["readers"][second]["posted"]
                assert drop["answer"]==key["answer"]
                assert any(w["reader"]==first for w in drop["waves"][1]["readers"])
            if kind=="exclusive":
                cut = changes[1,key["primary"],True]
                assert actions(cut,1)==[["wave:2:answerer" if protocol=="natural" else "wave:4:answerer"]]
                if protocol=="fixed":
                    for w in cut["waves"][1:3]:
                        assert not w["readers"] and w["start"] is w["answerer"] is None
                assert changes[2,key["mediator"],True]["answer"] is None
                assert changes[3,key["terminal"],True]["answer"] is None
            if kind=="misleading":
                assert changes[1,key["primary"],True]["answer"] not in (None,key["answer"])


def later(api):
    v,k = make("exclusive",77,0,[0,2,1],[2,1,0])
    a,b = [i for i in range(16) if i not in [k[x] for x in ("primary","backup","mediator","terminal")]][:2]
    v["evidence"][a] = v["evidence"][k["mediator"]]
    v["evidence"][b] = "Permits\n"+"\n".join(f"Harbor {z} issues Maple." for z in k["z"])
    item = as_item(v,"opaqueL",task_type=api.TaskInput)
    def later_predict(q):
        if q.action=="wave:4:answerer":
            return "MORE"
        if q.action==f"wave:4:reader:{b}":
            return "VALUE: Maple"
        if q.action=="wave:5:answerer":
            return "ANSWER: Maple" if "issues Maple" in q.text else "NONE"
        return Scripted().predict(q)
    p,changes = exercise(api,item,"natural",0,later_predict,mode="base")
    assert len(p["waves"])==5 and p["answer"]=="Maple"
    assert changes[4,b,True]["answer"] is None and actions(changes[4,b,True],4)==[["wave:5:answerer"]]
    first,second = sorted([k["mediator"],a])
    before = {w["reader"]:w for w in p["waves"][1]["readers"]}
    after = {w["reader"]:w for w in changes[2,first,True]["waves"][1]["readers"]}
    assert before[second]["check"]=="duplicate_pair" and after[second]["posted"]
    assert before[second]["call"]==after[second]["call"]


def drift_and_failures(api):
    _,items,pairs = examples(api)
    it = items[2]
    j,unposted = sorted(pairs[2])
    engine = Recorder()
    original = live.factual(api,engine,it,2,"natural")
    # Even a sham must ask the real engine for a fresh suffix. Force an
    # invalid reply on its first possible answer, which must stop naturally.
    different = Recorder(early={it.id})
    sham = live.resume(api,different,it,original,1,j,"natural",suppress=False)
    assert sham["waves"][0]==original["waves"][0] and len(sham["waves"])==3 and sham["answer"] is None
    assert [q.action for batch,_ in different.transcript for q in batch]==[
        name for g in actions(sham,1) for name in g]
    assert sham["seconds"]==different.transcript[-1][1][-1]["end"]-different.transcript[0][1][0]["start"]
    assert original["answer"] is not None
    untouched = Recorder()
    def attempt(parent=original,n=1,slot=j,protocol="natural",flag=True):
        live.resume(api,untouched,it,parent,n,slot,protocol,suppress=flag)
    reject(lambda:attempt(slot=unposted))
    reject(lambda:attempt(slot=True))
    reject(lambda:attempt(slot=-1))
    reject(lambda:attempt(n=0))
    reject(lambda:attempt(n=True))
    reject(lambda:attempt(flag=1))
    reject(lambda:attempt(protocol="fixed"))
    for field,x in (("seed",91),("cap",128),("text","NONE")):
        changed = deepcopy(original)
        changed["waves"][0]["readers"][j]["call"][field] = x
        reject(lambda:attempt(changed))
    reject(lambda:live.factual(api,untouched,it,-1,"natural"))
    reject(lambda:live.factual(api,untouched,it,True,"natural"))
    reject(lambda:live.factual(api,untouched,it,0,"unknown"))
    bad = SimpleNamespace(id=it.id,policy_input=it.policy_input,answers=["forbidden"])
    reject(lambda:live.factual(api,untouched,bad,0,"natural"))
    assert not untouched.transcript


def irregular(api):
    # QA corpora need not deal exactly one document to each reader.
    for n in (10,20):
        docs = tuple(f"Entry {i}\nThe record lists Sample." for i in range(n))
        task = api.TaskInput(f"opaque{n}","T1","What do the records list?",docs,())
        item = SimpleNamespace(id=task.id,policy_input=lambda:task)
        def predict(q):
            if q.action=="wave:1:reader:0":
                return "VALUE: Sample"
            if q.action.endswith(":answerer") and "lists Sample" in q.text:
                return "ANSWER: Sample"
            return "NONE"
        for protocol in ("fixed","natural"):
            p,changes = exercise(api,item,protocol,0,predict)
            assert p["answer"]=="Sample" and changes[1,0,True]["answer"] is None


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=ROOT,help="original pinned swarm source directory")
    api = frozen(cli.parse_args().source)
    cases(api)
    later(api)
    drift_and_failures(api)
    irregular(api)
    print("PASS: synthetic natural and fixed A13, waves 1-4, duplicate admission, sham, repeat,")
    print("fresh suffix and early stop, irregular evidence deal, Grouped live and CPU replay")


if __name__=="__main__":
    main()
