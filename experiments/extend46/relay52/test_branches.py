"""Scripted tests of the frozen A13 generator, scheduling and reader validation. No model or data."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import branches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"relay51"))
from test_fixture import frozen, ROOT, Scripted, as_item, make, KINDS


def hashed(obj):
    b = json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False, ensure_ascii=False).encode()
    return sha256(b).hexdigest()


def examples(api):
    cases = [(k,reverse) for k in KINDS for reverse in (False,True)]
    cases += [("misleading",False), ("same_title",True), ("distinct_titles",False)]
    refs,items,pairs = [],[],[]
    for n,(kind,reverse) in enumerate(cases):
        v,key = make(kind,n,n%3,[2,0,1],[1,0,2],reverse,1+n%2)
        item = as_item(v,f"opaque{n}",task_type=api.TaskInput)
        refs.append((kind,reverse,key))
        items.append(item)
        pairs.append((key["primary"],key["backup"]))
    return refs,items,pairs


class Recorder(Scripted):
    """Scripted responders. Additional values below exercise audit and branch failures only."""
    def __init__(self, *, early=(), silent=(), corrupt=(), change_rerun=False, extra=False, adapted=False):
        super().__init__()
        self.early = set(early)
        self.silent = set(silent)
        self.corrupt = set(corrupt)
        self.change_rerun = change_rerun
        self.extra = extra
        self.adapted = adapted
        self.transcript = []
        self.seen = Counter()

    def generate(self,requests):
        calls = super().generate(requests)
        j = len(self.transcript)
        for index,(r,c) in enumerate(zip(requests,calls,strict=True)):
            self.seen[r.problem,r.action] += 1
            if r.action.startswith("wave:1:"):
                if self.extra and r.action=="wave:1:reader:0":
                    # An unrelated, yet valid, accepted post before the two designated sources.
                    doc = r.text.split("Your evidence:\n",1)[1].split("\n\n",1)[0]
                    word = re.findall(r"\b[A-Z][a-z]{5}\b",doc.splitlines()[1])[-1]
                    c["text"] = "VALUE: "+word
                if r.problem in self.silent:
                    c["text"] = "NONE"
                if r.problem in self.corrupt:
                    c["text"] = "invalid format"
                if self.change_rerun and self.seen[r.problem,r.action]==2:
                    c["text"] = "NONE"
            if r.problem in self.early and r.action.endswith(":answerer"):
                c["text"] = "invalid direct reply"
            c.update(problem=r.problem,episode=r.episode,adapter=self.adapted and r.adapter,thinking=False,
                     start=10.*j,end=10.*j+1.,prompt_ids=[11,index],completion_ids=[17],
                     sample_logprobs=[-0.25],completion_tokens=1,prompt_tokens=2,cached_prompt_tokens=0)
        self.transcript.append((deepcopy(requests),deepcopy(calls)))
        return calls


def audit(output,engine,items,pairs,ordinal,trained):
    assert tuple(output)==branches.BRANCHES and json.loads(json.dumps(output,allow_nan=False))==output
    consumed = 0
    for branch,rows in output.items():
        fresh = branch in ("factual","rerun")
        assert [r["problem"] for r in rows]==[item.id for item in items]
        records = defaultdict(list)
        for i,row in enumerate(rows):
            assert row["em"] is None and row["f1"] is None
            assert row["episode"]==f"I8:A1:16:{items[i].id}:{ordinal}"
            first = row["waves"][0]
            log = row["audit52"]
            orig = row if fresh else output["factual"][i]
            source = orig["waves"][0]["readers"]
            requests = {c["action"]:c for c in orig["audit52"]["calls"]}
            assert log["pair"]==list(pairs[i]) and log["branch"]==branch
            accepted = [w["reader"] for w in source if w["posted"] and w["reader"] in pairs[i]]
            mask = {"drop_primary":[pairs[i][0]],"drop_backup":[pairs[i][1]],
                    "drop_both":sorted(pairs[i]),"drop_first_accepted":accepted[:1]}.get(branch,[])
            assert log["suppressed"]==mask
            assert len(log["first_wave"])==len(first["readers"])==16
            for slot,(entry,previous,meta) in enumerate(zip(first["readers"],source,log["first_wave"],strict=True)):
                assert meta["reader"]==slot and meta["action"]==f"wave:1:reader:{slot}"
                assert meta["request_sha256"]==requests[meta["action"]]["request_sha256"]
                assert meta["source_call_sha256"]==hashed(previous["call"])
                assert (meta["source_check"],meta["source_posted"])==(previous["check"],previous["posted"])
                assert (meta["check"],meta["posted"])==(entry["check"],entry["posted"])
                if slot in mask:
                    assert meta["state"]=="suppressed" and entry["check"]=="none" and not entry["posted"]
                    assert entry["call"]==dict(action=meta["action"],text="NONE",suppressed=True)
                else:
                    assert meta["state"]==("sampled" if fresh else "fixed") and entry["call"]==previous["call"]
            if not fresh:
                assert all(first[k] is None for k in ("start","engine_end","task_end"))
            physical = row["waves"][0 if fresh else 1:]
            assert len(log["calls"])==sum(len(w["readers"])+int(w["answerer"] is not None) for w in physical)
            assert sum(m["action"].startswith("wave:1:") for m in log["calls"])==(16 if fresh else 0)
            assert row["seconds"]==row["engine_seconds"]==physical[-1]["task_end"]-physical[0]["start"]
            base = {m["action"]:m for m in output["factual"][i]["audit52"]["calls"]}
            for m in log["calls"]:
                assert m["response"]["problem"]==items[i].id
                if m["action"] in base:
                    assert m["seed"]==base[m["action"]]["seed"]
                if branch=="rerun" and m["action"].startswith("wave:1:"):
                    assert m["request_sha256"]==base[m["action"]]["request_sha256"]
                records[m["batch"]].append(m)
        for batch in range(len(records)):
            reqs,replies = engine.transcript[consumed]
            consumed += 1
            meta = sorted(records[batch],key=lambda x:x["position"])
            batched = hashed([hashed(asdict(r)) for r in reqs])
            for j,(r,c,m) in enumerate(zip(reqs,replies,meta,strict=True)):
                assert m["request_sha256"]==hashed(asdict(r)) and m["batch_sha256"]==batched
                assert (m["batch_size"],m["position"])==(len(reqs),j)
                assert (m["action"],m["cap"],m["seed"])==(r.action,r.cap,r.seed)
                assert m["adapter"]==r.adapter==(trained or not r.action.endswith(":answerer"))
                assert m["response"]==c
    assert consumed==len(engine.transcript)


def run_cases(api):
    refs,items,pairs = examples(api)
    e = Recorder(adapted=True,early={"opaque12"},silent={"opaque10"},corrupt={"opaque11"})
    output = branches.run(api,e,items,pairs,ordinal=4,train_answerer=True)
    audit(output,e,items,pairs,4,True)
    assert len(e.transcript[0][0])==16*len(items)
    assert len({len(batch) for batch,_ in e.transcript})>=4
    for i,(kind,reverse,key) in enumerate(refs[:10]):
        row = {k:rows[i] for k,rows in output.items()}
        for branch in ("factual","rerun","sham","drop_backup"):
            assert row[branch]["answer"]==key["answer"], (kind,branch)
        assert row["drop_both"]["answer"] is None
        after = row["drop_primary"]["answer"]
        if kind in ("same_title","distinct_titles"):
            assert after==key["answer"] and row["drop_first_accepted"]["answer"]==key["answer"]
            one,two = sorted(pairs[i])
            before = row["factual"]["waves"][0]["readers"]
            assert before[one]["posted"]
            assert before[two]["check"]==("duplicate_pair" if kind=="same_title" else "posted")
            edited = row["drop_first_accepted"]
            replacement = edited["waves"][0]["readers"][two]
            assert replacement["posted"] and replacement["call"]==before[two]["call"]
            assert any(w["reader"]==one for w in edited["waves"][1]["readers"])
        elif kind=="misleading":
            assert after==key["z"][key["q"][key["p"][(key["i"]+1+i%2)%3]]] and after!=key["answer"]
        else:
            assert after is None
    for i in (10,11):
        for rows in output.values():
            assert rows[i]["answer"] is None and not rows[i]["parsable"] and len(rows[i]["waves"])==2
        assert output["drop_first_accepted"][i]["audit52"]["suppressed"]==[]
    early = output["factual"][12]
    assert early["answer"] is None and not early["parsable"] and len(early["waves"])==3
    assert not early["waves"][-1]["readers"] and not early["waves"][-1]["final_answerer"]
    output["sham"][0]["waves"][0]["readers"][0]["call"]["text"] = "mutated"
    assert output["factual"][0]["waves"][0]["readers"][0]["call"]["text"]!="mutated"

    # Same first-wave requests and seeds do not imply identical model outputs.
    e = Recorder(change_rerun=True)
    sample = branches.run(api,e,items[:5],pairs[:5])
    audit(sample,e,items[:5],pairs[:5],0,False)
    for i in range(5):
        assert sample["rerun"][i]["answer"] is None
        assert sample["sham"][i]["answer"]==sample["factual"][i]["answer"]==refs[i][2]["answer"]
    # The first accepted card overall need not be from the designated pair.
    # A LoRA reader and a frozen answerer may coexist.
    e = Recorder(extra=True,adapted=True)
    sample = branches.run(api,e,items[:1],pairs[:1])
    audit(sample,e,items[:1],pairs[:1],0,False)
    selected = sample["drop_first_accepted"][0]
    assert selected["waves"][0]["readers"][0]["posted"] and 0 not in pairs[0]
    assert selected["audit52"]["suppressed"]==[pairs[0][0]]
    assert all(m["response"]["adapter"]==(not m["action"].endswith(":answerer"))
               for m in sample["factual"][0]["audit52"]["calls"])
    # A plain engine may decline the adapter permissions on reader requests.
    e = Recorder()
    sample = branches.run(api,e,items[:1],pairs[:1])
    audit(sample,e,items[:1],pairs[:1],0,False)
    assert all(not m["response"]["adapter"] for m in sample["factual"][0]["audit52"]["calls"])
    e = Recorder()
    sample = branches.run(api,e,[],[])
    audit(sample,e,[],[],0,False)


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def broken_inputs(api):
    _,items,pairs = examples(api)
    engine = Recorder()
    for pair in ([0,0], [True,1], [-1,1], [16,1], [5], [1,2,3], "01"):
        reject(lambda:branches.run(api,engine,items[:1],[pair]))
    reject(lambda:branches.run(api,engine,items[:2],pairs[:1]))
    reject(lambda:branches.run(api,engine,items[:1]*2,pairs[:2]))
    reject(lambda:branches.run(api,engine,items[:1],pairs[:1],ordinal=-1))
    reject(lambda:branches.run(api,engine,items[:1],pairs[:1],train_answerer=1))
    task = items[0].policy_input()
    bad = SimpleNamespace(id=items[0].id,policy_input=lambda:task,answers=["secret"])
    reject(lambda:branches.run(api,engine,[bad],pairs[:1]))
    bad = SimpleNamespace(id=items[0].id,policy_input=lambda:api.replace(task,evidence=task.evidence[:-1]))
    reject(lambda:branches.run(api,engine,[bad],pairs[:1]))
    assert not engine.transcript
    # An incomplete, reordered or mislabeled engine result must not be accepted.
    for transform in (lambda rs: rs[:-1],lambda rs: rs[::-1],
                      lambda rs: [dict(r,seed=r["seed"]+1) for r in rs],
                      lambda rs: [dict(r,adapter=True) for r in rs]):
        broken = SimpleNamespace(generate=lambda reqs:transform(Scripted().generate(reqs)))
        reject(lambda:branches.run(api,broken,items[:1],pairs[:1]))


def main():
    if not __debug__:
        raise RuntimeError("tests require assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=ROOT,help="pinned original swarm source directory")
    api = frozen(cli.parse_args().source)
    run_cases(api)
    broken_inputs(api)
    print("PASS: pinned A13, 7 branches, 5 conditions, grouped request replay, failures and adapter flags")


if __name__=="__main__":
    main()
