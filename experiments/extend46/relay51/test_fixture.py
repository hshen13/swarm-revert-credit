"""Synthetic-only checks. Extract pinned protocol functions without importing model runtimes."""
import argparse
import ast
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import hashlib
from itertools import islice, permutations, product
import json
from pathlib import Path
import random
import re
import string
from types import SimpleNamespace

from fixture import KINDS, EQUAL, make, as_item

ROOT = Path(__file__).resolve().parents[3] / "server/rounds/clean_qa_20261221/code/swarm"
PINS = {
    "tasks": "3892e462df38cf078d301e1cfff94a997d9daa5b0589d9ac30c69480d4faaf2f",
    "scoring": "41f7c2a9f64e6a515dbf05d4fde6cf4c6362a3fe4f7a68653cfef8137cf20031",
    "engine": "e562683377d0c85132a2a1748f48ea98025e55f13f043e522be963dcc94bf825",
    "episodes": "dc105c9a63550a98cfc309e12bf38c9bf308536ec8b53c6aaf3af3da36f21938",
    "ours_v3": "bd87bc1180be9d6f2ecd165d4649fe3220a5e188c73bee731788e820a4deac79",
    "ours_v4": "95befb409ad439268cf807fc0006618903796d1b00117151fbc1e9d2cd716acc",
    "ours_a13_relay": "3ba66ebb4acdfb0bdb531ee3afc5ecf2e744e8174922c49b12d4d1e3e56d7f46",
}


def frozen(root):
    ns = dict(re=re, string=string, json=json, dataclass=dataclass, replace=replace,
              SEED=20261126, random=random, hashlib=hashlib, islice=islice)
    def load(name, symbols):
        path = root / (name+".py")
        raw = path.read_bytes()
        assert sha256(raw).hexdigest() == PINS[name], path
        parts, found = [], set()
        for n in ast.parse(raw).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                names = {n.name}
            elif isinstance(n,ast.Assign):
                names = {a.id for a in ast.walk(n.targets[0]) if isinstance(a,ast.Name)}
            else:
                continue
            if names & symbols:
                parts.append(n)
                found.update(names)
        assert not symbols-found, (name,symbols-found)
        exec(compile(ast.Module(body=parts,type_ignores=[]),str(path),"exec"),ns)
    load("tasks", {"TaskInput","stable_seed"})
    load("scoring", {"qa_normalize","ANSWER_LINE","parse"})
    load("engine", {"Request"})
    load("episodes", {"body"})
    load("ours_v3", {"PROMPTS","ANSWER","check_answer","compact","CALL_FIELDS"})
    ns["I7_PROMPTS"] = ns["PROMPTS"]
    load("ours_v4", {"READER_CAP","VALUE_CARD","SENTENCES","Sentence","PROMPTS","VALUE_PROMPTS","sentences",
                     "contains","repeated_value","check_card","render_share","board_text","make_request",
                     "answer_request","reader_writes"})
    load("ours_a13_relay", {"TRIGGER_INSTRUCTION","reader_triggers","frontier","reader_request",
                            "episode","run_batch","is_answerer"})
    return SimpleNamespace(**ns)


CODE = r"[A-Z][a-z]{5}"


def routes(document):
    entries = re.findall(rf"^Depot ({CODE}) uses carrier ({CODE})\.$",document,re.M)
    ends = re.findall(rf"^Carrier ({CODE}) delivers to harbor ({CODE})\.$",document,re.M)
    return dict(entries),dict(ends)


def dispatch(text,person):
    match = re.search(rf"shipment for {person} was assigned to depot ({CODE})",text)
    if not match:
        return None
    date = re.search(r"(\d\d) [A-Z][a-z]+ \d{4}",text)
    assert date
    return int(date[1]),match[1]


class Scripted:
    """Resolve only observable statements. No labels, document set or roles passed to this object."""
    def __init__(self, omit=(), early_stop=False):
        self.omit, self.early_stop = omit, early_stop

    def predict(self,r):
        assert "opaque" not in r.text
        _,w,role,*idx = r.action.split(":")
        person = re.search(rf"shipment for ({CODE})\?",r.text)[1]
        previous,_,evidence = r.text.partition("Your evidence:\n")
        citations = re.findall(r'":?([^"\n]+)"',previous)
        if role == "answerer":
            found = re.findall(rf"delivers to harbor ({CODE})\.",previous)
            if self.early_stop:
                return "NONE"
            return "ANSWER: "+found[-1] if found else "MORE"
        doc = evidence.split("\n\n",1)[0]
        if int(w)==1:
            if int(idx[0]) in self.omit:
                return "NONE"
            info = dispatch(doc,person)
            return "VALUE: "+info[1] if info else "NONE"
        first,last = routes(doc)
        if first:
            records = [dispatch(c,person) for c in citations]
            supported = [x for x in records if x and x[1] in first]
            if supported:
                return "VALUE: "+first[max(supported)[1]]
        if last:
            for citation in citations:
                m = re.search(rf"uses carrier ({CODE})\.",citation)
                if m and m[1] in last:
                    return "VALUE: "+last[m[1]]
        return "NONE"

    def generate(self,requests):
        return [dict(text=self.predict(r),start=0.,end=1.,seed=r.seed,action=r.action,cap=r.cap,
                     finish="stop",thinking=False,temperature=.7) for r in requests]


def assert_layout(api,view,key,item,kind):
    assert set(view) == {"question","evidence"} and len(view["evidence"])==16
    assert not hasattr(item,"answers") and not item.policy_input().supporting
    assert len(set(key["x"]+key["y"]+key["z"]+[key["off_route"]]))==10
    combined = view["question"]+"\n"+"\n".join(view["evidence"])
    assert not re.search(r"\b(seed|primary|backup|mediator|terminal|id|answer|role)\b|_",combined,re.I)
    assert not any(c in combined for c in KINDS)
    slots = [key[x] for x in ("primary","backup","mediator","terminal")]
    assert len(set(slots))==4
    p,b,m,t = slots
    headers = [api.qa_normalize(d.splitlines()[0]) for d in view["evidence"]]
    assert len(set(headers)) == (15 if kind=="same_title" else 16)
    assert (headers[p]==headers[b]) == (kind=="same_title")
    task = item.policy_input()
    hands = task.policy_evidence_indices(16)
    assert [task.evidence[pos] for pos, in hands] == view["evidence"]
    for r,doc in enumerate(view["evidence"]):
        sentences = api.sentences(task,hands[r])
        assert [row.text for row in sentences] == doc.splitlines()[1:]
        assert len(sentences) in (1,3)
        if r in (p,b,m,t): assert len(sentences)==(1 if r in (p,b) else 3)
    for code in key["x"]+key["y"]+key["z"]+[key["off_route"]]:
        assert re.fullmatch(CODE,code) and not api.contains(code,view["question"])
        expected = set()
        if code == key["entry"]:expected.add(p)
        if code == (key["backup_entry"] or key["off_route"]):expected.add(b)
        if code in key["x"]+key["y"]:expected.add(m)
        if code in key["y"]+key["z"]:expected.add(t)
        seen = {r for r,d in enumerate(view["evidence"]) if api.contains(code,d)}
        assert seen==expected
        for writer in seen:
            board = [dict(reader=writer,wave=1,value=code)]
            assert set(api.frontier(task.evidence,hands,board,2))==expected-{writer}
    first,_ = routes(view["evidence"][m])
    _,last = routes(view["evidence"][t])
    assert first == {k:key["y"][key["p"][j]] for j,k in enumerate(key["x"])}
    assert last == {k:key["z"][key["q"][j]] for j,k in enumerate(key["y"])}
    current = [dispatch(view["evidence"][r],key["customer"]) for r in (p,b)]
    chosen = max(x for x in current if x)
    assert chosen[1] == key["entry"]
    assert first[chosen[1]]==key["mid"] and last[key["mid"]]==key["answer"]
    assert bool(current[1]) == (kind!="exclusive")
    return tuple(first),tuple(last)


def run(api,item,omit=(),early=False):
    args = [(item,0,dict(triggered_relay=True,score_outcome=False))]
    row, = api.run_batch(Scripted(omit,early),args,16)
    assert row["em"] is row["f1"] is None
    return row


def example(api,case,reverse=False,flip=False,clock=False,check_all=True):
    kind,family,i,p,q,shift = case
    v,key = make(kind,family,i,p,q,reverse,shift,swap_surface=flip,swap_recency=clock)
    item = as_item(v,"opaque",task_type=api.TaskInput)
    left,right,m,t = (key[x] for x in ("primary","backup","mediator","terminal"))
    assert (left>right)==reverse
    assert key["entry"] == key["x"][i] and key["answer"] == key["z"][q[p[i]]]
    if kind=="misleading":
        assert key["backup_entry"] == key["x"][(i+shift)%3]
        assert key["primary_newer"]
    if kind in EQUAL:
        assert key["backup_entry"] == key["entry"]
    if kind=="unrelated":
        assert key["backup_entry"] not in key["x"]+key["y"]+key["z"]
    if check_all:
        order = assert_layout(api,v,key,item,kind)
        row = run(api,item)
        assert row["answer"] == key["answer"]
        first,second,third,last = row["waves"]
        assert not first["board_before"] and len(first["readers"])==16
        assert len(first["board"])==(1 if kind in ("exclusive","same_title") else 2)
        assert (first["readers"][max(left,right)]["check"]=="duplicate_pair") == (kind=="same_title")
        assert second["board"][-1]["reader"]==m and second["board"][-1]["value"]==key["mid"]
        assert third["board"][-1]["reader"]==t and third["board"][-1]["value"]==key["answer"]
        for layer in (second,third):
            posted = layer["board"][-1]
            assert posted["sentence"] in v["evidence"][posted["reader"]].splitlines()[1:]
        assert third["answerer"]["text"]=="MORE" and len(third["readers"])==1
        assert last["answerer"]["text"]=="ANSWER: "+key["answer"]
        for miss,want in [((right,),key["answer"]), ((left,right),None),
                          ((left,),key["answer"] if kind in EQUAL else
                           key["z"][q[p[(i+shift)%3]]] if kind=="misleading" else None)]:
            assert run(api,item,miss)["answer"]==want
        return v,key,order
    return v,key,None


def semantics(api):
    rng = random.getstate()
    permutations3 = tuple(permutations(range(3)))
    count = 0
    for kind in KINDS:
        by_index, by_row = Counter(), Counter()
        layouts = set()
        for i,p,q in product(range(3), permutations3, permutations3):
            for shift in ((1,2) if kind=="misleading" else (1,)):
                case = kind,7,i,p,q,shift
                v,key,order = example(api,case)
                rev,reverse,_ = example(api,case,reverse=True)
                a,b = key["primary"],key["backup"]
                assert reverse["primary"]==b and reverse["backup"]==a
                copies = list(v["evidence"])
                copies[a],copies[b] = copies[b],copies[a]
                assert rev == dict(question=v["question"],evidence=copies)
                assert reverse["answer"] == key["answer"]
                by_index[key["z"].index(key["answer"])] += 1
                by_row[order[1].index(key["mid"])] += 1
                layouts.add((v["question"],a,b,key["mediator"],key["terminal"],order,
                             key["primary_date"],key["backup_date"],tuple(key["x"]+key["y"]+key["z"])))
                count += 1
        assert len(layouts)==1 and len(by_index)==len(by_row)==3
        assert len(set(by_index.values()))==len(set(by_row.values()))==1

    for family,kind in product(range(12),KINDS):
        case = kind,family,0,(2,0,1),(0,2,1),1
        v,k,_ = example(api,case)
        assert v==make(*case[:5])[0]
        assert run(api,as_item(v,"opaque",task_type=api.TaskInput),early=True)["answer"] is None
        for flip,clock in product((False,True), (False,True) if kind in EQUAL else (False,)):
            w,z,_ = example(api,case,True,flip,clock)
            assert z["answer"] == k["answer"] and z["mid"] == k["mid"]
            if kind in EQUAL:
                mirror,_,_ = example(api,case,False,not flip,not clock,False)
                assert mirror == w  # hidden intervention source can change with identical text
            if kind=="misleading":
                # Counterfactual record reversal, now the other entry is current.
                # Masking dates must leave precisely the same articles and names.
                t = make(kind,family,1,case[3],case[4],False,2,swap_surface=not flip)[0]
                def masked(record):
                    return [re.sub(r"\d\d [A-Z][a-z]+ \d{4}","DATE",x) for x in record["evidence"]]
                assert masked(t)==masked(w)
    assert random.getstate()==rng
    return count


def negative(api):
    good = ["misleading",1,2,(0,1,2),(1,0,2),False,1]
    for position,bad in [(0,"unknown"), (1,-1), (1,True), (2,3), (3,(0,0,0)), (4,(1,0)),
                         (5,1), (6,0), (6,3)]:
        args = good[:]
        args[position] = bad
        try:
            make(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid argument accepted")
    view,labels=make(*good)
    for fn in (lambda:make(*good,swap_recency=True),
               lambda:as_item(dict(view,key=labels),"opaque",task_type=api.TaskInput)):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
    labels["x"].clear()
    assert view==make(*good)[0] and len(make(*good)[1]["x"])==3


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("use normal Python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT,help="pinned historical code/swarm directory")
    api = frozen(parser.parse_args().source)
    negative(api)
    n = semantics(api)
    assert n==648
    print("PASS: 648 symbolic worlds, both source orders, four first-wave interventions, "
          "12 surface families, scripted responses only")
