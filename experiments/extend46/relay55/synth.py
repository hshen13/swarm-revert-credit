"""Synthetic, teacher-forced suffix probes. No data files, model or sampling.

Pass a frozen A13 namespace exposing TaskInput and run_batch, and the exact
native tokenizer and native_stops list. Build both backends' probes once.
Score each completion_ids vector in full, including its final native stop.
These probes do not estimate answer quality or predict collaboration.
"""
from collections import Counter
from dataclasses import asdict
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from types import SimpleNamespace


def _helpers():
    path = Path(__file__).resolve().parents[1]/"relay53"/"engine53.py"
    spec = spec_from_file_location("_synth55_native",path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_native = _helpers()
check,digest,native_stops = _native.check,_native.digest,_native.native_stops
FIELDS = ("request_id","role","slot","source_slots","prompt_tokens","completion_tokens",
          "prompt_sha256","completion_sha256")
CASES = (
    ("Meadow","Scarlet","Atlas","Zinc"),
    ("Harbor","Indigo","Luna","Silver"),
    ("Summit","Ivory","Orion","Copper"),
    ("Bridge","Emerald","Nova","Iron"),
    ("Grove","Amber","Lyra","Gold"),
    ("Ridge","Violet","Vega","Nickel"),
    ("Plaza","Cobalt","Sirius","Tin"),
    ("Garden","Crimson","Delta","Lead"),
)


def _plan(n):
    # Across the eight independent scenes every slot serves in both roles.
    # Order interleaves answerers with readers in every eight-request block.
    a,b = n,n+8
    other = (n+4)%8
    middle,last = (n+1)%8,8+(n+2)%8
    _,tag,locker,material = CASES[n]
    return (
        (1,a,"VALUE: "+tag),
        (1,other,"NONE"),
        (1,b,"VALUE: "+tag),
        (2,b,"NONE"),
        (2,middle,"VALUE: "+locker),
        (3,None,"MORE"),
        (3,last,"VALUE: "+material),
        (4,None,"ANSWER: "+material),
    )


def _action(wave,slot):
    return f"wave:{wave}:"+("answerer" if slot is None else f"reader:{slot}")


def _case(api,n):
    sample,tag,locker,material = CASES[n]
    problem = digest(["archive-probe",n])[:32]
    question = (f"Which material is stored for the {sample} sample? "
                "Follow its tag to a locker and report the material inside.")
    docs = [f"Inventory log\nCabinet {i+1} contains blank forms." for i in range(16)]
    a,b,mid,last = [_plan(n)[j][1] for j in (0,2,4,6)]
    docs[a] = f"Sample register\nThe {sample} sample carries the {tag} tag."
    docs[b] = f"Sample register\nThe tag attached to the {sample} sample is {tag}."
    docs[mid] = f"Locker index\nThe {tag} tag designates locker {locker}."
    docs[last] = f"Storage record\nLocker {locker} contains {material}."
    def task(evidence):
        return api.TaskInput(problem,"T1",question,tuple(evidence),())
    hands = task(docs).policy_evidence_indices(16)
    check(len(hands)==16 and all(len(hand)==1 for hand in hands)
          and sorted(hand[0] for hand in hands)==list(range(16)),"unexpected A13 deal")
    by_paragraph = [None]*16
    for slot,(paragraph,) in enumerate(hands):
        by_paragraph[paragraph] = docs[slot]
    visible = task(by_paragraph)
    check(not visible.supporting and visible.policy_evidence_indices(16)==hands,"unstable deal")
    return SimpleNamespace(id=problem,policy_input=lambda:visible)


class _Script:
    """Drive only the frozen scheduler. No fabricated token or model scores."""
    def __init__(self,items):
        self.calls = {}
        self.replies = {}
        for n,item in enumerate(items):
            expected = {_action(1,j):"NONE" for j in range(16)}
            expected.update({_action(w,s):text for w,s,text in _plan(n)})
            self.replies.update({(item.id,a):text for a,text in expected.items()})

    def generate(self,requests):
        results = []
        for req in requests:
            key = req.problem,req.action
            check(key in self.replies and key not in self.calls,"unexpected template or repeated request")
            self.calls[key] = req
            # The protocol requires clock fields internally. They are not
            # exported, and no timing or generation cost is inferred.
            results.append(dict(text=self.replies[key],action=req.action,start=0.,end=0.,
                                cap=req.cap,seed=req.seed,thinking=False,temperature=.7))
        return results


def _requests(api):
    items = [_case(api,n) for n in range(len(CASES))]
    script = _Script(items)
    indexed = [(it,0,dict(train_answerer=False,triggered_relay=True,score_outcome=False))
               for it in items]
    rows = api.run_batch(script,indexed,16)
    check(script.calls.keys()==script.replies.keys(),"incomplete A13 route")
    for n,(item,row) in enumerate(zip(items,rows,strict=True)):
        waves = row["waves"]
        check(row["problem"]==item.id and row["em"] is row["f1"] is None and len(waves)==4
              and waves[-1]["final_answerer"] and row["answer"]==CASES[n][3]
              and [c["value"] for c in waves[-1]["board"]]==list(CASES[n][1:])
              and waves[0]["readers"][n+8]["check"]=="duplicate_pair","synthetic path drift")
        for w,slot,suffix in _plan(n):
            q = script.calls[item.id,_action(w,slot)]
            check(q.problem not in q.text,"identifier in rendered question")
            yield q,suffix


def _identity(i):
    n,j = divmod(i,8)
    wave,slot,text = _plan(n)[j]
    pair = [n,n+8]
    role = "answerer" if slot is None else "source" if slot in pair else "other"
    return dict(request_id=f"s55-{i:02d}",role=role,slot=slot,source_slots=pair,
                action=_action(wave,slot),suffix=text)


def _tokens(ids):
    return isinstance(ids,list) and ids and all(type(x) is int and x>=0 for x in ids)


def build(api,tokenizer,stops,caps=(32,16)):
    """Return the ordered 64 probes. Caps must match the actual frozen tree."""
    stops = list(stops)
    eos = getattr(tokenizer,"eos_token_id",None)
    check(_tokens(stops) and len(set(stops))==len(stops) and (eos is None or eos in stops),
          "invalid native stop list")
    check(tuple(caps) in ((32,16),(64,32)) and all(type(c) is int for c in caps),"invalid caps")
    limits = dict(zip(("reader","answerer"),caps,strict=True))
    probes = []
    for i,(q,suffix) in enumerate(_requests(api)):
        role = _native.check_request(q,"reader",limits)
        identity = _identity(i)
        check(q.action==identity["action"] and suffix==identity["suffix"]
              and (role=="answerer")== (identity["role"]=="answerer"),"probe ordering")
        prompt = _native.render(tokenizer,q)
        body = list(tokenizer.encode(suffix,add_special_tokens=False))
        check(_tokens(body) and not set(body).intersection(stops) and len(body)+1<=q.cap,
              "invalid suffix or cap exceeded")
        check(tokenizer.decode(body,skip_special_tokens=False)==suffix,"non-roundtripping suffix")
        completion = body+[stops[0]]
        probes.append(dict(**identity,problem=q.problem,episode=q.episode,seed=q.seed,
                           cap=q.cap,stop_id=stops[0],request_sha256=digest(asdict(q)),
                           prompt_ids=prompt,completion_ids=completion,
                           prompt_tokens=len(prompt),completion_tokens=len(completion),
                           prompt_sha256=digest(prompt),completion_sha256=digest(completion)))
    manifest(probes)
    return probes


def manifest(rows):
    """Project to the eight activation.audit fields in submission order."""
    check(isinstance(rows,list) and len(rows)==64,"expected exactly 64 ordered probes")
    out = []
    for i,r in enumerate(rows):
        check(all(digest(v)==digest(r[k]) for k,v in _identity(i).items()),"probe identity or order drift")
        for key in ("prompt","completion"):
            ids = r[key+"_ids"]
            count = r[key+"_tokens"]
            check(_tokens(ids) and type(count) is int and count==len(ids)
                  and digest(ids)==r[key+"_sha256"],"token vector drift")
        check(type(r["stop_id"]) is int and r["completion_ids"][-1]==r["stop_id"]
              and r["stop_id"] not in r["completion_ids"][:-1]
              and 1<r["completion_tokens"]<=r["cap"]
              and r["prompt_tokens"]+r["cap"]<=_native.MAX_CONTEXT,"invalid completion boundary")
        out.append({k:list(r[k]) if k=="source_slots" else r[k] for k in FIELDS})
    check(Counter(r["role"] for r in out)==dict(source=24,other=24,answerer=16),"role mix")
    check(len({r["prompt_sha256"] for r in out})==64,"duplicate rendered prompt")
    return out
