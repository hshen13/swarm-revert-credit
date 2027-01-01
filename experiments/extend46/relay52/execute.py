"""Development-only A13 execution. Input contains views and routing, never grading keys."""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import zlib
from branches import check,run

@dataclass(frozen=True)
class Item:
    id:str
    question:str
    evidence:tuple
    _task:object

    def policy_input(self):
        return self._task

def bind(task_type,view,route):
    check(set(view)=={"id","question","evidence"} and set(route)=={"id","pair"},"public schema")
    k=view["id"]
    check(re.fullmatch("[0-9a-f]{32}",k) and k==route["id"],"assignment mismatch")
    q,docs=view["question"],tuple(view["evidence"])
    check(len(docs)==16 and all(type(x) is str and x and k not in x for x in (q,*docs)),"invalid text")
    def task(seq):
        return task_type(k,"T1",q,tuple(seq),())
    allocation=task(docs).policy_evidence_indices(16)
    check(len(allocation)==16 and all(len(x)==1 for x in allocation)
          and sorted(x[0] for x in allocation)==list(range(16)),"invalid deal")
    ordered=[None]*16
    for r,(idx,) in enumerate(allocation):
        ordered[idx]=docs[r]
    result=task(ordered)
    check(not result.supporting and result.policy_evidence_indices(16)==allocation,"unstable deal")
    return Item(k,q,result.evidence,result)

def verified(path,h):
    check(not path.is_symlink(),"symlink")
    data=path.read_bytes()
    check(sha256(data).hexdigest()==h,"input hash")
    return json.loads(data)

def execute(api,engine,public,out,commitment,*,batch_size=24):
    """Scripted development check only. Freeze the answerer. Keep all assignments in order."""
    check(type(batch_size) is int and 1<=batch_size<=64,"unsupported batch size")
    check(set(x.name for x in public.iterdir())=={"input.json","views.json","routing.json"},
          "unexpected generation file")
    plan=verified(public/"input.json",commitment)
    check(set(plan)=={"scope","n","views","routing"} and plan["scope"]=="development-only","wrong split")
    views=verified(public/"views.json",plan["views"])
    routing=verified(public/"routing.json",plan["routing"])
    check(len(views)==len(routing)==len({x["id"] for x in views})==plan["n"]==864,"coverage")
    items=[bind(api.TaskInput,v,r) for v,r in zip(views,routing,strict=True)]
    pairs=[r["pair"] for r in routing]
    out.mkdir()
    index=[]
    for start in range(0,len(items),batch_size):
        end=min(start+batch_size,len(items))
        rows=run(api,engine,items[start:end],pairs[start:end])
        raw=json.dumps(rows,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
        with (out/f"{start:04}.z").open("xb") as stream:
            stream.write(zlib.compress(raw,1))
        index.append(dict(start=start,end=end,sha256=sha256(raw).hexdigest()))
    record=dict(scope=plan["scope"],input_sha256=commitment,batch_size=batch_size,n=len(items),index=index)
    seal=(json.dumps(record,sort_keys=True,allow_nan=False)+"\n").encode()
    with (out/"seal.json").open("xb") as stream:
        stream.write(seal)
    return sha256(seal).hexdigest()
