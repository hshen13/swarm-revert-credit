"""Paired development execution and exact CPU replay. This module never loads scoring keys."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys,zlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"relay52"))
from branches import check,digest,BRANCHES,run as natural
from execute import bind
from engine53 import Grouped
from fixed import run as fixed

PROTOCOLS={"natural":natural,"fixed_readout_w4":fixed}
INPUT="aa4ea281680d3e5be587384f3ddec9302f3838e0b0423bf717a7815b163a9ed8"
COSTS=("prompt_tokens","completion_tokens","cached_prompt_tokens","uncached_prompt_tokens",
       "total_tokens","uncached_tokens")
def h(raw):return sha256(raw).hexdigest()

def assignments(api):
    b=(HERE.parent/"prompt52/visible.z").read_bytes()
    check(h(b)=="34d22593fc9d94a7d92978418d4167a647bae02b27f4964102e2d262559c73cd","development projection")
    files=json.loads(zlib.decompress(b))
    check(set(files)=={"input.json","views.json","routing.json"},"unexpected input")
    def read(name,checksum):
        raw=files[name+".json"].encode()
        check(h(raw)==checksum,"altered assignment")
        return json.loads(raw)
    meta=read("input",INPUT)
    views=read("views",meta["views"])
    controls=read("routing",meta["routing"])
    check(meta["scope"]=="development-only" and meta["n"]==len(views)==len(controls)==864 and
          len({v["id"] for v in views})==864,"incomplete assignment")
    items=[bind(api.TaskInput,v,c) for v,c in zip(views,controls,strict=True)]
    return items,[x["pair"] for x in controls]

def account(rows,archive):
    total=Counter()
    parts={}
    seen=set()
    for branch in BRANCHES:
        charge=Counter()
        for row in rows[branch]:
            for call in row["audit52"]["calls"]:
                x=call["response"]
                check(x["request"]==call["request_sha256"] and x["request_id"] not in seen and
                      x["position"]==call["position"] and x["problem"]==row["problem"],"call attribution")
                seen.add(x["request_id"])
                charge.update({k:x[k] for k in COSTS})
                charge.update(calls=1,cut=int(x["finish"]=="length"),adapted_calls=int(x["adapter"]))
        parts[branch]=dict(charge)
        total.update(charge)
    check(len(seen)==archive["stats"]["calls"] and all(archive["stats"][k]==v for k,v in total.items()),
          "branch accounting")
    return parts

def cycle(api,items,pairs,protocol,tokenizer,stops,mode,caps,*,engine=None,saved=None):
    check(protocol in PROTOCOLS,"answer schedule")
    runner=Grouped(tokenizer,stops,mode,engine=engine,saved=saved,caps=caps)
    rows=PROTOCOLS[protocol](api,runner,items,pairs,train_answerer=(mode=="both"))
    record=runner.finish()
    charge=account(rows,record)
    return rows,record,charge

def payload(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False)+"\n").encode()

def save(p,raw):
    with p.open("xb") as f:f.write(raw)
    return h(raw)

def run(api,tokenizer,stops,mode,caps,engine,out,*,stack,n=864,batch=24):
    """Immutable development inputs. The 48-case path is strictly a scripted integration check."""
    check((n,batch) in ((864,24),(48,24)) and (n==864 or stack.get("scripted") is True),"development schedule")
    check(stack.get("scripted") is True or (stack.get("scripted") is False and stack.get("inference_stack")
            and stack.get("model_revision") and (mode=="base" or stack.get("adapter_sha256"))),"engine identity")
    items,pairs=assignments(api)
    out.mkdir()
    meta=dict(scope="development-only",input=INPUT,n=n,batch=batch,mode=mode,caps=list(caps),
              stops=list(stops),stack=stack,records=[])
    for start in range(0,n,batch):
        for protocol in PROTOCOLS:
            sl=slice(start,start+batch)
            rows,arc,cost=cycle(api,items[sl],pairs[sl],protocol,tokenizer,stops,mode,caps,engine=engine)
            data=zlib.compress(payload(arc),1)
            file=f"{start:04}-{protocol}.z"
            meta["records"].append(dict(start=start,protocol=protocol,file=file,sha256=save(out/file,data),
                                        archive=arc["sha256"],rows=digest(rows),cost=cost))
    return save(out/"seal.json",payload(meta))

def replay(api,tokenizer,stops,mode,caps,out,seal,*,stack,n=864,batch=24):
    raw=(out/"seal.json").read_bytes()
    check(h(raw)==seal,"seal mismatch")
    meta=json.loads(raw)
    expected=dict(scope="development-only",input=INPUT,n=n,batch=batch,mode=mode,caps=list(caps),
                  stops=list(stops),stack=stack)
    check({k:v for k,v in meta.items() if k!="records"}==expected,"settings mismatch")
    records=meta["records"]
    check([(r["start"],r["protocol"],r["file"]) for r in records]==[
         (s,p,f"{s:04}-{p}.z") for s in range(0,n,batch) for p in PROTOCOLS],"record coverage")
    check(set(p.name for p in out.iterdir())=={"seal.json",*(r["file"] for r in records)},"file coverage")
    for r in records:
        p=out/r["file"]
        check(p.is_file() and not p.is_symlink() and h(p.read_bytes())==r["sha256"],"incomplete batch")
    items,pairs=assignments(api)
    for r in records:
        raw=(out/r["file"]).read_bytes()
        check(h(raw)==r["sha256"],"changed batch")
        saved=json.loads(zlib.decompress(raw))
        check(saved["sha256"]==r["archive"],"wrong response archive")
        start=r["start"]
        sl=slice(start,start+batch)
        rows,archive,cost=cycle(api,items[sl],pairs[sl],r["protocol"],tokenizer,stops,mode,caps,saved=saved)
        check(digest(rows)==r["rows"] and cost==r["cost"] and archive==saved,"replay differs")
        yield start,r["protocol"],rows,cost
