"""Offline roundtrip of a complete blinded integration subset, followed by separate scoring."""
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory

import test_engine53 as stub
from execute53 import HERE,INPUT,PROTOCOLS,BRANCHES,run,replay,digest,h
from check_native53 import Simulated
from score53 import score
sys.path.insert(0,str(HERE.parent/"relay51"))
from test_fixture import frozen,ROOT

class Toy(stub.Tokenizer):
    def encode(self,txt,add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord,txt))

def bad(fn):
    try:fn()
    except ValueError:return
    raise AssertionError("bad evidence accepted")

def test(mode):
    api=frozen(ROOT)
    tok=Toy()
    common=dict(stack=dict(scripted=True,tokenizer="offline-toy"),n=48,batch=24)
    args=api,tok,stub.STOPS,mode,(32,16)
    with TemporaryDirectory() as temp:
        base=Path(temp)
        p=base/"pred"
        seal=run(*args,Simulated(tok,stub.STOPS,mode),p,**common)
        bad(lambda:list(replay(*args,p,"0"*64,**common)))
        rows={k:{a:[] for a in BRANCHES} for k in PROTOCOLS}
        traces=[]
        for start,protocol,part,cost in replay(*args,p,seal,**common):
            for a in BRANCHES:
                rows[protocol][a].extend(part[a])
                calls=[m["response"] for r in part[a] for m in r["audit52"]["calls"]]
                assert len(calls)==cost[a]["calls"]
                assert all(c["adapter"]==(mode=="both" or mode=="reader" and ":reader:" in c["action"])
                           for c in calls)
                for r in part[a]:
                    traces.append([protocol,a,r["problem"],[(x["action"],x["seed"],x["response"]["text"])
                                              for x in r["audit52"]["calls"]]])
        # Check refusal of tampered compressed records before releasing a single batch.
        last=p/"0024-fixed_readout_w4.z"
        last.write_bytes(last.read_bytes()+b"x")
        bad(lambda:next(replay(*args,p,seal,**common)))
        trace=digest(traces)
        for label in ("qwen","mini"):
            rec=json.loads((HERE.parent/f"evidence/relay53/{label}.json").read_bytes())
            assert rec["simulation"]["trace"]==trace
            assert rec["manifest"]==h((HERE/"native.sha256").read_bytes())
        # After replay of both schedules and verification of the server trace.
        from prepare import prepare
        key=base/"key"
        ref=json.loads((HERE.parent/"relay52/SMOKE.json").read_bytes())
        proof=prepare(base/"public",key)["commitment"]
        assert proof==ref["commitment"] and proof["input_sha256"]==INPUT
        raw=(key/"keys.json").read_bytes()
        assert h(raw)==proof["keys_sha256"]
        assignments=json.loads(raw)[:48]
        marks={}
        for protocol,part in rows.items():
            d=score(part,assignments,protocol=protocol)
            g=d["groups"]["all"]
            assert g["n"]==48
            assert g["branches"]["factual"]["counts"]["em"]==48
            assert g["branches"]["drop_both"]["counts"]["em"]==0
            marks[protocol]=[g["branches"][k]["counts"]["em"] for k in BRANCHES]
            assert sum(v["actual_calls"] for v in g["branches"].values())==rec["simulation"]["counts"][protocol]["calls"]
            bad(lambda:score(part,assignments[::-1],protocol=protocol))
            bad(lambda:score(part,assignments,protocol=next(p for p in PROTOCOLS if p!=protocol)))
        assert len(set(map(tuple,marks.values())))==1
        print(mode,trace,seal,marks["natural"])

if __name__=="__main__":
    if not __debug__:raise RuntimeError("use normal Python")
    for policy in ("base","reader","both"):test(policy)
