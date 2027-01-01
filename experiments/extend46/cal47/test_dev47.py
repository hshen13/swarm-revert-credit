"""No model or benchmark data. Exercise batching, stop handling and tamper detection."""
from pathlib import Path
import json
import argparse
import sys
if sys.platform=="win32":
    import types
    sys.modules["resource"] = types.ModuleType("resource")
    sys.modules["fcntl"] = types.SimpleNamespace(LOCK_EX=0,flock=None)

from dataclasses import replace
from dev47 import CAPS, calibrate, Visible, Grouped, diagnostic, groups, load_runtime


class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):
        assert kwargs["enable_thinking"] is False
        return list(map(ord,"\n".join(x["content"] for x in messages)))

    def decode(self,ids,skip_special_tokens=False):
        return "".join(map(chr,ids))


class Engine:
    tokenizer = Tokenizer()

    def __init__(self,stops):
        self.eos = stops[-1]

    def generate(self,reqs,temperature):
        from swarm.runtime import prompt_ids
        assert len(reqs)>0 and temperature==.7
        calls = []
        for q in reqs:
            ids = prompt_ids(self.tokenizer,q.text,False,system=q.system)
            if q.action.endswith("answerer"):
                reply = "ANSWER: Linz"
            elif "Dora founded" in q.text and "Your evidence:\nPathway" in q.text:
                reply = "VALUE: Dora"
            elif "Dora was born" in q.text and "Your evidence mentions" in q.text:
                reply = "VALUE: Linz"
            else:
                reply = "NONE"
            assert q.cap==CAPS[q.action.split(":")[2]]
            cut = q.problem.endswith(":test0") and q.action.split(":")[2]=="answerer"
            cut |= q.problem.endswith(":test0") and q.action=="wave:1:reader:0"
            if cut:
                reply = "x"*q.cap
            new = list(map(ord,reply))+([] if cut else [self.eos])
            calls.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,
                        cap=q.cap,thinking=False,adapter=False,temperature=.7,finish="length" if cut else "stop",
                        prompt_ids=ids,completion_ids=new,text=reply,prompt_tokens=len(ids),
                        completion_tokens=len(new),cached_prompt_tokens=0,start=1.,end=2.,
                        sequence_start=1.,sequence_end=2.,wall_seconds=1.))
        return calls

def test(ds,model,stops):
    from swarm.ours_a13_relay import episode
    dev = [Visible(f"{ds}:test{i}",f"Where was the founder of Pathway {i} born?",
                   (f"Pathway {i}\nDora founded Pathway {i}.","Dora\nDora was born in Linz.")) for i in range(50)]
    initial = next(episode(dev[0],16,triggered_relay=True,score_outcome=False))
    assert len(initial)==16
    assert all(q.cap==32 and calibrate(q)==replace(q,cap=64) for q in initial)
    proxy = Grouped(Tokenizer(),stops,engine=Engine(stops))
    rows,stats = diagnostic(proxy,dev)
    assert stats["parsable"]==49 and stats["nonempty"]>=49 and stats["posted"]>50
    assert stats["requests"]["reader_cut"]==stats["requests"]["answerer_cut"]==1
    raw = json.loads(json.dumps(dict(stats=stats,rows=rows,calls=[c for g in proxy.records for c in g])))
    verify = Grouped(Tokenizer(),stops,saved=groups(raw))
    rows2,stats2 = diagnostic(verify,dev)
    assert raw["rows"]==rows2 and raw["stats"]==stats2
    assert all(row["answer"]=="Linz" for row in rows[1:])
    assert rows[0]["answer"] is None
    assert {c["completion_tokens"] for c in raw["calls"] if c["finish"]=="length"}=={64,32}
    for key,bad in (("text","bad"),("cap",32),("input_hash","x"),("request","y"),("seed",1)):
        old = raw["calls"][0][key]
        assert old!=bad
        raw["calls"][0][key] = bad
        try:
            diagnostic(Grouped(Tokenizer(),stops,saved=groups(raw)),dev)
        except AssertionError:
            pass
        else:
            raise AssertionError("undetected change to "+key)
        raw["calls"][0][key] = old
    print(ds,model,stats["submissions"],"synthetic stop/length, replay and tamper checks passed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project",type=Path)
    args = parser.parse_args()
    load_runtime(args.project)
    for dataset in ("musique","hotpot","wiki"):
        for name,eos in (("qwen-toy",[901,902]),("mini-toy",[1,130073])):
            test(dataset,name,eos)
