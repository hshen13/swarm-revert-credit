"""No model or benchmark data. Exercise batching, stop handling and tamper detection."""
from pathlib import Path
import json
import argparse
import sys
if sys.platform=="win32":
    import types
    sys.modules["resource"] = types.ModuleType("resource")
    sys.modules["fcntl"] = types.SimpleNamespace(LOCK_EX=0,flock=None)

from dev46 import Visible, Grouped, diagnostic, groups, load_runtime


class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):
        assert kwargs["enable_thinking"] is False
        return list(map(ord,"\n".join(x["content"] for x in messages)))

    def decode(self,ids,skip_special_tokens=False):
        return "".join(map(chr,ids))


class Engine:
    tokenizer = Tokenizer()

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
            new = list(map(ord,reply))+[1]
            calls.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,
                        cap=q.cap,thinking=False,adapter=False,temperature=.7,finish="stop",
                        prompt_ids=ids,completion_ids=new,text=reply,prompt_tokens=len(ids),
                        completion_tokens=len(new),cached_prompt_tokens=0,start=1.,end=2.,
                        sequence_start=1.,sequence_end=2.,wall_seconds=1.))
        return calls

def test(ds):
    dev = [Visible(f"{ds}:test{i}",f"Where was the founder of Pathway {i} born?",
                   (f"Pathway {i}\nDora founded Pathway {i}.","Dora\nDora was born in Linz.")) for i in range(50)]
    proxy = Grouped(Tokenizer(),[1],engine=Engine())
    rows,stats = diagnostic(proxy,dev)
    assert stats["parsable"]==50 and stats["nonempty"]==50 and stats["posted"]>50
    raw = json.loads(json.dumps(dict(stats=stats,rows=rows,calls=[c for g in proxy.records for c in g])))
    verify = Grouped(Tokenizer(),[1],saved=groups(raw))
    rows2,stats2 = diagnostic(verify,dev)
    assert raw["rows"]==rows2 and raw["stats"]==stats2
    assert all(row["answer"]=="Linz" for row in rows)
    raw["calls"][0]["text"] += "bad"
    try:
        diagnostic(Grouped(Tokenizer(),[1],saved=groups(raw)),dev)
    except AssertionError:
        print(ds,stats["submissions"],"replayed, tampering caught")
    else:
        raise AssertionError("text tampering not detected")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project",type=Path)
    args = parser.parse_args()
    load_runtime(args.project)
    for dataset in ("musique","hotpot","wiki"):
        test(dataset)
