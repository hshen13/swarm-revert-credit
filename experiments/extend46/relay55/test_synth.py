"""Synthetic CPU tests. No real model, tokenizer, question or label."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import synth

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"relay51"))
from test_fixture import frozen,ROOT


def digest(x):
    return sha256(json.dumps(x,ensure_ascii=False,allow_nan=False,
                             sort_keys=True,separators=(",",":")).encode()).hexdigest()


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid probe accepted")


class Characters:
    """A transparent test double. This is not a native model preflight."""
    eos_token_id = 1

    def apply_chat_template(self,messages,**options):
        assert options==dict(tokenize=True,add_generation_prompt=True,return_dict=False,
                            enable_thinking=False)
        assert [m["role"] for m in messages]==["system","user"]
        return [3]+list(map(ord,messages[0]["content"]))+[4]+list(map(ord,messages[1]["content"]))+[5]

    def encode(self,text,*,add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord,text))

    def decode(self,ids,*,skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(map(chr,ids))


def audit(api):
    all_requests = {}
    def observe(script,indexed,width):
        assert width==16 and len(indexed)==8
        for item,ordinal,opt in indexed:
            assert not hasattr(item,"answers") and not item.policy_input().supporting
            assert ordinal==0 and opt["score_outcome"] is False
            assert opt["train_answerer"] is False and opt["triggered_relay"] is True
        def generate(requests):
            results = script.generate(requests)
            for q,r in zip(requests,results,strict=True):
                key = q.problem,q.action
                assert key not in all_requests
                all_requests[key] = q,r["text"]
            return results
        return api.run_batch(SimpleNamespace(generate=generate),indexed,width)

    tok = Characters()
    caps = api.READER_CAP,api.ANSWER_CAP
    rows = synth.build(SimpleNamespace(TaskInput=api.TaskInput,run_batch=observe),tok,[2,1],caps)
    assert len(all_requests)==8*21
    assert rows==json.loads(json.dumps(rows,allow_nan=False))==synth.build(api,tok,[2,1],caps)
    assert len(rows)==len({r["request_id"] for r in rows})==64
    assert len({r["prompt_sha256"] for r in rows})==64
    for role in ("source","other"):
        assert {r["slot"] for r in rows if r["role"]==role}==set(range(16))
    for i,r in enumerate(rows):
        q,text = all_requests[r["problem"],r["action"]]
        assert r["suffix"]==text and r["request_sha256"]==digest(asdict(q))
        assert r["problem"] not in q.text and r["request_id"] not in q.text
        assert r["prompt_ids"]==[3]+list(map(ord,q.system))+[4]+list(map(ord,q.text))+[5]
        assert r["completion_ids"]==list(map(ord,text))+[2] and r["stop_id"]==2
        assert r["seed"]==q.seed and r["episode"]==q.episode and r["cap"]==q.cap
        for key in ("prompt","completion"):
            assert r[key+"_tokens"]==len(r[key+"_ids"]) and r[key+"_sha256"]==digest(r[key+"_ids"])
        assert r["completion_tokens"]<=q.cap
        if q.action.endswith(":answerer"):
            assert r["slot"] is None and r["role"]=="answerer" and not q.adapter
        else:
            assert q.adapter and r["slot"]==int(q.action.rsplit(":",1)[1])
            assert r["role"]==("source" if r["slot"] in r["source_slots"] else "other")
        if i%8==0:
            assert Counter(x["role"] for x in rows[i:i+8])==dict(source=3,other=3,answerer=2)
    fields = ("request_id","role","slot","source_slots","prompt_tokens","completion_tokens",
              "prompt_sha256","completion_sha256")
    m = synth.manifest(rows)
    assert m==[{k:r[k] for k in fields} for r in rows]
    assert synth.digest(m)==digest(m)
    m[0]["source_slots"].reverse()
    assert m!=synth.manifest(rows)
    return rows


def invalid(api,rows):
    def build(tok,stops=(2,1),caps=(32,16)):
        return synth.build(api,tok,stops,caps)
    reject(lambda:build(Characters(),caps=(64,32)))
    for stops in ([],[1,1],[2],[-1,1],[False,1],[ord("V"),1]):
        reject(lambda:build(Characters(),stops))
    for name,value in [("decode",lambda *a,**kw:"drift"),("encode",lambda *a,**kw:[10]*33),
                       ("apply_chat_template",lambda *a,**kw:[10]*40960)]:
        tok = Characters()
        setattr(tok,name,value)
        reject(lambda:build(tok))
    reject(lambda:synth.manifest(rows[:-1]))
    reject(lambda:synth.manifest(rows[::-1]))
    for name,value in (("slot",False),("role","other"),("source_slots",[0,0]),
                       ("request_id","changed"),("prompt_ids",[10]),("completion_ids",[2]),
                       ("completion_tokens",3),("stop_id",1),("prompt_sha256","0"*64)):
        altered = deepcopy(rows)
        altered[0][name] = value
        reject(lambda:synth.manifest(altered))


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=ROOT,help="original pinned A13 source folder")
    source = cli.parse_args().source
    api = frozen(source)
    rows = audit(api)
    invalid(api,rows)
    # Cap sensitivity only. Change constants in a separate in-memory test
    # instance, without editing source or claiming to test a second model.
    wide = frozen(source)
    for name,limit in (("READER_CAP",64),("ANSWER_CAP",32)):
        setattr(wide,name,limit)
        wide.run_batch.__globals__[name] = limit
    assert synth.manifest(audit(wide))==synth.manifest(rows)
    print("PASS: 64 scripted probes, both cap settings, mock character tokenizer only",
          dict(Counter(r["role"] for r in rows)))


if __name__=="__main__":
    main()
