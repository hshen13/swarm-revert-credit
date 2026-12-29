"""CPU-only tests of production weighting and independent re-scoring on synthetic inputs.
Run before or after patching. No imports of torch, vLLM or raw QA data.
"""
import argparse
import ast
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import string
from types import SimpleNamespace

from patch import CREDIT, CHECK, ORIGINAL, adapt, digest, install, require

DEPS = {
    "ours_a21": ("dca6170cf8ba6332dc73dd5f5688b49d771120ed07b635c6f7eeb9afb52219c4", {"aliases_on_board"}),
    "ours_v4_credit": ("891abc77d45e2cd6b9ea49bcd3b8e9adfaef96551cf9e0f2d9a6959ef49c5f29", {"reader_writes"}),
    "scoring": ("c90e483bacd0341950d18fe6875d9cb228a9c61b97a35f5ae659bbc1dae48f48", {"qa_normalize"}),
    "ours_a22": ("42a57c72a5a3770c8e5b32fc79c3e3e3775b77cd253592dc63a63407efe9ace8",
                  {"synchronized_reward","answerer_actions"}),
}


def load_cpu(root):
    if (root/"gate/manifest.json").is_file():
        install(root, root/"gate", False)
        src = {k:(root/k).read_bytes() for k in ORIGINAL}
    else:
        src = {k:adapt(k,(root/k).read_bytes()) for k in ORIGINAL}
    audit = {"__name__":"gate_audit"}
    exec(compile(src[CHECK],CHECK,"exec"),audit)
    ns = dict(GROUP_SIZE=4,fsum=math.fsum,defaultdict=defaultdict,re=re,string=string)

    def extract(data,names):
        body = []
        for node in ast.parse(data).body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                body.append(node)
            elif isinstance(node,ast.Assign) and getattr(node.targets[0],"id","") in names:
                body.append(node)
        require(len(body)==len(names), "missing tested implementation")
        exec(compile(ast.Module(body=body,type_ignores=[]),"<frozen-functions>","exec"),ns)
    for k,(sha,names) in DEPS.items():
        data = (root/f"code/swarm/{k}.py").read_bytes()
        require(sha==digest(data),"unexpected dependency "+k)
        extract(data,names)
    ns["a22"] = SimpleNamespace(answerer_actions=ns["answerer_actions"])
    ns["stage_d"] = SimpleNamespace(reader_writes=ns["reader_writes"])
    extract(src[CREDIT],{"GROUP_ARMS","UNGATED_ARMS","group_advantages","advantages"})
    assert "F-GP" in ns["GROUP_ARMS"] and "F-GP" not in ns["UNGATED_ARMS"]
    return ns["advantages"],SimpleNamespace(**audit)


def test(root):
    advantages, verifier = load_cpu(root)
    rows, factual, items, tasks, logs = [], {}, {}, {}, []
    for question in ("mixed","tied"):
        items[question] = SimpleNamespace(answers=["Paris"])
        tasks[question] = ({},["Paris"])
        for i,p in enumerate([.125,.25,.5,.75]):
            ep = question+str(i)
            has_answer = question=="mixed" and i in (0,2)
            board = [{"value":"Paris" if has_answer else "London"}] if i!=3 else []
            credit = p if has_answer else 0.
            factual[ep] = [p,credit]
            logs.append([math.log(p)])
            status = ["none","format","sentence_not_located","duplicate_value","value_equals_key","duplicate_pair"]
            if i!=3:
                status.insert(0,"posted")
            readers = [{"posted":kind=="posted","check":kind,"reader":j,
                        "call":{"action":f"wave:1:reader:{j}","episode":ep}} for j,kind in enumerate(status)]
            a = {"action":"wave:2:answerer","episode":ep}
            b = {"action":"wave:3:answerer","episode":ep}
            waves = [{"readers":readers,"wave":1,"board":board},
                     {"readers":[],"wave":2,"board":board,"answerer_samples":[a]},
                     {"readers":[],"wave":3,"board":board,"answerer_samples":[b]}]
            rows.append(dict(problem=question,episode=ep,waves=waves,em=1,answer="Paris"))
    score = {"factual":factual,"edits":[]}
    def flat(arm):
        return {(r["episode"],r["action"]):a for actions in advantages(arm,rows,items,score).values()
                for r,a in actions}
    gated, base = flat("F-GP"),flat("F-GS")
    assert gated.keys()==base.keys()
    for row in rows:
        ep = row["episode"]
        level = factual[ep][1]
        total = .625 if row["problem"]=="mixed" else 0.
        g = level - (total-level)/3
        for r in row["waves"][0]["readers"]:
            key = (ep,r["call"]["action"])
            assert base[key]==g and gated[key]==(g if r["posted"] else 0.)
        for key,val in [("wave:2:answerer",0.),("wave:3:answerer",int(level>0)-level)]:
            assert base[ep,key]==gated[ep,key]==val
    score["scoring"] = dict(log_scores=logs,score_paths=["eager_vllm"]*len(rows),
        eager_vllm_calls=[[{"prompt_suffix_log_likelihood":r[0]}] for r in logs],
        scorer_stack=dict(model_revision=verifier.REV,tokenizer_revision=verifier.REV,
            enable_prefix_caching=False,async_scheduling=False,batch_invariant=False,shrink_split_k=1,
            submission="pause_enqueue_resume",shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
            batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876"))
    summary = dict(seed_index=1,step=1,files={"scores.json":"test","advantages.json":"test"},
        credit=dict(reader_score="s_sync",answerer_score="s_sync",advantages={"sha256":"test"},
            scores={"path":"results/clean_train/F-GP-s1/update_1/scores.json","sha256":"test"}))
    def verify(data):
        return verifier.board_credit("F-GP",data,tasks,score,summary,verifier.PromptCheck(None))
    expected,report = verify(rows)
    assert gated.keys()==expected.keys()
    assert all(math.isclose(expected[key],val,abs_tol=1e-14) for key,val in gated.items())
    assert report["gate"]==dict(posted=6,silent=8,rejected=40,kept_nonzero=3,masked_nonzero=24)
    for field in ("posted","check"):
        damaged=deepcopy(rows)
        damaged[0]["waves"][0]["readers"][0][field] = False if field=="posted" else "none"
        try:
            verify(damaged)
        except ValueError as e:
            require("gate status drift" in str(e),str(e))
        else:
            raise AssertionError("inconsistent gate accepted")
    print(json.dumps({"cpu":"pass","synthetic":True,"gate":report["gate"],"weights_checked":len(gated)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path.cwd())
    args=parser.parse_args()
    require(__debug__,"run without -O")
    test(args.source.resolve())
