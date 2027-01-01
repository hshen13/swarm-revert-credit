"""CPU-only synthetic regression for the frozen A13 and the fixed-time control."""
import argparse
from collections import Counter
from dataclasses import asdict,replace
import json
from pathlib import Path
import sys

import fixed

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"relay52"))
from test_branches import ROOT,Recorder,as_item,audit,examples,frozen,hashed,make,reject


def calls(row):
    return row["audit52"]["calls"]


def verify(api,out,engine,items,pairs,ordinal,trained):
    assert tuple(out)==fixed.BRANCHES
    assert json.loads(json.dumps(out,allow_nan=False))==out
    # The original relay52 audit is defined on actual rounds. Remove only
    # empty stages in this separate view, preserving all calls and metadata.
    physical = {k:[dict(row,waves=[w for w in row["waves"] if w["readers"] or w["answerer"]])
                   for row in rows] for k,rows in out.items()}
    audit(physical,engine,items,pairs,ordinal,trained)
    for branch,rows in out.items():
        fresh = branch in ("factual","rerun")
        finals = []
        for row,item in zip(rows,items,strict=True):
            assert row["protocol"]=="fixed_readout_w4" and row["em"] is row["f1"] is None
            assert [w["wave"] for w in row["waves"]]==[1,2,3,4]
            task = item.policy_input()
            hands = task.policy_evidence_indices(16)
            board,scheduled = [],[]
            for n,wave in enumerate(row["waves"],1):
                assert wave["board_before"]==board
                if n<4:
                    assert wave["answerer"] is None and wave["final_answerer"] is False
                    slots = list(range(16)) if n==1 else api.frontier(task.evidence,hands,board,n)
                    assert [w["reader"] for w in wave["readers"]]==slots
                    if not slots or (n==1 and not fresh):
                        assert all(wave[f] is None for f in ("start","engine_end","task_end"))
                    if n>1 or fresh:
                        scheduled += [f"wave:{n}:reader:{slot}" for slot in slots]
                    for w in wave["readers"]:
                        assert w["triggers"]==api.reader_triggers(task.evidence,hands[w["reader"]],
                                                                 wave["board_before"],w["reader"],n)
                        if w["posted"]:
                            board.append(dict(w["card"],wave=n,share=w["reader"]))
                else:
                    assert wave["final_answerer"] is True and not wave["readers"]
                    assert wave["answerer"]["action"]=="wave:4:answerer"
                    scheduled.append(wave["answerer"]["action"])
                    assert row["answer"]==api.check_answer(wave["answerer"]["text"])
                    meta = calls(row)[-1]
                    target = api.answer_request(task,row["episode"],4,board,True,api.VALUE_PROMPTS,prime=True)
                    assert meta["request_sha256"]==hashed(asdict(replace(target,adapter=trained)))
                    assert meta["batch_size"]==len(items)
                    finals.append((meta["batch"],meta["position"]))
                assert wave["board"]==board
            assert [m["action"] for m in calls(row)]==scheduled
        if finals:
            assert finals==[(finals[0][0],i) for i in range(len(rows))]


def compare_ordinary(api,trained):
    # An unmodified frozen A13 scheduler is the oracle for every common
    # request. Compare the entire Request fingerprint, not merely the seed.
    refs,items,pairs = examples(api)
    items,pairs = items[:10],pairs[:10]
    kwargs = dict(ordinal=7,train_answerer=trained)
    natural = fixed.branches.run(api,Recorder(adapted=trained),items,pairs,**kwargs)
    e = Recorder(adapted=trained)
    control = fixed.run(api,e,items,pairs,**kwargs)
    verify(api,control,e,items,pairs,7,trained)
    counts = Counter()
    for branch in control:
        for i,(a,b) in enumerate(zip(natural[branch],control[branch],strict=True)):
            assert a["answer"]==b["answer"] and a["waves"][-1]["board"]==b["waves"][-1]["board"]
            assert a["audit52"]["suppressed"]==b["audit52"]["suppressed"]
            aa = {m["action"]:m for m in calls(a)}
            bb = {m["action"]:m for m in calls(b)}
            for name in aa.keys() & bb.keys():
                assert aa[name]["request_sha256"]==bb[name]["request_sha256"]
            counts["natural_calls"] += len(aa)
            counts["fixed_calls"] += len(bb)
            if len(a["waves"])==4:
                assert a["waves"][-1]["final_answerer"]
                assert aa.keys()-bb.keys()=={"wave:3:answerer"} and not bb.keys()-aa.keys()
                counts["reached_four"] += 1
            else:
                assert len(a["waves"])==2 and a["waves"][-1]["final_answerer"]
                assert aa.keys()-bb.keys()=={"wave:2:answerer"}
                assert bb.keys()-aa.keys()=={"wave:4:answerer"}
                assert aa["wave:2:answerer"]["seed"]!=bb["wave:4:answerer"]["seed"]
                counts["early_final"] += 1
            if branch=="drop_first_accepted" and refs[i][0]=="same_title":
                j,k = sorted(pairs[i])
                w = b["waves"][0]["readers"]
                assert w[j]["call"]==dict(action=f"wave:1:reader:{j}",text="NONE",suppressed=True)
                assert w[k]["posted"] and b["audit52"]["first_wave"][k]["source_check"]=="duplicate_pair"
                assert any(w["reader"]==j for w in b["waves"][1]["readers"])
    assert counts["early_final"] and counts["reached_four"]
    assert counts["natural_calls"]-counts["fixed_calls"]==counts["reached_four"]
    return counts


class Vary(Recorder):
    """Scripted interruptions. The answerer never sees the unobserved next wave."""
    def predict(self,r):
        if r.problem=="opaque0" and r.action=="wave:3:answerer":
            return "ANSWER: premature guess"
        if r.problem=="opaque3" and r.action.startswith("wave:2:reader"):
            return "NONE"
        if r.problem=="opaque4" and r.action=="wave:4:answerer":
            return "invalid answer"
        if r.problem=="opaque5" and r.action=="wave:4:answerer":
            return "MORE"
        return super().predict(r)


def interruptions(api):
    refs,items,pairs = examples(api)
    items,pairs = items[:6],pairs[:6]
    def engine():
        return Vary(silent={"opaque1"},corrupt={"opaque2"},adapted=True)
    natural = fixed.branches.run(api,engine(),items,pairs)
    e = engine()
    control = fixed.run(api,e,items,pairs)
    verify(api,control,e,items,pairs,0,False)
    a,b = natural["factual"],control["factual"]
    assert len(a[0]["waves"])==3 and a[0]["answer"]=="premature guess"
    assert len(b[0]["waves"][2]["readers"])>0 and b[0]["answer"]==refs[0][2]["answer"]
    assert len(calls(a[0]))<len(calls(b[0]))
    for i in (1,2):
        assert not b[i]["waves"][-1]["board"] and len(calls(b[i]))==17
        for phase in ("sham","drop_both","drop_first_accepted"):
            assert [m["action"] for m in calls(control[phase][i])]==["wave:4:answerer"]
    assert len(a[3]["waves"])==3 and a[3]["waves"][-1]["final_answerer"]
    assert b[3]["waves"][1]["readers"] and not b[3]["waves"][2]["readers"]
    assert b[4]["answer"] is b[5]["answer"] is None
    assert not b[4]["parsable"] and not b[5]["parsable"]


def later_frontier(api):
    # A synthetic document mentions every harbor, so any wave-3 harbor
    # triggers a fourth reader under natural A13. No true target is singled out.
    view,key = make("exclusive",20,1,[1,2,0],[2,1,0])
    other = next(i for i in range(16) if i not in [key[k] for k in ("primary","backup","mediator","terminal")])
    view["evidence"][other] = "Registry\n"+"\n".join("Harbor "+z+" handles cargo." for z in key["z"])
    items = [as_item(view,"opaque5",task_type=api.TaskInput)]
    pairs = [(key["primary"],key["backup"])]
    a = fixed.branches.run(api,Vary(),items,pairs)["factual"][0]
    e = Vary()
    control = fixed.run(api,e,items,pairs)
    verify(api,control,e,items,pairs,0,False)
    b = control["factual"][0]
    assert len(a["waves"])==5 and not a["waves"][3]["final_answerer"]
    assert any(w["reader"]==other for w in a["waves"][3]["readers"])
    assert b["waves"][3]["final_answerer"] and not b["waves"][3]["readers"]
    assert a["waves"][2]["board"]==b["waves"][2]["board"]
    fourth = next(m for m in calls(a) if m["action"]=="wave:4:answerer")
    assert fourth["seed"]==calls(b)[-1]["seed"]
    assert fourth["request_sha256"]!=calls(b)[-1]["request_sha256"]


def main():
    if not __debug__:
        raise RuntimeError("tests require assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=ROOT,help="pinned swarm source directory")
    api = frozen(cli.parse_args().source)
    counts = compare_ordinary(api,False)
    assert compare_ordinary(api,True)==counts
    interruptions(api)
    later_frontier(api)
    e = Recorder()
    verify(api,fixed.run(api,e,[],[]),e,[],[],0,False)
    _,items,pairs = examples(api)
    reject(lambda:fixed.run(api,e,items,pairs[:-1]))
    assert not e.transcript
    print("PASS: scripted A13 control, 10 synthetic items x 7 branches per adapter setting:",dict(counts))
    print("PASS: early reply, invalid reply, idle stages, uneven groups, fourth reader and empty input")


if __name__=="__main__":
    main()
