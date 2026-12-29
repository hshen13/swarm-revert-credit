"""CPU tests of repaired training queries, credit, and independent trace replay.

Use --source <frozen-runtime> before installation or run from qa after patching.
Use --reference <residual/audit_branches.py> locally for the archived differential test.
"""
import argparse
import ast
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import string
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from patch import ADD, CHECK, CREDIT, ORIGINAL, HERE, adapt, digest, install, require


def extract(src, names, ns):
    nodes = []
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            nodes.append(n)
        elif isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names:
            nodes.append(n)
    require(len(nodes) == len(names), "missing test targets "+str(names))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pinned-functions>", "exec"), ns)


def load_cpu(root, reference):
    if (root/"repair/manifest.json").exists():
        require(HERE == root/"repair", "installed test must run from this copy")
        install(root,False)
        src = {k:(root/k).read_bytes() for k in [*ORIGINAL,ADD]}
    else:
        src = {k:adapt(k,(root/k).read_bytes()) for k in ORIGINAL}
        src[ADD] = (HERE/"substitute.py").read_bytes()
    verify = {"__name__":"independent_repair_audit"}
    exec(compile(src[CHECK],CHECK,"exec"),verify)
    verifier = SimpleNamespace(**verify)
    ns = dict(defaultdict=defaultdict, re=re, string=string, dataclass=dataclass,
              sha256=hashlib.sha256, json=json, exp=math.exp, fsum=math.fsum, GROUP_SIZE=4)
    for k, functions in [
        ("scoring", {"qa_normalize"}),
        ("ours_v4", {"Sentence","VALUE_CARD","SENTENCES","sentences","contains","repeated_value","check_card"}),
        ("ours_a21", {"trigger_parents","cone","candidate","aliases_on_board"}),
        ("ours_v4_credit", {"reader_writes"}),
        ("ours_a22", {"synchronized_reward","answerer_actions"}),
        ("ours_a21_response", {"sync_query","probabilities","board_queries"}),
    ]:
        extract(src["code/swarm/"+k+".py"],functions,ns)
    old_queries = ns["board_queries"]
    ns["stage_d"] = SimpleNamespace(reader_writes=ns["reader_writes"])
    ns["law"] = SimpleNamespace(cone=ns["cone"], candidate=ns["candidate"],
                                aliases_on_board=ns["aliases_on_board"],
                                stage_d=ns["stage_d"], request_ids=lambda t,request:request)
    ns["a22"] = SimpleNamespace(answerer_actions=ns["answerer_actions"])
    ns["final_board_request"] = lambda item, row, cards: cards
    extract(src[ADD],{"DUPLICATE","digest","key","substitute","repair_queries","repair_counts"},ns)
    extract(src[CREDIT],{"score_boards","GROUP_ARMS","UNGATED_ARMS","advantages","prepare_credit"},ns)
    legacy = None
    if reference:
        data = reference.read_bytes()
        require(digest(data) == "661e396e4a99100c32ad862665487992a9dd4e52dea6b32845510e7a2939b5d6",
                "unexpected reference diagnostic")
        oracle = {**ns,"check":require}
        extract(data,{"DUP","key","layers","validator","legacy_dup","edit_boards"},oracle)
        legacy = oracle["edit_boards"]
    return ns,verifier,old_queries,legacy


def example(v, ident, docs, responses):
    """Build actual 16-reader routing with independent validator and synthetic calls."""
    q = dict(id=ident, question="Which city?", evidence=["Blank\nNothing useful."]*16)
    hands = v.hands_for(q)
    for j, doc in docs.items():
        q["evidence"][hands[j][0]] = doc
    task = SimpleNamespace(question=q["question"],evidence=q["evidence"],supporting=(),
                           policy_evidence_indices=lambda width:hands)
    aliases = ["Paris"]
    item = SimpleNamespace(policy_input=lambda:task,answers=aliases,question=q["question"])
    ep = "epoch-"+ident
    def call(role, text):
        action = f"wave:{wave}:"+role
        return dict(text=text,episode=ep,action=action,cap=16 if role=="answerer" else 32,
                    seed=v.stable(v.SEED,ep,action),temperature=.7,thinking=False,completion_tokens=1,
                    completion_ids=[7],sample_logprobs=[-1.],prompt_ids=[1],prompt_tokens=1,cached_prompt_tokens=0)
    waves,board=[],[]
    for wave in range(1,6):
        triggers = [v.triggers(board,wave,j,h,q["evidence"]) for j,h in enumerate(hands)]
        slots = [j for j in range(16) if wave == 1 or triggers[j]]
        final = not slots or wave==5
        answerer = call("answerer","ANSWER: Paris" if final else "MORE") if wave>=3 or final else None
        readers,new=[],[]
        for r in slots if not final else []:
            text=responses.get((wave,r),"NONE")
            c = call("reader:"+str(r), text)
            status,raw = v.card(text,r,hands[r],q["evidence"],board,new)
            posted = status=="posted"
            if posted:
                new.append(dict(raw,wave=wave,share=r))
            readers.append(dict(reader=r,share=r,call=c,posted=posted,check=status,card=raw,used=True,
                                triggers=triggers[r],share_chars=len(q["evidence"][hands[r][0]])))
        waves.append(dict(wave=wave,board_before=board,board=board+new,readers=readers,answerer=answerer,
                          final_answerer=final,answerer_samples=[answerer] if answerer else []))
        board=board+new
        if final:
            break
    row = dict(episode=ep,problem=ident,waves=waves,answer="Paris",em=1,f1=1,parsable=True,share_count=16)
    v.route(v.factual_calls(row),q,aliases,ep,0,hands,row=row,prompts=v.PromptCheck(None))
    return row,item,(q,aliases)


def examples(v):
    yield example(v, "cascade", {
        0:"Capital\nParis is populous.", 1:"Place\nBridge is old.",
        2:"Index\nParis is near Bridge.", 3:"Road\nParis is beautiful.",
        4:"Park\nBridge is green.", 5:"Paris\nParis and Bridge.",
        6:"Oak\nParis and Willow.", 7:"Nara\nParis Bridge Kyoto.",
        8:"Birch\nWillow and Lyon.", 9:"Grove\nLyon Cordoba.",
        10:"Index\nParis on Bridge.", 11:"Guide\nParis and Bridge."},
        {(1,0):"VALUE: Paris",(1,1):"VALUE: Bridge",(2,2):"VALUE: Paris",(2,3):"VALUE: Paris",
         (2,4):"VALUE: Paris",(2,5):"VALUE: Paris",(2,6):"VALUE: Willow",(2,7):"VALUE: Kyoto",
         (3,8):"VALUE: Lyon",(4,9):"VALUE: Cordoba",(2,10):"VALUE: Paris",(2,11):"VALUE: Paris"})
    yield example(v, "pair", {0:"City\nParis.",1:"City\nParis after 1990.",2:"City\nParis today."},
                  {(1,0):"VALUE: Paris",(1,1):"VALUE: Paris",(1,2):"VALUE: Paris"})
    yield example(v, "empty", {},{})
    yield example(v, "none", {0:"City\nParis."}, {(1,0):"VALUE: Paris"})
    rng=random.Random(870283)
    words=["Paris","Bridge","Kyoto","Lyon","Willow","Cordoba","Sigma","West","Delta","Swan","Oak"]
    for i in range(20):
        coverage=[rng.sample(words,4) for _ in range(16)]
        docs={j:"Title"+str(j%4)+"\n"+" ".join(lst)+"." for j,lst in enumerate(coverage)}
        actions={(w,j):rng.choice(["NONE","bad","VALUE: "+rng.choice(words)]+["VALUE: "+k for k in lst])
                 for w in range(1,5) for j,lst in enumerate(coverage)}
        yield example(v,"draw"+str(i),docs,actions)


def test(root, reference):
    ns,v,old_queries,legacy=load_cpu(root,reference)
    xs=list(examples(v))
    rows=[x[0] for x in xs]
    items={r["problem"]:i for r,i,_ in xs}
    tasks={r["problem"]:q for r,_,q in xs}
    tokenizer=SimpleNamespace(encode=lambda text,add_special_tokens:list(text.encode()))
    kwargs=dict(include_empty_factual=True,include_edits=True,card_only=False)
    pristine=deepcopy(rows)
    q0,b0,e0,h0=old_queries(tokenizer,rows,items,**kwargs)
    queries,boards,edits,shared=ns["board_queries"](tokenizer,rows,items,**kwargs)
    def additions(data, ex):
        return ns["repair_queries"](tokenizer,data,ex,*old_queries(tokenizer,data,ex,**kwargs)[2:])
    extra,diagnostics,traces=additions(rows,items)
    assert boards==b0 and e0.keys()==edits.keys() and shared==h0 and rows==pristine
    assert queries==q0 and len(extra)==len(diagnostics) and len(q0)==len(rows)+len(edits)
    changed=0
    for row,item,_ in xs:
        ep=row["episode"]
        for c in row["waves"][-1]["board"]:
            slot=c["wave"],c["reader"]
            action=(ep,*slot)
            trace=traces[action]
            index=edits[action][0]
            old=q0[index][0]["prompt_ids"]
            new=extra[diagnostics[action][0]][0]["prompt_ids"] if action in diagnostics else old
            assert trace["erased_sha256"]==v.digest(old) and trace["repaired_sha256"]==v.digest(new)
            assert bool(trace["inserted"])==(new!=old)
            assert (action in diagnostics)==bool(trace["inserted"])
            if action in diagnostics:
                assert diagnostics[action][0]<len(extra)
            changed+=int(new!=old)
            if legacy:
                comparison=legacy(item,row,slot)
                assert comparison["edit"]==old and comparison["repair"]==new
                assert comparison["removed"]==trace["removed"] and comparison["inserted"]==trace["inserted"]
                assert comparison["shared"]==sorted(shared[action])
    first=("epoch-cascade",1,0)
    t=traces[first]
    assert t["inserted"]==[[2,2],[2,11]] and t["removed"]==[0,2,4,5] and shared[first]=={3}
    assert t["checked"]==[[2,2,"posted"],[2,3,"trigger_lost"],[2,4,"sentence_not_located"],
                          [2,5,"value_equals_key"],[2,10,"duplicate_pair"],[2,11,"posted"]]
    assert traces["epoch-pair",1,0]["inserted"]==[[1,1]]
    # The writer's own card cannot support its next call. Neither a trigger
    # in a future wave nor one created by a peer in its own wave may help it.
    no_trigger=deepcopy(rows[0])
    proposals={w["reader"]:w for w in no_trigger["waves"][1]["readers"]}
    proposals[2]["triggers"]=["Kyoto","Paris","Lyon"]
    altered=additions([no_trigger],items)[2][first]
    assert [2,2,"trigger_lost"] in altered["checked"]
    self_trigger=deepcopy(rows[0])
    layer=self_trigger["waves"][1]
    fake=deepcopy(next(w for w in layer["readers"] if w["reader"]==2))
    fake.update(reader=1,share=1,triggers=["Bridge"])
    layer["readers"]=[w for w in layer["readers"] if w["reader"]!=1]+[fake]
    layer["readers"].sort(key=lambda w:w["reader"])
    assert [2,1,"trigger_lost"] in additions([self_trigger],items)[2][first]["checked"]
    # Labels affect scoring only, never reconstructed counterfactual boards.
    different={k:SimpleNamespace(policy_input=i.policy_input,answers=["Seattle"]) for k,i in items.items()}
    other=additions(rows,different)
    assert traces==other[2]
    assert [x[0]["prompt_ids"] for x in extra]==[x[0]["prompt_ids"] for x in other[0]]

    streams=[]
    def fake_score(trainer,export,data,folder):
        expected,expected_path=streams.pop(0)
        assert expected==data and folder==expected_path
        logs=[[math.log(.25 if folder.name=="replacement_only" else .5)] for j in range(len(data))]
        return dict(log_scores=logs,score_paths=["eager_vllm"]*len(logs),gpu_seconds=1.,
            prompt_tokens=len(logs), completion_tokens=len(logs), cached_prompt_tokens=0,
            eager_vllm_calls=[[dict(prompt_suffix_log_likelihood=p[0],prompt_tokens=1,completion_tokens=1,cached_prompt_tokens=0)] for p in logs],
            scorer_stack=dict(model_revision=v.REV,tokenizer_revision=v.REV,
                enable_prefix_caching=False,async_scheduling=False,batch_invariant=False,shrink_split_k=1,
                submission="pause_enqueue_resume",shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
                batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876"))
    saved={}
    ns.update(score_board_queries=fake_score, partition=lambda rows,actions:([],[]),
              source=lambda path:dict(path=path.as_posix(),sha256="test"),
              write_json=lambda path,value:saved.update({path.name:value}),read=lambda p:saved[p.name])
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        streams.extend([(q0,tmp),(extra,tmp/"replacement_only")])
        weights,credit=ns["prepare_credit"]("F-RP",tokenizer,None,rows,items,None,tmp)
    assert not streams and credit["gpu_seconds"]==2.
    credit["scores"]["path"]="results/clean_train/F-RP-s1/update_1/scores.json"
    doc=dict(seed_index=1,step=1,files={"scores.json":"test","advantages.json":"test"},credit=credit)
    reference_scores=saved["scores.json"]
    def verify(scores):
        return v.board_credit("F-RP",rows,tasks,scores,doc,v.PromptCheck(None))
    expected,report=verify(reference_scores)
    actual={(c["episode"],c["action"]):w for actions in weights.values() for c,w in actions}
    v.same(actual,expected,"action-level mismatch")
    assert actual["epoch-cascade","wave:1:reader:0"]==.25
    assert actual["epoch-cascade","wave:2:reader:2"]==0.
    assert actual["epoch-cascade","wave:3:answerer"]==0.
    assert actual["epoch-cascade","wave:5:answerer"]==.5
    assert report["repair_counts"]["repaired_edits"]==changed>=2
    assert report["repair_counts"]["diagnostic_boards"]==changed
    assert report["repair_counts"]["changed_scores"]>0
    damaged=json.loads(json.dumps(reference_scores))
    damaged["edits"][0]["baseline_scores"][1]+=.25
    try:
        verify(damaged)
    except ValueError:
        pass
    else:
        raise AssertionError("altered baseline diagnostic accepted")
    for field in ("inserted","removed","checked","repaired_sha256","erased_sha256"):
        corrupted=deepcopy(reference_scores)
        corrupted["edits"][0]["repair"][field]=[] if field in ("inserted","removed","checked") else "bad"
        try:
            verify(corrupted)
        except ValueError:
            pass
        else:
            raise AssertionError("unverified repair field "+field)
    # All unchanged actions must match a mock full S run exactly.
    from_original=dict(factual=reference_scores["factual"],edits=[
        dict(e,scores=e["baseline_scores"] or e["scores"]) for e in reference_scores["edits"]])
    plain={(c["episode"],c["action"]):w for actions in ns["advantages"]("S",rows,items,from_original).values()
           for c,w in actions}
    changed_actions={(e["episode"],"wave:%s:reader:%s"%(e["wave"],e["reader"]))
                     for e in reference_scores["edits"] if e["delta_sync"]!=0}
    assert {k for k in plain if actual[k]!=plain[k]}==changed_actions
    assert len(changed_actions)==report["repair_counts"]["changed_scores"]
    for path in ("scoring","repair_scoring"):
        for key in ("log_scores","prompt_tokens","scorer_stack"):
            damaged=deepcopy(reference_scores)
            part=damaged[path]
            if key=="log_scores":
                part[key][0][0]+=0.1
            elif key=="scorer_stack":
                part[key]["version"]="bogus"
            else:
                part[key]+=1
            try:
                verify(damaged)
            except ValueError:
                continue
            raise AssertionError("accepted corrupted scorer "+path+" "+key)
    for subset, mapping in ((rows[2:4],items),(rows,different)):
        before=old_queries(tokenizer,subset,mapping,**kwargs)[0]
        extra2=additions(subset,mapping)[0]
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            streams.append((before,folder))
            if extra2:
                streams.append((extra2,folder/"replacement_only"))
            checked,meta=ns["prepare_credit"]("F-RP",tokenizer,None,subset,mapping,None,folder)
            assert not streams and meta["repair_counts"]["changed_scores"]==0
            assert (saved["scores.json"]["repair_scoring"] is None)==(not extra2)
            if mapping is items:
                meta["scores"]["path"]=credit["scores"]["path"]
                v.board_credit("F-RP",subset,tasks,saved["scores.json"],dict(doc,credit=meta),v.PromptCheck(None))
            else:
                assert all(not a for group in checked.values() for _,a in group)
    print(json.dumps(dict(cpu="pass",synthetic=True,archived_comparison=bool(legacy),weights=len(actual),**report)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path.cwd())
    parser.add_argument("--reference",type=Path)
    args=parser.parse_args()
    require(__debug__,"run without -O")
    test(args.source.resolve(),args.reference)
