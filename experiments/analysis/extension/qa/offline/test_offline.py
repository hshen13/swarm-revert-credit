"""Synthetic checks only. No F-RP records or GPU calls."""
import argparse
import ast
from fractions import Fraction
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from analyze import controls,analyze,exact_test,holm,boot
from collect import RUNS,FROZEN,initial_alignment,scoring_cost,file_hash,direct_effects,matched_update

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]
PRIVATE=BASE/"followup"


def check_stats(package):
    old,_,_=controls(package)
    d=np.array([2,1,-1,-1,0,0,3,-2])
    labels=np.array([0,0,1,1,2,2,3,4])
    p,n=exact_test(d,labels)
    sums=np.array([sum(d[labels==k]) for k in range(5)])
    assert n==4
    ref=sum(abs(np.dot(s,sums))>=abs(d.sum()) for s in itertools.product([-1,1],repeat=5))
    assert p==Fraction(int(ref),32)
    assert exact_test(np.zeros_like(d),labels)==(Fraction(1,1),0)
    assert boot(np.ones_like(d),labels)==[100.,100.]
    assert holm({"a":Fraction(1,16),"b":Fraction(1,32),"c":Fraction(1,4)})=={
        "a":.125,"b":.09375,"c":.25}
    # Deliberately use the existing S reference as a mock new arm. Expect no difference.
    new={k:old["runs"]["S"+k[-3:]] for k in RUNS}
    h=hashlib.sha256((json.dumps(new,sort_keys=True,allow_nan=False)+"\n").encode()).hexdigest()
    mocked=dict(repair_counts=dict(edits=1),credit_tokens=0,rollout_tokens=0,scoring_seconds=0.,
        zero_gradient_steps=0,absolute_score_change=0.,direct_effects={},vs_revert={},
        batch_design="independent",extra_board_tokens=0,separate_repair_seconds=0.,
        score_path="eager_vllm",scoring_retries=0)
    for arm in ("S","F-CS","F-GS","RLOO"):
        mocked[arm]=dict(same_weights=False,same_moments=False,equal_grad_norms=0)
    training={k:dict(initial={"rows":64},alignment={},updates=[mocked]*8,totals={"edits":8}) for k in RUNS}
    bundle=dict(seals=dict(observations=h,n=900),control_sha256=FROZEN,observations=new,
                training=training,evaluation={},leases=[])
    result=analyze(bundle,package)
    assert result["results"]["F-RP"]["correct_by_seed"]==[137,140,140]
    assert result["comparisons"]["S"]["estimate"]==0 and result["comparisons"]["S"]["p_holm"]==1
    assert result["comparisons"]["S"]["cluster_ci"]==[0.,0.]
    assert round(result["comparisons"]["F-CS"]["estimate"],2)==-.89
    assert round(result["comparisons"]["RLOO-default-8192"]["estimate"],2)==-11.44
    assert round(result["comparisons"]["RLOO-thinking-8192"]["estimate"],2)==-13.89
    assert round(result["comparisons"]["F-GS"]["estimate"],2)==12.67
    assert result["training"]["control_credit_tokens"]==dict(S=13503588,**{"F-CS":15387204,"F-GS":812795})
    json.dumps(result,allow_nan=False)
    new[RUNS[0]][0]["em"]=1-new[RUNS[0]][0]["em"]
    try:
        analyze(bundle,package)
    except RuntimeError:
        pass
    else:
        raise AssertionError("accepted changed records")


def check_guard():
    sys.path[:0]=[str(HERE.parent),str(PRIVATE)]
    import prepare,run_qa,ram_plan
    prepare.SOURCE=PRIVATE
    projected=prepare.source_plan()
    assert projected[prepare.SPLIT]==FROZEN["split"]
    assert projected[prepare.LATER[1]]==FROZEN["labels"]
    for name,sig in projected.items():
        p=PRIVATE/name
        if p.exists():
            assert prepare.sha(p)==sig
    original=(HERE.parent/"run_qa.py").read_text()
    compile(ram_plan.driver(original),"ram_driver.py","exec")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        prev=Path.cwd()
        try:
            os.chdir(tmp)
            Path("results/eval").mkdir(parents=True)
            Path("provenance.json").write_text(json.dumps(dict(files=projected)))
            run_qa.guard_stages()
            # Held inputs must stay inaccessible until training has passed.
            def reject():
                try:
                    run_qa.guard_stages()
                except RuntimeError:
                    return
                raise AssertionError("phase barrier failed")
            exp=Path(prepare.LATER[0])
            exp.parent.mkdir(parents=True)
            exp.touch()
            reject()
            exp.unlink()
            run_qa.READY.touch()
            reject()
            for name in run_qa.RUNS:
                marker=run_qa.T/name/"update_8/summary.json"
                marker.parent.mkdir(parents=True)
                marker.touch()
            run_qa.guard_stages()
            premature=Path(prepare.LATER[1])
            premature.touch()
            reject()
            premature.unlink()
            for name in run_qa.RUNS:
                p=run_qa.E/name
                p.mkdir()
                (p/"generated.json").touch()
            out=p/"scores.json"
            out.touch()
            reject()
            run_qa.SEALED.touch()
            run_qa.guard_stages()
            run_qa.save(out.with_suffix(".mock"),dict(a=1))
            try:
                run_qa.save(out.with_suffix(".mock"),dict(a=2))
            except RuntimeError:
                pass
            else:
                raise AssertionError("accepted changed receipt")
            f=Path(tmp)/"rollout.json"
            f.write_bytes(b'{}'*50000)
            ram_plan.compress(Path(tmp),{f.name:prepare.sha(f)})
            assert not f.exists() and f.with_suffix(".json.gz").exists()
            assert file_hash(f)==hashlib.sha256(b'{}'*50000).hexdigest()
        finally:
            os.chdir(prev)


def check_batches():
    """Use the archived request packer; deliberately emulate batch-dependent logits."""
    ns={"Request":SimpleNamespace,"stable_seed":lambda *x:0}
    for name,include in (
        ("ours_a17",("alias_request_batches",)),
        ("alias_scoring",("score_in_engine","log_scores","summarize","TOKEN_FIELDS","CHECK_BOARDS"))):
        module=ast.parse((PRIVATE/f"code/swarm/{name}.py").read_bytes())
        nodes=[x for x in module.body if
               isinstance(x,ast.FunctionDef) and x.name in include or
               isinstance(x,ast.Assign) and getattr(x.targets[0],"id","") in include]
        assert len(nodes)==len(include)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),name,"exec"),ns)
    assert ns["CHECK_BOARDS"]==20
    class Mock:
        stack=dict(max_num_batched_tokens=4096,max_num_seqs=8)
        def generate(self,requests):
            return [dict(prompt_tokens=len(x.input_ids),cached_prompt_tokens=0,completion_tokens=1,
                         gpu_seconds=0.,wall_seconds=0.,prompt_suffix_log_likelihood=-1-len(requests)*1e-6)
                    for x in requests]
    def stream(n):
        boards=[[dict(prompt_ids=[i,3],completion_ids=[5])] for i in range(n)]
        limit=ns["CHECK_BOARDS"]
        calls=ns["score_in_engine"](Mock(),boards[:limit],0)+ns["score_in_engine"](Mock(),boards[limit:],limit)
        return dict(scorer_stack=Mock.stack,log_scores=ns["log_scores"](calls),eager_vllm_calls=calls,
                    score_paths=["eager_vllm"]*n,gpu_seconds=1.,eager_vllm_retry_batch=None,
                    **ns["summarize"](calls))
    primary,combined,extra=stream(23),stream(26),stream(3)
    assert [i for i,(a,b) in enumerate(zip(primary["log_scores"],combined["log_scores"])) if a!=b]==[20,21,22]
    assert stream(23)["log_scores"]==primary["log_scores"]
    assert scoring_cost(dict(scoring=primary,repair_scoring=None),23,0)["extra_board_tokens"]==0
    ledger=scoring_cost(dict(scoring=primary,repair_scoring=extra),23,3)
    assert (ledger["extra_board_tokens"],ledger["credit_tokens"],ledger["scoring_seconds"])==(12,104,2.)
    assert scoring_cost(dict(scoring=combined),23,3)["batch_design"]=="combined"
    for bad in (None,dict(extra,prompt_tokens=0),dict(extra,score_paths=["training_forward"]*3)):
        try:
            scoring_cost(dict(scoring=primary,repair_scoring=bad),23,3)
        except RuntimeError:
            continue
        raise AssertionError("accepted faulty repair scoring")
    e=dict(episode="q",wave=1,reader=0,scores=[.125,.125],baseline_scores=[.25,.25])
    a=dict(episode="q",wave=1,reader=0,advantage=.375)
    ans=dict(episode="q",reader=None,advantage=.5)
    old=dict(scoring=primary,edits=[dict(e,scores=e["baseline_scores"])],factual={"q":[.5,.5]})
    new=dict(old,edits=[e],repair_scoring=extra)
    aligned=initial_alignment(new,old,[a,ans],[dict(a,advantage=.25),ans])
    assert aligned["advantages"]["directly_affected"]==1 and aligned["advantages"]["unrelated_total"]==0
    fixed=direct_effects(dict(new,repair_counts={"changed_scores":1}),[a,ans])
    assert fixed["credit_increases"]==1 and fixed["changed_advantages"]==1
    tiny=dict(new,edits=[dict(e,scores=[1.e-30,1.e-30],baseline_scores=[.0,.0])],repair_counts={"changed_scores":1})
    rounded=direct_effects(tiny,[dict(a,advantage=.5),ans])
    assert rounded["changed_scores_but_equal_advantage"]==1 and rounded["changed_advantages"]==0
    altered=dict(old,factual={"q":[.4,.4]})
    drift=initial_alignment(new,altered,[a,ans],[dict(a,advantage=.4-.25),dict(ans,advantage=.4)])
    assert drift["advantages"]["unrelated_total"]==2 and drift["changed_factual_scores"]==1
    sys.path.insert(0,str(PRIVATE/"train"))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        def stage(name,weight):
            directory=root/name
            directory.mkdir()
            rows=[dict(episode=str(i),waves=[],answer="",em=0,f1=0) for i in range(64)]
            files={}
            for k,x in [("rollout.json",dict(rows=rows)),("scores.json",old),
                        ("advantages.json",dict(outputs=[dict(a,advantage=.25),ans]))]:
                (directory/k).write_text(json.dumps(x))
                files[k]=file_hash(directory/k)
            return directory,dict(before={"weights":weight},files=files)
        current,now=stage("current","same")
        original,then=stage("original","same")
        audit=matched_update(current,original,now,then,new,[a,ans])
        assert audit==dict(status="matched",**aligned)
        now["before"]["weights"]="changed"
        assert matched_update(current,original,now,then,new,[a,ans])==dict(status="prior_weights_differ")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--package",type=Path,
                        default=BASE)
    args=parser.parse_args()
    assert __debug__
    check_guard()
    check_batches()
    check_stats(args.package)
    print("CPU synthetic checks passed. Recomputed archived contrasts, no F-RP results.")
