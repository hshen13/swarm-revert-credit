"""Check first-step paired aggregate projections against the independent single-trajectory analyses.

Run after the four first updates are verified. For later seeds, generate a matching
single-step shadow on the R0 branch and fetch the four-arm paired report first.
"""
from pathlib import Path
from hashlib import sha256
import json,math,sys
D=Path(__file__).resolve().parent
E=D.parent/"evidence"
def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(ds,seed):
    if not __debug__:raise RuntimeError("normal Python required")
    assert ds in ("wiki","hotpot","musique") and 1<=seed<=(5 if ds=="musique" else 3)
    for line in (D.parent/"fit50/inputs.sha256").read_text().splitlines():
        ref,f=line.split("  ")
        assert digest(D.parent/f)==ref
    f=E/f"audit50/paired-{ds}-s{seed}.json"
    p=read(f)
    assert p["passed"] and not p["violations"] and p["stage"]=="completed"
    assert all(p[k] for k in ("same_union","same_initial_weights","same_sampled_calls_and_final_boards"))
    assert (p["dataset"],p["seed_index"],p["step"],p["rollouts"],p["backend"])==(ds,seed,1,64,"trainer_union50")
    shadow=E/f"audit50/shadow-{ds}-R0-s{seed}-1.json"
    s=read(shadow)
    assert s["script"]==digest(D.parent/"audit50/shadow.py") and s["step"]==1 and s["training_only"]
    assert s["head"]==f"R0-s{seed}" and s["dataset"]==ds and p["union_sha256"]==s["union_sha256"]
    receipts=[]
    for a in ("R0","RD","F-CS","S"):
        name=f"{a}-s{seed}"
        path=E/f"fit50/verified/{ds}/{name}.json"
        other=E/f"audit50/shadow-{ds}-{name}-1.json"
        if other.exists():
            t=read(other)
            assert t["head"]==name and all(t[k]==s[k] for k in s.keys()-{"head","source"})
        if not path.exists():continue
        r=read(path)
        assert r["run"]==name and r["dataset"]==ds and not r["review"] and r["backend"]==p["backend"]
        assert r["runtime"]==s["runtime"] and r["union_sha256"]==s["union_sha256"]
        assert r["optimizer_steps"]==64 and r["rollouts"]==512
        if other.exists():assert r["files"][f"results/clean_train/{name}/update_1/summary.json"]==t["source"]
        receipts.append(r)
    assert len({r["initial"] for r in receipts})<=1 and len({tuple(r["caps"]) for r in receipts})<=1
    c=s["counts"]
    assert c["hard_cascades"]==p["hard_cascades"] and c["repaired_cascades"]==p["after_readmission_cascades"]
    assert c["repaired_cascades"]<=c["hard_cascades"]<=c["roots"]
    costs=p["cost"]
    assert costs["physical"]["sequences"]==s["physical"]
    log=costs["logical"]
    assert log["D"]["boards"]==log["H"]["boards"]==log["G"]["boards"]+c["roots"]==64+c["roots"]
    assert log["P"]["boards"]==log["D"]["boards"]+c["repaired_cascades"]
    print(ds,seed,digest(f),"physical",costs["physical"],"final receipts checked",len(receipts))
    for pair,shadow_key,rule,mode in (("F_CS_vs_S","S_vs_FCS","hard","D"),("R0_vs_RD","RD_vs_R0","repaired","P")):
        a=p[pair]["advantages"]
        t=p[pair]["teacher"]["all"]
        assert t["sequences"]==t["same_input"]+t["different_input"]==log[mode]["sequences"]
        if mode=="P":assert t["different_input"]==0
        assert not any(t[k]["same_input"] for k in ("shape_changed","row_changed","ordered_batch_inputs_changed"))
        assert t["same_input_logp"]["changed"]==t["same_input_token_logp"]["changed"]==0
        assert a["posted_cascade"]["n"]==c[rule+"_cascades"]
        assert a["posted_cascade"]["n"]+a["posted_non_cascade"]["n"]==c["roots"]
        for key in ("n","changed","gt_1e_3","sum_abs","sum_signed","sign_reversals"):
            outside=sum(a[g][key] for g in ("posted_non_cascade","answerers","unposted"))
            assert math.isclose(outside,a["all_except_cascades"][key],abs_tol=1e-12)
            assert math.isclose(outside+a["posted_cascade"][key],a["all"][key],abs_tol=1e-12)
        assert a["all_except_cascades"]["changed"]==0
        expected=s["contrasts"][shadow_key]
        for ka,kb in (("changed","changed"),("affected_episodes","affected_rollouts"),
                      ("affected_questions","affected_questions"),("gt_1e_3","gt_1em3"),("sum_abs","sum_abs"),
                      ("sum_signed","sum_signed")):
            assert math.isclose(a["all"][ka],expected[kb],abs_tol=1e-12)
        assert a["all"]["sign_reversals"]==c[rule+"_sign_flips"]
        print(pair,"identical teacher inputs",t["same_input"],"noncascades",a["all_except_cascades"]["n"],
              "cascade-only deltas",a["posted_cascade"])
if __name__=="__main__":
    ds,seed=sys.argv[1:] or ["wiki","1"]
    check(ds,int(seed))
