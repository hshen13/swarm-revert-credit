"""Reconcile the four first-seed training records using anonymous evidence only."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,math,sys

D=Path(__file__).resolve().parent
E=D.parent/"evidence"
def h(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def main(ds,seed):
    if not __debug__:raise RuntimeError("normal Python required")
    assert ds in ("wiki","hotpot","musique") and 1<=seed<=(5 if ds=="musique" else 3)
    a=E/f"audit53/availability-{ds}-s{seed}.json"
    b=E/f"audit63/timing-{ds}-s{seed}.json"
    rt,chron=read(a),read(b)
    assert h(D/"timing63.py")==chron["script"] and h(a)==chron["availability"]
    assert h(D.parent/"audit53/availability.py")==rt["script"] and h(D.parent/"audit50/cost.py")==rt["cost"]
    paired=E/f"audit50/paired-{ds}-s{seed}.json"
    pair=read(paired)
    assert pair["passed"] and pair["same_union"] and pair["same_initial_weights"]
    report=dict(scope="Four training arms. Descriptive intervention counts only. Policies diverge after step one.",
                script=h(Path(__file__)),dataset=ds,seed=seed,availability=h(a),timing=h(b),paired=h(paired),arms={})
    total=Counter()
    by_time=Counter()
    raw_adv=Counter()
    first=[]
    schedule=set()
    for arm in ("F-CS","S","R0","RD"):
        key=f"{arm}-s{seed}"
        record=rt["runs"][key]
        receipt=E/f"fit50/verified/{ds}/{key}.json"
        ref=read(receipt)
        decomp=E/f"audit51/decomp-{ds}-{key}.json"
        d=read(decomp)
        assert h(receipt)==d["receipt"]==record["receipt"]
        assert d["script"]==h(D.parent/"audit51/decompose.py")
        assert (d["head"],ref["run"],d["dataset"],ref["dataset"])==(key,key,ds,ds)
        assert ref["runtime"]==rt["runtime"] and ref["union_sha256"]==pair["union_sha256"]
        assert ref["backend"]=="trainer_union50" and not ref["review"]
        schedule.add((ref["initial"],ref["runtime"],tuple(ref["caps"]),ref["dev"]))
        budget=record["budget"]
        assert budget["questions"]==128 and budget["policy_trajectories"]==ref["rollouts"]==512
        assert budget["optimizer_steps"]==ref["optimizer_steps"]==64
        assert math.isclose(budget["elapsed_this_attempt"],ref["elapsed"],abs_tol=.001)
        counts,tally=Counter(),Counter()
        physical=0
        signals=Counter()
        for n,(r,step) in enumerate(zip(record["steps"],d["steps"],strict=True),1):
            assert n==r["step"]==step["step"]
            sh=E/f"audit50/shadow-{ds}-{key}-{n}.json"
            s=read(sh)
            assert (s["head"],s["step"],s["dataset"],s["runtime"])==(key,n,ds,rt["runtime"])
            assert h(sh)==step["shadow"] and h(D.parent/"audit50/shadow.py")==s["script"]
            assert s["source"]==r["summary"]==ref["files"][f"results/clean_train/{key}/update_{n}/summary.json"]
            assert all(step["counts"][k]==v for k,v in s["counts"].items())
            if n==1:first.append(r["counts"])
            physical+=s["physical"]
            counts.update(r["counts"])
            tally.update(step["counts"])
            u=s["contrasts"]
            assert math.isclose(u["RD_vs_R0"]["sum_signed"]-u["S_vs_FCS"]["sum_signed"],
                                u["interaction"]["sum_signed"],abs_tol=1e-12)
            signals.update(hard=u["S_vs_FCS"]["changed"],repaired=u["RD_vs_R0"]["changed"],
                           interaction=u["interaction"]["changed"],over_001=u["interaction"]["gt_1em3"],
                           interaction_questions=u["interaction"]["affected_questions"])
        assert n==8 and counts==record["totals"] and tally==d["totals"] and physical==budget["alias_sequences"]
        for x,y in (("roots","roots"),("hard_cascades","hard_cascades"),("inserted","inserted"),
                    ("with_insert","roots_with_insertion"),("rescued_roots","roots_with_rescue")):
            assert counts[x]==tally[y]
        assert signals["interaction"]==tally["positive"]+tally["negative"]
        assert counts["roots"]==budget["posts"] and budget["union_plan_corrections"]==tally["repaired_cascades"]
        times=Counter(chron["heads"][key])
        assert times["cascades"]==counts["hard_cascades"] and times["descendants"]==counts["hard_lost"]
        assert times["joint_lost"]==counts["descendants_with_insertion"]
        assert times["rescued"]==tally["saved_original_descendants"]==counts["saved_direct"]+counts["saved_indirect"]
        assert times["joint_lost"]==sum(times[k] for k in ("too_late","too_early","mixed_time","self","direct","indirect","no_match"))
        assert times["indirect"]==counts["saved_indirect"] and times["direct"]==counts["saved_direct"]
        partial=E/f"audit63/timing-{ds}-{key}.json"
        if partial.exists():
            item=read(partial)
            assert item["script"]==chron["script"] and item["rescue"]==h(E/f"audit61/rescue-{ds}-{key}.json")
            assert Counter(item["heads"][key])==times
        report["arms"][arm]=dict(receipt=h(receipt),decomposition=h(decomp),budget=budget,
                                 timing=dict(times),availability=dict(counts),signals=dict(signals))
        total.update(counts)
        by_time.update(times)
        raw_adv.update(signals)
    assert len(schedule)==1 and all(x==first[0] for x in first)
    report.update(summed_occurrences=dict(total),summed_timing=dict(by_time),summed_signals=dict(raw_adv),
                  first_repeated_in_all_four=first[0])
    p=D/f"report-{ds}-s{seed}.json"
    buf=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if p.exists():assert p.read_bytes()==buf
    else:
        with p.open("xb") as f:f.write(buf)
    print(h(p),dict(total),dict(by_time),dict(raw_adv))

if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))
