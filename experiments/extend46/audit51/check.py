"""Audit local aggregate projections without training samples or evaluation labels."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parent
E=D.parent/"evidence"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check():
    assert __debug__
    p=E/"fit50/verified/wiki/R0-s1.json"
    receipt=read(p)
    assert sha(p)=="9dcac64723329f0972f96292b9ee484a58ababfc7fdd8977131061a3727b5282"
    assert receipt["backend"]=="trainer_union50" and receipt["rollouts"]==512 and not receipt["review"]
    assert receipt["optimizer_steps"]==64 and receipt["caps"]==[32,16]
    sh=D.parent/"audit50/shadow.py"
    rows=[]
    provenance={}
    for i in range(1,9):
        path=E/f"audit50/shadow-wiki-R0-s1-{i}.json"
        r=read(path)
        assert (r["head"],r["step"],r["dataset"])==("R0-s1",i,"wiki")
        assert r["training_only"] and r["script"]==sha(sh) and receipt["runtime"]==r["runtime"]
        assert receipt["files"][f"results/clean_train/R0-s1/update_{i}/summary.json"]==r["source"]
        if i==1:
            alt=read(E/"audit50/shadow-wiki-RD-s1-1.json")
            assert alt["head"]=="RD-s1" and alt["step"]==1 and alt["source"]!=r["source"]
            for key in ("dataset","training_only","script","runtime","physical","union_sha256","counts","contrasts"):
                assert alt[key]==r[key]
            assert receipt["union_sha256"]==alt["union_sha256"]
        c=r["counts"]
        assert c["roots"]>=c["hard_cascades"]>=c["repaired_cascades"]>=0
        assert c["roots_with_rescue"]<=min(c["saved_original_descendants"],c["roots_with_insertion"])
        for key,s in r["contrasts"].items():
            assert s["affected_questions"]<=16 and s["affected_rollouts"]<=64
            assert s["affected_questions"]<=s["affected_rollouts"]<=s["changed"]<=c["hard_cascades"]
            assert 0<=s["gt_1em3"]<=s["changed"] and abs(s["sum_signed"])<=s["sum_abs"]+1e-10
        b=r["contrasts"]
        assert math.isclose(b["RD_vs_R0"]["sum_signed"]-b["S_vs_FCS"]["sum_signed"],
                            b["interaction"]["sum_signed"],abs_tol=1e-12)
        rows.append(r)
        provenance[path.name]=sha(path)
    def total(entries):
        return {k:(math.fsum if type(entries[0][k])==float else sum)(r[k] for r in entries)
                for k in sorted(entries[0])}
    report=dict(scope="Exploratory. One R0 training seed, changing policy over eight disjoint question batches. No test responses.",
        receipt=sha(p),rows=provenance,physical=sum(r["physical"] for r in rows),
        counts=total([r["counts"] for r in rows]),
        contrasts={k:total([r["contrasts"][k] for r in rows]) for k in sorted(rows[0]["contrasts"])})
    assert report["physical"]==3202 and report["counts"]["roots"]==2698
    data=(json.dumps(report,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    dest=D/"wiki-R0-s1.json"
    if dest.exists():assert data==dest.read_bytes()
    else:
        with dest.open("xb") as f:f.write(data)
    decomp=E/"audit51/decomp-wiki-R0-s1.json"
    assert sha(decomp)=="c91b008da8f67d8d4907e4b490e287b9e0c558fd2d799ce22d92f5f66c144d8b"
    record=read(decomp)
    assert record["script"]==sha(D/"decompose.py") and record["receipt"]==sha(p)
    assert len(record["steps"])==8
    for i,(r,k) in enumerate(zip(rows,record["steps"],strict=True),1):
        assert k["step"]==i and k["shadow"]==provenance[f"shadow-wiki-R0-s1-{i}.json"]
        counts=k["counts"]
        assert all(counts[name]==n for name,n in r["counts"].items())
        assert counts.get("positive",0)+counts.get("negative",0)==r["contrasts"]["interaction"]["changed"]
    t=record["totals"]
    assert {k:sum(r["counts"].get(k,0) for r in record["steps"]) for k in t}==t
    assert t["positive"]+t["negative"]==t["gate_changed"]+t["gate_unchanged"]<=t["joint"]<=t["hard_cascades"]
    print(sha(dest),report["counts"],report["contrasts"],t)
if __name__=="__main__":check()
