"""Offline post hoc checks. Run from the extracted archive with assertions enabled."""
from pathlib import Path
from hashlib import sha256
import csv, json, math, os, runpy, subprocess, sys, tempfile

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
A = HOME / "analysis_alias"
D = HOME / "analysis_direct"
M = HOME / "analysis_mse"
W = HOME / "analysis_wave"

def load(p):
    return json.loads(p.read_bytes())

def manifest():
    seen=set()
    for line in (HOME/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest,name=line.split("  ",1)
        p=ROOT/name
        assert p.resolve().is_relative_to(ROOT) and not p.is_symlink() and name not in seen
        assert sha256(p.read_bytes()).hexdigest()==digest, name
        seen.add(name)
    return len(seen)

def run(script,*args):
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",
             HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="")
    return subprocess.check_output([sys.executable,"-B",str(script),*map(str,args)],
                                   text=True,cwd=ROOT,encoding="utf8",env=env)

def close(a,b):
    assert math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12), (a,b)

def compare(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys()
        for k,v in a.items():
            compare(v,b[k])
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,float):
        close(a,b)
    else:
        assert type(a) is type(b) and a==b

def tables(a,b):
    def cells(path):
        with path.open(encoding="utf-8-sig",newline="") as f:
            return list(csv.reader(f))
    for row1,row2 in zip(cells(a),cells(b),strict=True):
        for x,y in zip(row1,row2,strict=True):
            if x==y:
                continue
            close(float(x),float(y))

def aliases():
    totals = json.loads(run(A/"verify_alias_totals.py",ROOT))["totals"]
    assert totals["actions_verified"]==100864 and totals["factual"]==4608 and totals["edited"]==30996
    s,t=load(A/"sensitivity.json"),load(A/"terms.json")
    compare({k:v for k,v in t.items() if k!="arms"},{k:v for k,v in s.items() if k!="arms"})
    assert s["proper_prefix_pairs"]==6 and s["items_with_prefix_overlap"]==5
    for arm,r in t["arms"].items():
        compare({k:v for k,v in r.items() if not k.startswith("term_")},s["arms"][arm])
        if arm=="F-GS":
            assert not any(k.startswith("term_") for k in r)
            continue
        full=r["term_full"]
        close(full["l1"],r["accepted"]["l1_old"])
        assert full["n"]==r["accepted"]["n"] and full["nonzero"]==r["accepted"]["nonzero_old"]
        for groups in [("exact","nonmatch"),("single","cascade"),("drop","keep"),("seed1","seed2","seed3")]:
            if arm=="F-CS" and "cascade" in groups:
                assert "term_cascade" not in r
                groups=("single",)
            for key,value in full.items():
                close(value,math.fsum(r["term_"+g][key] for g in groups))
        for tag,v in r.items():
            if tag.startswith("term_"):
                assert abs(v["lost"]+v["retained_abs"]-v["l1"]-v["cancellation"])<1e-9
        assert r["term_exact"]["n"]==r["alias"]["n"]
        assert r["term_nonmatch"]["n"]==r["other"]["n"]
    for name in ["decompose.py","check_sync_sensitivity.py","check_sync.py"]:
        mod=runpy.run_path(str(A/name))
        g,pairs=mod["groups"](["north","north east","south"], tuple)
        assert pairs==[(0,1)]
        score=mod["selected"]
        values=[math.log(x) for x in (0.8,0.4,0.1)]
        _,old,hit,x=score(g,pairs,[{"value":"north"},{"value":"north east"}],values)
        close(old,1.2)
        assert hit
        close(x,0.4 if name=="check_sync.py" else 0.8)
        _,old,hit,x=score(g,pairs,[{"value":"north east"}],values)
        close(old,0.4)
        assert not hit
        close(x,0.0 if name=="check_sync.py" else 0.4)
    print("Checked aliases, credit terms, a synthetic prefix case and receipts for 100,864 actions.")

def first_and_truncation(dest):
    F=HOME/"analysis_first"
    T=HOME/"analysis_trunc"
    run(F/"check_first.py",dest/"first_summary.json")
    first=load(dest/"first_summary.json")
    compare(first,load(F/"first_summary.json"))
    seeds=json.loads(run(F/"seed_check.py"))
    compare(seeds,load(F/"seed_results.json"))
    volume=json.loads(run(F/"volume.py"))
    compare(volume,load(F/"volume.json"))
    compare(json.loads(run(F/"capacity.py")),load(F/"capacity.json"))
    support=json.loads(run(F/"support.py"))
    compare(support,load(F/"support.json"))
    assert support["support_components"]==164 and support["draws"]==10000
    for key,res in support["contrasts"].items():
        s=seeds["all"][key]["transfer"]
        compare(s["counts"],res["seed_net"])
        close(res["transfer_pp"],s["pp"])
        for i,v in enumerate(res["omit_seed_1_2_3_pp"]):
            close(v,round(100*(sum(s["counts"])-s["counts"][i])/600,6))
    gaps=json.loads(run(F/"contrasts.py"))
    compare(gaps,load(F/"contrasts.json"))
    trunc=json.loads(run(T/"check_trunc.py"))
    compare(trunc,load(T/"trunc_summary.json"))
    assert set(gaps)=={"S","F-CS"}
    for name,rows in gaps.items():
        pair=name+" vs F-GS"
        v=volume["vs_group"][name]
        compare(v["all"]["base"]["paired_pp"],rows["board"][3:])
        assert v["all"]["em"]["by_seed"]==seeds["all"][pair]["live"]["counts"]
        assert v["all"]["base"]["by_seed"]==seeds["all"][pair]["board"]["counts"]
        assert v["equal"]["n"]+v["fewer"]["n"]==v["at_most"]["n"]
        assert v["more"]["n"]+v["at_most"]["n"]==900
        for field in ["em","base"]:
            for k in ["net","left","right"]:
                assert v["more"][field][k]+v["at_most"][field][k]==v["all"][field][k]
        assert len(rows)==28
        for n,x,y,point,lower,upper in rows.values():
            assert 0<n<=900 and lower<=upper
            close(point,round(100*(x-y)/n,6))
        for key,field in [("first","first"),("full","full"),("later","gain")]:
            compare(rows[key][3:],first["forced_contrasts"][pair]["question_pp"][field])
        for metric in ["exact","hop"]:
            sub=first["coverage"][pair][metric]["both_missed_and_both_continued"]
            compare(rows[metric+"_fill"],[sub["pairs"],*sub["later_counts"],*sub["delta_pp"]])
            compare(rows[metric+"_change"][3:],sub["forced_EM_on_same_pairs_pp"]["difference_in_gains"])
            for i in (1,2):
                assert rows[metric+"_change"][i]==rows[metric+"_with_fill"][i]+rows[metric+"_no_fill"][i]
                assert rows[metric+"_with_fill"][i]==rows[metric+"_new_correct"][i]-rows[metric+"_reversal"][i]
        none=trunc["comparisons"][pair]["rows"]["neither"]
        compare(rows["live_uncut"][:3],[none["pairs"],none["correct_a"],none["correct_b"]])
        for a,b in zip(rows["live_uncut"][3:],[none["conditional_delta_pp"],*none["questions_bootstrap"]["conditional_ci_pp"]],strict=True):
            assert abs(a-b)<=5.01e-7
    print("Reproduced the first-wave and truncation reports, verified 56 paired contrasts and both uncut subsets.")
    print("Reproduced card volumes, seed sensitivities, three component intervals and nine leave-one-seed-out estimates.")

def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    n=manifest()
    aliases()
    flags=load(D/"flags.json")
    assert len(flags)==600 and all(len(row)==4 and all(type(x) is int for x in row) for row in flags)
    assert sum(row[-1] for row in flags)==32
    direct=json.loads(run(D/"compare.py"))
    compare(direct,load(D/"summary.json"))
    print("Reproduced the match diagnostics from 600 numerical flags.")
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        run(M/"diagnostic.py","--out",dest)
        results=load(dest/"summary.json")
        compare(results,load(M/"summary.json"))
        for table in ("cards.csv","methods.csv","contrasts.csv","decomposition.csv"):
            tables(dest/table,M/table)
        for method in ("zero","edit","repair"):
            close(results["metrics"][method]["mse"], direct["means"][method][2])
        print("Reproduced the continuation report and four CSV tables.")
        run(W/"check_wave.py",dest/"wave_summary.json")
        compare(load(dest/"wave_summary.json"),load(W/"wave_summary.json"))
        print("Reproduced the wave history and coverage report.")
        first_and_truncation(dest)
    assert manifest()==n
    print(f"PASS. Verified {n} file digests. Original training traces and flag derivation require private records.")

if __name__=="__main__":
    main()
