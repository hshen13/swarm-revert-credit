"""Recompute estimates from aligned, de-identified, per-question measurements."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT/"outcomes.json").read_bytes())
MASKS = json.loads((ROOT/"keep.json").read_bytes())
H, D = DATA["held"], DATA["dev"]
SEED = 20261207
def vector(key, measure="em"):
    r = H[key]
    if measure in ("first", "final", "late", "with", "without"):
        t = np.array(r["exact"])
        if measure == "first":
            return (t==1).astype(float)
        if measure == "final":
            return (t>0).astype(float)
        if measure == "late":
            return (t>1).astype(float)
        return np.array(r["em"]) * ((t>0) if measure=="with" else (t==0))
    return np.array(r[measure],dtype=float)

def pool(key, measure="em"):
    stem, slash, tail = key.partition("/")
    return np.mean([vector(stem+s+slash+tail, measure) for s in ("","-s2","-s3")], axis=0)

def paired(a,b,keep="all"):
    """Paired *question* bootstrap. Each comparison starts from the same seed."""
    assert a.shape==b.shape==(300,)
    mask=np.array(MASKS[keep],bool)
    d=(a-b)[mask]
    n=len(d)
    index=np.random.default_rng(SEED).integers(0,n,(10000,n),dtype=np.int32)
    lo,hi=np.quantile(d[index].mean(1),[.025,.975],method="linear")
    return n, 100*d.mean(), 100*lo, 100*hi

def report(label,a,b,keep="all"):
    n,m,l,h=paired(a,b,keep)
    print(f"{label:<40} {n} {m:+.2f} [{l:+.2f}, {h:+.2f}]")

def main():
    assert sum(len(r["em"]) for r in H.values())==17400
    assert sum(len(r["em"]) for r in D.values())==800
    for block in (H,D):
        for k,r in block.items():
            n=50 if block is D else (100 if "long-thinking" in k else 300)
            assert all(len(v)==n for v in r.values())
            assert set(r["em"]) <= {0,1}
            for col in ("exact","hop"):
                if col in r:
                    assert set(r[col]) <= set(range(5))
    assert all(len(v)==300 and set(v)<={0,1} for v in MASKS.values())
    print("Extraction checks",DATA["checks"])
    print("Historical QA key default-thinking = step-by-step instruction, native thinking off")
    print("held: arm / n / correct / EM(%) / seconds / unparsed / single-call token cap")
    for k,r in sorted(H.items()):
        print(f"{k:<22} {len(r['em']):3} {sum(r['em']):3} {100*np.mean(r['em']):6.2f} {np.mean(r['seconds']):6.2f} {sum(r['unparsable']):3} {sum(r['cut']):3}")
    print("development: arm / EM / F1 / L / fill")
    for k,r in sorted(D.items()):
        w=np.array(r.get("hop",[]))
        print(f"{k:<22} {np.mean(r['em']):.3f} {np.mean(r['f1']):.3f}",f"{int(sum(w>0))} {sum(w>1)}/{sum(w!=1)}" if len(w) else "-")
    print("arm / EM / exact first / exact final / first later / EM with and without final exact value (%)")
    for k in ["S","F-CS","F-GS","W1-S","W1-S/w1","BL-SHARP","BL-CCPO"]:
        print(k,*[round(100*pool(k,m).mean(),3) for m in ("em","first","final","late","with","without")])
    for k in ("F-GU","F-GS","F-RU","S"):
        print("first seed",k,*[round(100*vector(k,m).mean(),3) for m in ("em","final")])
    for k in MASKS:
        report(k,pool("S"),pool("F-GS"),k)
    for m in ("first","final","late","with","without"):
        report("S - group, "+m,pool("S",m),pool("F-GS",m))
    for a,b in [("S","F-CS"),("F-CS","F-GS"),("S","W1-S"),("S","W1-S/w1"),("S","BL-CCPO"),("S","BL-SHARP")]:
        report(a+" - "+b,pool(a),pool(b))
    for a,b in [("S","F-RU"),("S","base"),("S","default-thinking"),("hp/S","hp/base"),("hp/S","hp/BL-SHARP"),("27/S","27/default-thinking"),("27/S","27/base")]:
        report("first seed "+a+" - "+b,vector(a),vector(b))
    report("first seed gate effect on board",vector("S","final"),vector("F-RU","final"))
    for arm in ("hp/BL-MAGRPO-8","hp/BL-CCPO","hp/BL-SHARP","hp/BL-MaxRL","27/BL-CCPO"):
        report(arm+" vs untrained",vector(arm),vector(arm.split('/')[0]+"/base"))
    report("27/S vs CCPO",vector("27/S"),vector("27/BL-CCPO"))
    holders=json.loads((ROOT/"holders.json").read_bytes())
    for arm in ("S","F-CS","F-GS"):
        counts=[holders["musique"][arm+s] for s in ("","-s2","-s3")]
        print("MuSiQue calls / exact / admitted",arm,
              *[sum(r[k] for r in counts) for k in ("attempts","exact","exact_posted")])
    for arm,groups in holders["hotpot"].items():
        for group,r in groups.items():
            print("HotpotQA calls / exact / admitted",arm,group,r["attempts"],r["exact"],r.get("exact_posted",0))
    curve=json.loads((ROOT/"training_curve.json").read_bytes())
    assert sum(len(v) for v in curve.values())==72
    print("Figure 2, batches 1 onward")
    for arm,points in curve.items():
        print(arm,[p["p"] for p in points])
    for measure in ("with","without"):
        print("correct "+measure+" exact answer on board (S, group)",*[round(pool(k,measure).sum()*3) for k in ("S","F-GS")])
    assert [round(900*pool(k).mean()) for k in ("S","F-CS","F-GS")]==[374,373,319]
    assert int(vector("S").sum())==124
    assert np.allclose(pool("S","first")+pool("S","late"),pool("S","final"))
    a,b=[np.concatenate([vector(k+s) for s in ("","-s2","-s3")]).astype(int) for k in ("S","F-CS")]
    joint=[int(np.sum((a==x)&(b==y))) for x,y in [(1,0),(0,1),(1,1),(0,0)]]
    assert joint==[50,49,324,477] and sum(joint)==900
    print("Paired M300 outcomes (S only, F-CS only, both, neither)",joint)
    for k in ("S","F-CS","F-GS"):
        print(k,"first wave / first posted later / final",*[round(pool(k,m).sum()*3) for m in ("first","late","final")])
    print("OK")
if __name__=="__main__":
    main()
