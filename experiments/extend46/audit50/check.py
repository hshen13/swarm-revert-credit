"""Local checks on anonymized exports. No remote access or raw inputs."""
import hashlib, json, math, sys
from pathlib import Path
D=Path(__file__).resolve().parent
E=D.parent/"evidence"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def checked(p,expected):
    assert sha(p)==expected, p.name
    return read(p)
if not __debug__:sys.exit("do not run with -O")
for line in (D.parent/"fit50/inputs.sha256").read_text().splitlines():
    h,p=line.split("  ")
    assert sha(D.parent/p)==h
d=checked(E/"audit50/drift.json","d7a356bb105118e9845e9e437c8dc30a99d6e0f6a297941ad12ae0976088cc29")
assert d["same_initial_weights"] and d["same_sampled_calls_and_final_boards"]
for key in ("F_CS_vs_S","R0_vs_RD"):
    c=d[key]
    t=c["teacher"]
    a=c["advantages"]
    x=t["all"]
    fc=key=="F_CS_vs_S"
    assert x["sequences"]==x["same_input"]+x["different_input"]==(335 if fc else 363)
    assert x["same_input"]==(307 if fc else 363)
    assert x["same_input_logp"]["changed"]==x["shape_changed"]["logp_changed"]==(30 if fc else 0)
    assert t["factual"]["same_input_logp"]["changed"]==(8 if fc else 0)
    for metric in ("n","changed","sign_reversals","sum_abs"):
        def total(*names):return sum(a[n][metric] for n in names)
        assert math.isclose(total("all"),total("all_except_cascades","posted_cascade"),abs_tol=1e-12)
        assert math.isclose(total("all_except_cascades"),total("posted_non_cascade","answerers","unposted"),abs_tol=1e-12)
    assert a["posted_cascade"]["n"]==28 and a["posted_cascade"]["changed"]==13
    assert a["posted_non_cascade"]["n"]==243 and a["posted_non_cascade"]["changed"]==(16 if fc else 0)
    assert a["answerers"]["n"]==64 and a["answerers"]["changed"]==(3 if fc else 0)
    assert a["all_except_cascades"]["sign_reversals"]==(3 if fc else 0)
    assert c["noncascade_fraction_of_abs_delta"]==a["all_except_cascades"]["sum_abs"]/a["all"]["sum_abs"]
f=E/"audit49/wiki-RD-s1.json"
w=E/"audit49/wiki-RD-s1-wave2.json"
r=checked(f,"ac678b6597d10c0183d15bb3e251a23a0903d9d4799c3e23952a30b88a42dd12")
b=checked(w,"fcf4952634fbdb361856b860cb726a60284be4c045c7875a5106a8902b5ea4a3")
assert sha(D.parent/"audit49/frontier.py")==r["script"] and sha(D.parent/"audit49/wave2b.py")==b["script"]
assert sha(f)==b["source"] and b["receipts_sha256"]==r["receipt"]==sha(E/"fit48/verified/wiki/RD-s1.json")
for k,v in r["totals"].items():
    assert sum(c.get(k,0) for c in r["by_root_wave"].values())==v
c=b["counts"]
assert c["cuts"]==r["by_root_wave"]["1"]["deletions"]
assert c["gained_slots"]==r["totals"]["immediate_new"] and c["lost_slots"]==r["totals"]["immediate_lost"]
assert c["retained_slots"]==c["identical_tokens"]+c["changed_tokens"]==c["original_slots"]-c["lost_slots"]
assert c["retained_posted_changed_tokens"]<=min(c["changed_tokens"],c["retained_posted"])
print("Verified fit50 inputs, prior paired drift and RD static dispatch.")
sealed=E/"fit50/locked.sha256"
if sealed.exists():
    for p in (sealed,E/"fit50/retired48.sha256"):
        for line in p.read_text().splitlines():
            h,name=line.split("  ")
            if name.startswith("/"):continue
            choices=[path for path in (D.parent/name,E/name) if path.is_file()]
            if choices:assert all(sha(path)==h for path in choices),name
    proofs=[read(E/f"fit48/verified/wiki/{key}-s1.json") for key in ("R0","RD","F-CS","S")]
    assert len({p["initial"] for p in proofs})==len({p["runtime"] for p in proofs})==1
    assert all(p["backend"]=="trainer_forward48" and p["rollouts"]==512 and not p["review"] for p in proofs)
    print("Verified locally present entries of remote manifests and four fit48 receipts.")
for p in sorted((E/"audit50").glob("shadow-*.json")):
    x=read(p)
    assert x["script"]==sha(D/"shadow.py") and x["training_only"]
    y=x["counts"]
    assert y["roots"]>=y["hard_cascades"]>=y["repaired_cascades"]>=0
    assert y["roots_with_rescue"]<=min(y["saved_original_descendants"],y["roots_with_insertion"])
    assert x["contrasts"]["S_vs_FCS"]["changed"]<=y["hard_cascades"]
    assert x["contrasts"]["RD_vs_R0"]["changed"]<=y["repaired_cascades"]
    print("Shadow projection checks passed",p.name)
