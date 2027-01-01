"""Read-only four-arm MuSiQue training-depth verification for one seed.

python -B audit68/check_depth68.py 1
python -B audit68/check_depth68.py --seed 2 --preflight

Exit 0 checked (or files present with --preflight), 1 inconsistent, 2 missing.
Only anonymous training summaries are consumed. No generation or evaluation.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

J = Path(__file__).resolve().parents[1]
E = J / "evidence"
sys.path[:0] = [str(J / "audit65"), str(J / "audit66")]
import check_depth65 as base
import check_run66 as single

need = base.need
ARMS = ("R0","RD","F-CS","S")
# The metadata includes every definition in the frozen seed-one release.
CONTRACT = "17737f85e38b2712241e30c3cd8bce59ac2e3f563043996a4f8c5c91b584dd93"
S1_FULL = "72a8297e5cb1cad943ae3e99d0246e2dfe1842003e098e9e1fcaa83fa877b7b1"
PAIRS = {1:base.PAIR,2:"8c3be4271fa7742e56784e9b696fa1fe713c7dc1281123ce6b0bdf4960acf6e6"}
DEPENDENCIES = {
    "audit65/check_depth65.py": "bcc4b78759e6d06afe0a88cb2cf4c0d12afcc6b499c1a5bc24cce00e205ff387",
    "audit66/check_run66.py": "43dc77e5375a997ef5b17ea9203ab9bd4c57358c81cd692811e81db4901871fb",
    "audit62/check.py": "b49a1d0d5a0a8b9fb60dc2fd970b3903f6ab206bb0815d9438955c9e55fd90da",
    "audit62/validate.py": "6c363e01456459bf7355214e40b9ce4bb58e5bfdd94a3a859dcda6c67fb588a4",
    "audit63/paired_local.py": "a7ca640b9a81aaff0f9d342ca92f28c4be2c23c26a9d7215db7051081be5a82e",
    "audit63/depth63.py": base.SCRIPT, **single.CODE,
}


def heads_for(seed):
    need(type(seed) is int and 1 <= seed <= 5, "MuSiQue seed must be 1 through 5")
    return [f"{arm}-s{seed}" for arm in ARMS]


def inventory(seed):
    """No reading inside evidence files before all mandatory paths exist."""
    heads = heads_for(seed)
    paths = {E/"audit50"/f"paired-musique-s{seed}.json",base.file(heads)}
    for h in heads:
        paths.update(single.files(h).values())
    # Only the first three arms of seed one were required as a prior release.
    # Also verify every existing three-arm archive from the requested seed.
    prior = []
    for triple in combinations(heads,3):
        path = base.file(triple)
        if (seed==1 and list(triple)==base.HEADS[:3]) or path.is_file():
            prior.append(list(triple))
            paths.add(path)
    return heads,prior,paths


def shape(doc,heads):
    invariant = {k:v for k,v in doc.items() if k not in ("heads","runs","pooled")}
    need(sha256(base.canon(invariant).encode()).hexdigest()==CONTRACT and
         doc["dataset"]=="musique" and doc["training_only"] is True and
         doc["runtime"]==base.runs62.RUNTIME and doc["script"]==base.SCRIPT and
         doc["signal_script"]==base.SIGNAL, "depth protocol drift")
    need(doc["heads"]==heads and set(doc["runs"])==set(heads),"wrong seed, order or missing arm")
    for run in doc["runs"].values():
        need(set(run)=={"receipt","signal","steps","summary"} and
             type(run["steps"]) is list and len(run["steps"])==8 and
             all(set(x)=={"step","roots","hard_deep","rd_deep"} for x in run["steps"]),
             "depth run schema")
        base.section(run["summary"],1)
    base.pooled(doc["pooled"],[doc["runs"][h]["summary"] for h in heads])


def compare_prior(doc,prior,triple):
    shape(prior,triple)
    need(all(base.canon(doc["runs"][h])==base.canon(prior["runs"][h]) for h in triple),
         "three-arm results changed")
    remaining, = set(doc["heads"])-set(triple)
    old,new,extra = prior["pooled"],doc["pooled"],doc["runs"][remaining]["summary"]
    for mode in base.MODES:
        for part in ("all",*base.STATES):
            a,b,c = (s[mode][part]["questions"] for s in (old,new,extra))
            for key in base.METRICS:
                base.bounds(b[key],[a[key],c[key]])
    for key,cell in new["hard_to_rd"].items():
        base.bounds(cell["questions"],[s["hard_to_rd"][key]["questions"] for s in (old,extra)])


def check_pair(seed,paired,digest,first):
    need(paired["status"]=="first_update_checked" and paired["dataset"]=="musique"
         and paired["seed"]==seed and paired["step"]==1 and paired["report_sha256"]==digest
         and (seed not in PAIRS or digest==PAIRS[seed]), "paired release mismatch")
    need(paired["receipts_present_for_all"] is True and set(paired["coverage"])==set(ARMS)
         and all(row==dict(receipt=True,shadow=True,decomp=True) for row in paired["coverage"].values()),
         "incomplete paired references")
    need(first["step"]==1 and first["roots"]==paired["static_shadow"]["counts"]["roots"]
         ==paired["paired"]["roots"], "paired denominator mismatch")


def aggregate(seed,doc,heads,pair_pin):
    first = doc["runs"][heads[0]]["steps"][0]
    check_pair(seed,base.pair63.audit("musique",seed),pair_pin,first)
    checked = base.runs62.check(heads)
    initial = checked["first_update"][str(seed)]
    need(initial["complete_four_arms"] and set(initial["heads"])==set(heads),
         "missing first-update reference")
    union = initial["union_sha256"]
    need(base.load(E/"audit50"/f"paired-musique-s{seed}.json")["union_sha256"]==union,
         "wrong first scoring union")
    timing,missing = Counter(),[]
    for head in heads:
        run,profile = doc["runs"][head],checked["runs"][head]
        need(run["steps"][0]==first,"inconsistent first step")
        refs = single.files(head)
        sig = base.load(refs["signal"])
        need(sig["dependencies"]=={**base.runs62.SCRIPTS,"audit61/groups8.py":single.GROUPS},
             "signal dependencies")
        # Cross checks rescue, depth by update, provenance, timing and the
        # independent signal/receipt links for the exact head supplied.
        base.cross(head,run,profile,union,timing,missing)
        single.cost(head,base.load(refs["cost"]),profile,union)
    need(not missing,"evidence disappeared during check")
    return dict(timing)


def verify(seed=1, *, preflight=False):
    heads,prior,paths = inventory(seed)
    missing = sorted(p.relative_to(E).as_posix() for p in paths if not p.is_file())
    if missing or preflight:
        return dict(seed=seed,status="incomplete" if missing else "files_present_only",missing=missing)
    need(__debug__,"timing checks require enabled assertions")
    need(all(base.digest(J/k)==v for k,v in DEPENDENCIES.items()),"verification source drift")
    pins = {p:base.digest(p) for p in paths}
    doc = base.load(base.file(heads))
    pin = pins[base.file(heads)]
    need(seed!=1 or pin==S1_FULL,"seed-one release changed")
    shape(doc,heads)
    old_pins = {}
    for triple in prior:
        path = base.file(triple)
        if triple==base.HEADS[:3]:
            need(pins[path]==base.OLD,"frozen three-arm reference changed")
        compare_prior(doc,base.load(path),triple)
        old_pins[path.name] = pins[path]
    pair_pin = pins[E/"audit50"/f"paired-musique-s{seed}.json"]
    timing = aggregate(seed,doc,heads,pair_pin)
    need(paths==inventory(seed)[2] and all(base.digest(p)==h for p,h in pins.items()),
         "evidence changed during verification")
    return dict(status="four_arms_checked",seed=seed,missing=[],sha256=pin,paired_sha256=pair_pin,
                prior_sha256=old_pins,unchanged_prior_runs=len(set(h for group in prior for h in group)),
                scope="Training proposals only. Roots and rollouts repeat across arms. "
                      "Anonymous question unions verified by bounds only. Missing views remain unscored.",
                runs={h:base.short(doc["runs"][h]["summary"]) for h in heads},
                pooled=base.short(doc["pooled"]),timing=timing)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index",type=int,nargs="?")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--preflight",action="store_true",help="Only check required file presence.")
    args = parser.parse_args(argv)
    if args.index is not None and args.seed is not None and args.index!=args.seed:
        parser.error("conflicting seed arguments")
    seed = next(x for x in (args.seed,args.index,1) if x is not None)
    try:
        out = verify(seed,preflight=args.preflight)
        print(json.dumps(out,separators=(",",":"),allow_nan=False))
        return 2 if out["missing"] else 0
    except FileNotFoundError:
        print(json.dumps(dict(status="incomplete",seed=seed)))
        return 2
    except (ValueError,TypeError,KeyError,IndexError,AssertionError,AttributeError,OverflowError,OSError) as exc:
        print(json.dumps(dict(status="failed",seed=seed,reason=type(exc).__name__)))
        return 1


if __name__=="__main__":
    raise SystemExit(cli())
