"""Read-only MuSiQue training coverage for a complete prefix of 2..5 seeds.

python -B audit72/checkprefix72.py 2
python -B audit72/checkprefix72.py 3 --preflight
python -B audit72/checkprefix72.py 4 --release 4=auditXX/seed4.json

SciPy MILP searches for a nonnegative integer flow between anonymous
histograms. Only exact integer rechecks are accepted. No question-level
records, IDs, output scores, or simulation of new model answers.
"""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

J = Path(__file__).resolve().parents[1]
E = J/"evidence"
sys.path[:0] = [str(J/"audit68"),str(J/"audit69")]
import verify68 as v
import paired_seeds69 as pairs
import compare69 as old

Q = 128
ARMS = ("F-CS","S","R0","RD")
LABELS = {"hard":("cascade","roots"),"deep":("deep","roots"),
          "restored":("any_rescue","roots"),"indirect":("indirect_rescue","roots"),
          "restored_changed":("any_rescue","interaction_changed"),
          "deep_changed":("deep","interaction_changed"),
          "interaction":("all","interaction_changed"),"recursive":("all","RD_vs_R0_changed")}
PARENTS = (("restored","hard"),("indirect","restored"),("deep","hard"),
           ("recursive","hard"),("interaction","hard"),("restored_changed","restored"),
           ("deep_changed","deep"),("restored_changed","interaction"),("deep_changed","interaction"))
PINS = {**old.PINS,
        "audit68/verify68.py":"161e4a78451fd70c523b4e5187d65456b27ce26e372268edc15219879f7a563a",
        "audit69/paired_seeds69.py":"f168e2056948947b8fc5beb2ffb2891e1bd8e868baae1261ea8b56e048270a53",
        "audit69/compare69.py":"9e961f702512de34b50b82171ccded6f612b776d9f1f2fd120b383d14b015b34",
        "audit62/overlap.py":"83179a921f4c283e5794a54b3839bb096e74af7b6fe73ba1d5c8df727072da2e"}


def need(test,reason):
    if not test:
        raise ValueError(reason)


def natural(*values):
    need(all(type(v) is int and v>=0 for v in values),"expected nonnegative integers")


def commitment(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def histogram(mask):
    need(type(mask) is dict and all(len(k)==4 and set(k)<={"0","1"} for k in mask),"four-arm mask")
    natural(*mask.values())
    need(sum(mask.values())==Q,"question denominator")
    return [sum(n for k,n in mask.items() if k.count("1")==i) for i in range(5)]


def transition(previous,current):
    """Old questions from bin j can remain in j or move to j+1 only."""
    need(len(current)==len(previous)+1 and sum(previous)==sum(current)==Q,"transition length")
    natural(*previous,*current)
    moved = [sum(current[j+1:])-sum(previous[j+1:]) for j in range(len(previous))]
    need(all(0<=n<=previous[j] for j,n in enumerate(moved)),"impossible seed transition")
    return moved


def moments(cell,rows,prev):
    k=len(rows)
    need(set(cell)=={"per_seed","number_of_seeds","number_of_runs","every_seed","every_seed_same_arm"}
         and cell["per_seed"]==rows,"per-seed mismatch")
    h,r=cell["number_of_seeds"],cell["number_of_runs"]
    every,same=cell["every_seed"],cell["every_seed_same_arm"]
    natural(*h,*r,every,same)
    for row in rows:
        natural(*row)
        need(len(row)==5 and sum(row)==Q,"arm histogram")
    need(len(h)==k+1 and len(r)==4*k+1 and sum(h)==sum(r)==Q and h[0]==r[0],"prefix population")
    need(sum(i*n for i,n in enumerate(h))==sum(Q-x[0] for x in rows) and
         sum(i*n for i,n in enumerate(r))==sum(i*n for row in rows for i,n in enumerate(row)),
         "prefix incidence")
    need(sum(r[4*(k-1)+1:])<=same<=every==h[k]<=min(Q-row[0] for row in rows),"common-arm support")
    prior = prev["number_of_seeds"] if prev else [rows[0][0], Q-rows[0][0]]
    moves = transition(prior,h)
    need(sum(moves)==Q-rows[-1][0] and moves[-1]==every,"added seed count")
    if prev:
        need(same<=prev["every_seed_same_arm"] and every<=prev["every_seed"],"growing intersection")
    return dict(per_seed=[Q-row[0] for row in rows],union=Q-h[0],every_seed=every,
                every_seed_same_arm=same,number_of_seeds=h,number_of_runs=r,
                new_questions=moves[0],previously_seen_in_added_seed=sum(moves[1:]),
                moved_from_each_prior_bin=moves)


def feasible(masks,series):
    """A path state is (number of positive seeds, total hits, common-arm mask).

    A nonnegative integer flow certifies that some joint anonymous population
    satisfies ALL prefix histograms for this label. This cannot authenticate
    original identities, associations between different labels or raw counts.
    """
    import numpy as np
    from scipy.optimize import milp,LinearConstraint,Bounds
    from scipy.sparse import coo_matrix

    k=len(masks)
    need(2<=k<=5 and len(series)==k-1,"incomplete prefixes")
    constraints=defaultdict(dict)
    rhs={}
    def add(where,ix,value=1):
        constraints[where][ix]=value
    nodes={(0,0,15)}
    upper=[]
    for s,mask in enumerate(masks,1):
        histogram(mask)
        target=series[s-2] if s>1 else None
        if target:
            for field in ("number_of_seeds","number_of_runs"):
                for i,n in enumerate(target[field]):
                    rhs[s,field,i]=n
            rhs[s,"same"]=target["every_seed_same_arm"]
        for key,n in mask.items():
            rhs[s,"mask",key]=n
        destinations=set()
        for state in sorted(nodes):
            a,b,c=state
            for key,n in sorted(mask.items()):
                if not n:
                    continue
                bit=int(key,2)
                dest=(a+int(bit!=0),b+key.count("1"),c&bit)
                u,w,z=dest
                if target and (not target["number_of_seeds"][u] or not target["number_of_runs"][w]
                               or (z and not target["every_seed_same_arm"])):
                    continue
                j=len(upper)
                upper.append(n)
                destinations.add(dest)
                add((s,"mask",key),j)
                if s>1:
                    add((s-1,"flow",state),j,-1)
                    add((s,"number_of_seeds",u),j)
                    add((s,"number_of_runs",w),j)
                    if z:
                        add((s,"same"),j)
                if s<k:
                    add((s,"flow",dest),j)
        nodes=destinations
    need(all(not n or constraints[key] for key,n in rhs.items()),"unsupported positive bin")
    # Remove deterministic zero rows. Never trust a floating point witness
    # without checking every integer equality and bound again.
    equations=[(terms,rhs.get(key,0)) for key,terms in constraints.items() if terms]
    ixs,js,coefs=[],[],[]
    for i,(terms,_) in enumerate(equations):
        for j,value in terms.items():
            ixs.append(i)
            js.append(j)
            coefs.append(value)
    mat=coo_matrix((coefs,(ixs,js)),shape=(len(equations),len(upper))).tocsc()
    targets=np.array([b for _,b in equations])
    answer=milp(np.zeros(len(upper)),integrality=1,bounds=Bounds(0,upper),
                constraints=LinearConstraint(mat,targets,targets),options={"time_limit":20.})
    if answer.x is None:
        if answer.status==2:
            raise ValueError("incompatible cumulative arm, question or intersection counts")
        raise RuntimeError("no integer witness obtained")
    integers=[int(round(v)) for v in answer.x]
    need(all(0<=x<=u for x,u in zip(integers,upper,strict=True)) and
         all(sum(integers[j]*c for j,c in eq.items())==b for eq,b in equations),
         "invalid integer certificate")
    return True


def first_checks(first,paired,ov):
    need(set(first)==set("roots changed_x changed_y changed_both equal_nonzero exclusive different "
                         "opposite x_pos_y_neg x_neg_y_pos different_with_restoration".split()),"first fields")
    old.agree(first,paired)
    info=paired["interaction"]
    d=info["decomposition"]
    need(first["different_with_restoration"]==d["saved"] and
         first["x_pos_y_neg"]<=d["negative"] and first["x_neg_y_pos"]<=d["positive"],"interaction signs")
    for key,expected in (("hard",paired[pairs.X]["cascades"]),("recursive",first["changed_y"]),
                         ("interaction",first["different"]),
                         ("restored_changed",first["different_with_restoration"])):
        need(all(r["counts"][key].get("first",0)==expected for r in ov["runs"].values()),"first overlap")


def seed_checks(seed,doc,paired):
    ov=v.fetch(f"evidence/audit62/overlap-musique-4-s{seed}.json")
    raw=v.fetch(f"evidence/audit50/paired-musique-s{seed}.json")
    heads=[f"{a}-s{seed}" for a in ARMS]
    need(ov["heads"]==heads and set(ov["runs"])==set(heads) and set(ov["questions"])==set(LABELS)
         and ov["runtime"]==v.RUNTIME and ov["first_union"]==raw["union_sha256"]
         and ov["script"]==PINS["audit62/overlap.py"] and paired["seed"]==seed,"overlap source")
    need(set(doc["distinct_questions"])==set(LABELS),"incomplete question labels")
    for label,table in ov["questions"].items():
        hist=histogram(table)
        need(doc["distinct_questions"][label]==dict(any=Q-hist[0],all=hist[4]),"released coverage")
    for i,head in enumerate(heads):
        a=ov["runs"][head]
        path=E/f"audit62/signal-musique-{head}.json"
        data=v.fetch(path.relative_to(J))
        need(a["signal"]==old.pin(path) and a["receipt"]==data["receipt"] and
             data["head"]==head and data["training_only"] is True and
             set(a["counts"])==set(LABELS),"signal binding")
        for label,(stratum,metric) in LABELS.items():
            s=data["strata"][stratum]
            row=Counter(a["counts"][label])
            natural(*row.values())
            pop=sum(n for bits,n in ov["questions"][label].items() if bits[i]=="1")
            need(pop==s["questions"][metric] and row["roots"]==s["counts"][metric] and
                 row["gates_off"]==(s["counts"]["all_gates_off"] if metric=="roots" else 0)
                 and row["first"]<=row["roots"],"arm support")
    for label in LABELS:
        need(len({a["counts"][label].get("first",0) for a in ov["runs"].values()})==1,"shared first batch")
    stats=old.compact(doc,v.fetch(f"evidence/audit65/mask-musique-s{seed}.json"))
    need(doc["totals"]["rollouts"]==2048 and doc["depth"]["hard"]["questions"]==
         doc["distinct_questions"]["deep"]["any"],"seed denominator")
    return ov,stats


def prefix_checks(raw,previous,overlaps,hashes,paired):
    k=len(overlaps)
    need(raw["dataset"]=="musique" and raw["runtime"]==v.RUNTIME and raw["script"]==PINS["audit69/across69.py"]
         and raw["helper"]==PINS["audit62/overlap.py"] and raw["seeds"]==list(range(1,k+1))
         and len(raw["first"])==k and raw["overlap_pins"]==hashes
         and set(raw["questions"])==set(LABELS),"across provenance")
    if previous:
        need(previous["first"]==raw["first"][:-1] and previous["overlap_pins"]==raw["overlap_pins"][:-1],
             "prior first-step release changed")
    for i,ov in enumerate(overlaps):
        first_checks(raw["first"][i],paired[str(i+1)],ov)
    q=raw["questions"]
    out={}
    for key in LABELS:
        rows=[histogram(ov["questions"][key]) for ov in overlaps]
        prev=previous["questions"][key] if previous else None
        out[key]=moments(q[key],rows,prev)
    for child,parent in PARENTS:
        a,b=out[child],out[parent]
        need(all(a[key]<=b[key] for key in ("union","every_seed","every_seed_same_arm")),"subset intersection")
        for x,y in [(a["number_of_seeds"],b["number_of_seeds"]),(a["number_of_runs"],b["number_of_runs"]),
                    *zip(q[child]["per_seed"],q[parent]["per_seed"])]:
            need(all(sum(x[i:])<=sum(y[i:]) for i in range(len(x))),"subset incidence")
    return out


def local(path):
    path=J/Path(path)
    need(path.resolve()==path and J in path.parents,"release must be inside extend46")
    return path


def seed_release(seed,provided,files):
    # Recompute the aggregate, including all depth and timing cross-checks.
    # attest() performs no subprocess invocation or report creation.
    target=v.attest(seed)
    if seed==1:
        prior=v.fetch("audit65/summary.json")
        need(dict(target,scope=prior["scope"])==prior,"seed-one historical summary changed")
        if provided is None:
            return prior
    packet=provided if isinstance(provided,dict) else v.fetch(provided.relative_to(J))
    need(packet["status"]=="checked" and packet["seed"]==seed and packet["missing"]==[]
         and packet["files"]==files and packet["commitment"]==commitment(files)
         and packet["summary"]==target,"bad verification packet or recomputed summary")
    return target


def verify(k=2,*,releases=None,release_dir="audit72",preflight=False):
    need(__debug__,"verify68 needs assertions")
    need(type(k) is int and 2<=k<=5,"use a complete prefix of two through five seeds")
    seq=range(1,k+1)
    override={} if releases is None else releases
    need(type(override) is dict and all(type(i) is int and i in seq for i in override),"invalid seed overrides")
    provided={1:None,2:"audit69/seed2.json",**{i:Path(release_dir)/f"seed{i}.json" for i in range(3,k+1)}}
    provided.update(override)
    need(all(x is not None or i==1 for i,x in provided.items()),"missing verification packet")
    provided={i:local(x) if x is not None and not isinstance(x,dict) else x for i,x in provided.items()}
    prefixes={i:E/f"audit69/across-musique-through-s{i}.json" for i in range(2,k+1)}
    sources={i:v.inventory(i) for i in seq}
    paths=set(prefixes.values()).union(*sources.values(),(J/n for n in PINS))
    paths.update(x for x in provided.values() if isinstance(x,Path))
    missing=sorted(p.relative_to(J).as_posix() for p in paths if not p.is_file())
    if missing or preflight:
        return dict(k=k,status="incomplete" if missing else "files_present_only",missing=missing)
    pins={p:old.pin(p) for p in paths}
    need(all(pins[J/name]==h for name,h in PINS.items()),"frozen input changed")
    paired=pairs.verify(k)["by_seed"]
    per_seed,overlaps,hashes,commits=[],[],[],[]
    for i in seq:
        inventory={p.relative_to(J).as_posix():pins[p] for p in sources[i]}
        summary=seed_release(i,provided[i],inventory)
        commits.append(commitment(inventory))
        ov,stats=seed_checks(i,summary,paired[str(i)])
        overlaps.append(ov)
        hashes.append(pins[E/f"audit62/overlap-musique-4-s{i}.json"])
        per_seed.append(stats)
    series=[]
    history={}
    for i,path in prefixes.items():
        raw=v.fetch(path.relative_to(J))
        history[str(i)]=prefix_checks(raw,series[-1] if series else None,overlaps[:i],hashes[:i],paired)
        series.append(raw)
    for key in LABELS:
        feasible([o["questions"][key] for o in overlaps],[d["questions"][key] for d in series])
    need(all(v.inventory(i)==sources[i] for i in seq) and all(old.pin(p)==h for p,h in pins.items()),
         "inputs changed during verification")
    return dict(status="checked",k=k,missing=[],questions_per_seed=Q,seeds=list(seq),per_seed=per_seed,
                first=series[-1]["first"],questions=history[str(k)],prefixes=history,
                seed_commitments=commits,across_sha256=[pins[path] for path in prefixes.values()],
                scope="Training only. The same 128 questions recur. A shared first batch counts once per seed. "
                      "Each label admits an integer flow consistent with every prefix. Aggregate feasibility "
                      "does not recover question identities, test performance or joint associations across labels.")


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("k",type=int,nargs="?",default=2)
    p.add_argument("--release",action="append",default=[],metavar="SEED=FILE")
    p.add_argument("--release-dir",default="audit72")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args(argv)
    try:
        alt={}
        for value in a.release:
            n,path=value.split("=",1)
            need(int(n) not in alt and path,"duplicate or empty path")
            alt[int(n)]=path
        result=verify(a.k,releases=alt,release_dir=a.release_dir,preflight=a.preflight)
        print(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False))
        return 2 if result["missing"] else 0
    except FileNotFoundError:
        print(json.dumps(dict(status="incomplete")))
        return 2
    except (TypeError,KeyError,AssertionError,AttributeError,ValueError,RuntimeError,IndexError,
            OverflowError,OSError,ImportError) as exc:
        print(json.dumps(dict(status="failed",reason=type(exc).__name__)))
        return 1


if __name__=="__main__":
    raise SystemExit(cli())
