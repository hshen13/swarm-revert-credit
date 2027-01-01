"""Training exposure bounds only. python -B audit70/bounds70.py

No labels, outcomes, reader selection or data files except the three released
anonymous summaries. No inference about future trajectories or new answers.
"""
from fractions import Fraction as F
from hashlib import sha256
from math import comb
from pathlib import Path
import json

J = Path(__file__).resolve().parents[1]
FILES = {
    "audit65/summary.json": "2ef91757666e8c951d3d86bbfb725beef9e82ffa73c2e2ffd5aa52be218b63b4",
    "audit69/seed2.json": "f22a4af1d7eb249ce2e98379c547490079142fbfa2c0f5f8931b5cc58b4e1273",
    "evidence/audit69/across-musique-through-s2.json": "d5380939ade1c9267e9ab1f609a105871a5ee1a7496328c1ca8b58900749adbf"}
CODE = {
    "answer57/design.py": "a05d1271a45a93a92b88bc06936c95fa3b77cb1873426bdb12de6d18ca78b69c",
    "audit67/postseal67.py": "bc5dab855323815627d4514f2d46ebf319b2b3260e1803bc2c24c4a92ac4e578",
    "audit67/metrics67.py": "0614312dbc0a8be03241b575651f55f0b5b39029d81f3c8bcc99b4eac44bcc20",
    "audit63/depth63.py": "60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955",
    "audit69/across69.py": "97034111867f170e178d28470cb567cc6391126c927b02fd7fdd9988532491b7"}
N = 128


def need(ok,why):
    if not ok:
        raise ValueError(why)


def checked(path,pin):
    f = J/path
    need(f.resolve()==f,"path alias")
    data = f.read_bytes()
    need(sha256(data).hexdigest()==pin,"changed source or report")
    return data


def load():
    for name,pin in CODE.items():
        checked(name,pin)
    return [json.loads(checked(f,h)) for f,h in FILES.items()]


def expand(hist,n):
    need(len(hist)==n+1 and sum(hist)==N and all(type(v) is int and v>=0 for v in hist),
         "question multiplicity histogram")
    return [i for i in range(1,n+1) for _ in range(hist[i])]


def verify(a,b,across):
    need(b["seed"]==2 and b["status"]=="checked" and b["missing"]==[] and
         across["dataset"]=="musique" and across["seeds"]==[1,2] and
         across["script"]==CODE["audit69/across69.py"],"release mismatch")
    seeds = [a,b["summary"]]
    for label in ("hard","deep"):
        hist = across["questions"][label]
        calls = expand(hist["number_of_runs"],8)
        repeat = expand(hist["number_of_seeds"],2)
        parts = [expand(v,4) for v in hist["per_seed"]]
        need(len(parts)==2 and len(calls)==len(repeat) and sum(calls)==sum(map(sum,parts))
             and sum(repeat)==sum(map(len,parts)) and repeat.count(2)==hist["every_seed"],"overlap")
        for s,c in zip(seeds,parts):
            need(s["distinct_questions"][label]==dict(any=len(c),all=c.count(4)),"question coverage")
    for s,c in zip(seeds,parts):
        z = s["depth"]
        need(s["totals"]["rollouts"]==4*N*4 and z["roots"]==s["totals"]["posts"]==
             s["partition"]["all"]["roots"] and z["hard"]["deep"]==s["partition"]["deep"]["roots"]
             ==s["partition"]["all"]["deep"] and sum(c)<=z["hard"]["deep"]<=z["at_risk"]<=z["roots"],
             "root population")
        # depth63.batch_events asserts repaired losses are a subset after
        # every root. Thus RD deep questions are a subset of hard deep ones.
        # Equal cardinalities are necessary here to reuse the same histogram.
        need(z["hard"]["questions"]==len(c)==z["rd"]["questions"] and
             len(c)<=z["rd"]["deep"]<=z["hard"]["deep"],"cannot transfer deep question coverage")
        for kind in ("hard","rd"):
            r = z[kind]
            need(r["matched"]==0 and r["missing"]==r["deep"] and
                 r["change_bounds"]==[0,r["deep"]-r["both_off"]],"unexpected teacher coverage")
    return seeds,parts,calls,N-across["questions"]["hard"]["number_of_runs"][0]


def miss(d,m):
    """One ideal uniform m-subset of a 16-reader wave with d distinct marks."""
    need(type(m) is int and 1<=m<=16 and type(d) is int and 0<=d<=16,"invalid wave")
    return F(comb(16-d,m),comb(16,m))


def optimize(caps,total,hard,initial,step,choose):
    """Relaxation over d_i>=1, sum d_i=total and sum max(c_i,d_i)<=hard.

    c_i counts hard-positive arm cells in one question (or question/seed).
    With readmission, some of those cells can lose all deep roots. Every
    missing hard cell still requires at least one hard root. Bounds need
    no assignment of individual roots, arms or questions.
    """
    need(0<len(caps)<=total<=hard and sum(caps)<=hard and
         all(type(c) is int and c>0 for c in caps),"incompatible counts")
    values = {(0,0):initial}
    for j,c in enumerate(caps):
        following = {}
        for (used,lost),value in values.items():
            for d in range(1,total-used-(len(caps)-j-1)+1):
                deficit = lost+max(0,c-d)
                if deficit > hard-total:
                    continue
                key = used+d,deficit
                y = step(value,d,c)
                following[key] = choose(following.get(key,y),y)
        values = following
    return choose(y for (used,_),y in values.items() if used==total)


def hit(caps,total,hard,m):
    """Counterfactual sampling on these exact boards. No actual draw.

    Selection shared across arms. Within one question and seed a distinct
    (ordinal,wave,reader) can carry at most c marked arm exposures. Thus
    at least ceil(d/c) distinct marks. For uniform independent frame subsets,
    miss(d,m) <= (1-m/16)^d and miss(a+b,m) <= miss(a,m)*miss(b,m).
    Packing all d in one wave (allowing duplicates to become distinct) gives
    a lower bound on miss. Optimize both sides over unknown allocations.
    """
    p = 1-miss(1,m)
    distinct = optimize(caps,total,hard,0,lambda x,d,c:x+(d+c-1)//c,min)
    lower_miss = optimize(caps,total,hard,F(1),lambda x,d,c:x*miss(min(d,16),m),min)
    lower,upper = 1-(1-p)**distinct,1-lower_miss
    need(p<=lower<=upper<=min(1,p*total),"invalid probability envelope")
    return distinct,lower,upper


def curve(parts,totals,hard):
    rows = []
    for m in range(1,17):
        (n1,l1,u1),(n2,l2,u2) = [hit(c,t,h,m) for c,t,h in zip(parts,totals,hard,strict=True)]
        p = F(m,16)
        rows.append(dict(m=m,uniform_marginals_only=[float(p),float(min(1,p*sum(totals)))],
                         ideal_independent_frames=[float(1-(1-l1)*(1-l2)),float(1-(1-u1)*(1-u2))],
                         expected_marked_exposures=float(p*sum(totals))))
    return dict(distinct_marked_positions_lower_by_seed=[n1,n2],rows=rows)


def envelope(caps,deep,hard,posts,min_supported):
    """Pooled-root and pooled-within-question bounds for an exhaustive census.

    A trajectory with any deep deletion contains two original posts that are
    not deep roots: the final two occupied waves cannot initiate a two-edge
    loss chain. Across c positive runs there are at least 2c such posts.
    Therefore the weight on potentially different estimates in question i
    is at most d_i/(max(d_i,c_i)+2c_i) for a mean over ALL its observed posts.
    """
    need(len(caps)<=min_supported<=N and posts>=hard+2*sum(caps),"question denominators")
    w = optimize(caps,deep,hard,F(0),lambda x,d,c:x+F(d,max(c,d)+2*c),max)
    return dict(posts=posts,deep=deep,affected_questions=len(caps),
                absolute_gap_max_by_root=float(F(deep,posts)),
                affected_fraction_of_128=float(F(len(caps),N)),
                questions_with_posts_lower=min_supported,
                equal_supported_questions_pooled_posts_max=float(w/min_supported),
                equal_128_questions_pooled_posts_if_all_supported_max=float(w/N),
                equal_supported_questions_arbitrary_within_question_weights_max=float(F(len(caps),min_supported)))


def report():
    seeds,parts,all_caps,min_q = verify(*load())
    posts = [s["depth"]["roots"] for s in seeds]
    hard = [s["depth"]["hard"]["deep"] for s in seeds]
    out = {}
    for mode in ("hard","rd"):
        deep = [s["depth"][mode]["deep"] for s in seeds]
        out[mode] = dict(by_seed=[envelope(c,d,h,n,s["distinct_questions"]["hard"]["any"])
                                  for c,d,h,n,s in zip(parts,deep,hard,posts,seeds,strict=True)],
                         pooled=envelope(all_caps,sum(deep),sum(hard),sum(posts),min_q),
                         sampling=curve(parts,deep,hard))
    return dict(status="descriptive_bounds_only",training_questions=N,
        shared_deep_questions_across_seeds=sum(map(len,parts))-len(all_caps),
        observed_reanswer_mae_difference=None,actual_sampling_probability=None,
        fixed_schedule_deep_count=None,comparisons=out,notes=[
        "Training archives only. Hard compares EWR with H1. RD compares RD with R1. "
        "Use identical static readouts for equal boards and a common actual or sham-anchored target.",
        "The absolute difference of absolute errors is at most the binary EM disagreement, "
        "zero outside deep roots. Both signs and zero remain possible. Teacher gates cannot constrain EM.",
        "These are full-census envelopes on the recorded proposals. Averages by root differ from "
        "averaging over questions after pooling all posts within each. Empty questions have no measured edit.",
        "The posted-only nested weights in metrics67 and any new sampled denominator cannot be recovered "
        "from these reports. No prediction for natural or fixed test readouts. Fixed runs can change early waves.",
        "RD losses are a subset of hard losses at every root (depth63). Equal deep question counts "
        "within each seed imply identical question sets, not identical root sets.",
        "Sampling curves condition on replaying the four-wave training frames with every arm sharing "
        "the same position assignment. The event is selecting at least one deep root, not changing EM.",
        "Uniform marginals use only a union bound. The narrower interval additionally assumes independent "
        "uniform subsets across distinct question/seed/ordinal/wave frames. Repeated arms use one draw.",
        "design.py separates frame inputs but uses one deterministic salt. Independence is an idealization, "
        "not certified by code. No salt or width was selected. The fourth wave alone cannot have deep roots."
        ])


if __name__=="__main__":
    print(json.dumps(report(),allow_nan=False,separators=(",",":")))
