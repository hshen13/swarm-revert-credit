"""Recompute descriptive opportunity counts from released anonymous histograms.

    python -B audit71/nested71.py

No sampling, model calls or new answers. All calculations condition on the
previously observed natural trajectories. The one-choice counterfactuals
are sensitivity calculations, separate from answer57's per-wave assignment.
"""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from math import comb, prod
from pathlib import Path
import json

J = Path(__file__).resolve().parents[1]
MASS = "evidence/audit70/mass-musique-s1-s2.json"
EXPOSURE = "evidence/audit70/exposure-musique-s1-s2.json"
PINS = {
    MASS:"481f85f77428fafc19aadbf9646c47ef96675822a4747aa05641883c354dd81c",
    EXPOSURE:"df1107def3636dba1b2d72f35db92a591983eb234145fc2c80d9f28132b8c771",
    "audit70/mass70.py":"625533ef54434dee57d99f30e370638014fc3a2d115533707cd9a15c31988c06",
    "audit70/exposure70.py":"2ce769990299b0d62765effa8174ddf3f911b5459d500e1b9d064c098e9d38ea",
    "answer57/design.py":"a05d1271a45a93a92b88bc06936c95fa3b77cb1873426bdb12de6d18ca78b69c",
    "audit67/metrics67.py":"0614312dbc0a8be03241b575651f55f0b5b39029d81f3c8bcc99b4eac44bcc20"}
ARMS = ("F-CS","S","R0","RD")
MODES = ("hard","rd")
QUESTIONS = 128


def need(valid, reason):
    if not valid:
        raise ValueError(reason)


def unique(items):
    need(len(items)==len(dict(items)),"duplicate JSON key")
    return dict(items)


def load():
    out = {}
    for name,pin in PINS.items():
        path = J/name
        need(path.resolve()==path,"path alias")
        raw = path.read_bytes()
        need(sha256(raw).hexdigest()==pin,"frozen source or summary mismatch")
        if name in (MASS,EXPOSURE):
            out[name] = json.loads(raw,object_pairs_hook=unique)
    return out[MASS],out[EXPOSURE]


def histogram(rows,width):
    need(type(rows) is list and rows and all(type(r) is list and len(r)==width and
         all(type(n) is int and n>=0 for n in r) and r[-1]>0 for r in rows),"bad frequency row")
    need(len({tuple(r[:-1]) for r in rows})==len(rows),"repeated histogram cell")


def projection(arm,mode,record,release):
    """Convert to (supported seeds, supported trajectories, posts, deep, count)."""
    rows = record["hist"]
    histogram(rows,6)
    need(record["questions"]==QUESTIONS and sum(r[-1] for r in rows)==1024,"training coverage")
    for s,t,n,h,r,_ in rows:
        need(s==2 and 1<=t<=4 and n<=64 and r<=h<=n and (not h or h+2<=n),
             "invalid denominator or descendant subset")
    # The reported trajectory support must hold even accounting for empty boards.
    for t in range(1,5):
        count = sum(f for _,u,_,_,_,f in rows if u==t)
        supported = sum(f for _,u,n,_,_,f in rows if u==t and n)
        need(count%4==0 and count*t==4*supported,"trajectory support mismatch")
    data = [(s,t,n,(h if mode=="hard" else r),f) for s,t,n,h,r,f in rows if n]
    total = sum(F(f,QUESTIONS*s*t) for s,t,_,_,f in data)
    mass = sum((F(f*d,QUESTIONS*s*t*n) for s,t,n,d,f in data),F())
    need(total==1,"weights are not normalized")
    ref = release["pooled"][mode]["per_arm"][arm]
    npost = sum(n*f for _,_,n,_,f in data)
    ntraj = sum(f for *_,f in data)
    ndeep = sum(d*f for _,_,_,d,f in data)
    need(ref["posted_questions"]==128 and ref["posted_question_seeds"]==256
         and ref["posted_rollouts"]==ntraj and ref["posts"]==npost and ref["deep"]==ndeep
         and F(ref["posted_nested_mass"])==mass,"arm census mismatch")
    parts = [z[mode]["per_arm"][arm] for z in release["seeds"]]
    for k in ("posted_question_seeds","posted_rollouts","posts","deep"):
        need(ref[k]==sum(z[k] for z in parts),"two-seed total")
    need(all(z["posted_questions"]==128 for z in parts) and
         2*mass==sum(F(z["posted_nested_mass"]) for z in parts),"seed mass")
    need(max(z["deep_questions"] for z in parts)<=ref["deep_questions"]<=
         min(sum(z["deep_questions"] for z in parts),sum(f for _,_,_,d,f in data if d)),"question support")
    return data,mass


def one_choice(data,frame):
    """One choice per trajectory. A hit means a structural deep root only.

    For one of 64 potential slots, inclusion = 1/64 even after a stop. For
    one from n observed posts, inclusion = 1/n on a nonempty trajectory.
    With known census weight w, the Horvitz-Thompson contribution per hit
    is w/inclusion. The expected mass uses only marginals. Probability of
    any hit and variance below additionally assume independent draws.
    """
    need(frame in ("potential","posted"),"invalid one-choice frame")
    p0,p1 = F(1),F()
    expected = variance = mass = eligible = maximum = F()
    for s,t,n,d,f in data:
        size = 64 if frame=="potential" else n
        need(0< n <=size and 0<=d<=n and f>0,"invalid sampling frame")
        eligible += F(f*n,size)
        if not d:
            continue
        p = F(d,size)
        weight = F(size,QUESTIONS*s*t*n)
        expected += f*p
        maximum = max(maximum,p)
        mass += f*p*weight
        variance += f*p*(1-p)*weight**2
        # Convolution of the zero and exactly-one coefficients across f rows.
        q0,q1 = (1-p)**f,f*p*(1-p)**(f-1)
        p0,p1 = p0*q0,p1*q0+p0*q1
    need(maximum<=1-p0<=min(1,expected) and p0+p1<=1,"hit probability")
    return dict(expected_posted_choices=float(eligible),expected_deep_choices=float(expected),
                ratio_expected_deep_to_expected_posted=float(expected/eligible) if eligible else None,
                marginal_any_bounds=[float(maximum),float(min(1,expected))],
                independent_any=float(1-p0),independent_at_least_two=float(1-p0-p1),
                expected_HT_mass=str(mass),independent_HT_structural_variance=float(variance))


def miss(d,m):
    need(type(m) is int and 1<=m<=16 and type(d) is int and 0<=d<=16,"wave size")
    return F(comb(16-d,m),comb(16,m))


def wave_one(data):
    """One potential reader per wave on the natural four-wave frame.

    Per-arm d counts lack wave allocation. All marked rows have d<=2.
    For two marks in a single wave, miss is 14/16. If in two different
    independent waves it is (15/16)^2. Take the envelope over both cases.
    """
    need(all(d<=2 for _,_,_,d,_ in data),"additional within-wave allocation needed")
    n = sum(d*f for _,_,_,d,f in data)
    lo = 1-miss(1,1)**n
    hi = 1-prod(miss(d,1)**f for _,_,_,d,f in data)
    return dict(assigned=4096,expected_posted_choices=sum(a*f for _,_,a,_,f in data)/16,
                expected_deep_choices=n/16,ratio_expected_deep_to_expected_posted=n/sum(a*f for _,_,a,_,f in data),
                independent_frames_any_bounds=[float(lo),float(hi)],
                marginal_any_bounds=[1/16 if n else 0,min(1,n/16)])


def shared(mass,release,mode):
    """Across-arm audit. A shared (question,seed,ordinal,wave) uses ONE subset."""
    offset = MODES.index(mode)
    observed = release["pooled"][mode]
    positions,frames = Counter(),Counter()
    for name,counts,maxd in (("shared_positions",positions,4),("shared_frames",frames,16)):
        table = mass[name]
        histogram(table,3)
        for row in table:
            hard,rd,f = row
            need(0<hard<=maxd and rd<=hard,"shared support")
            if row[offset]:
                counts[row[offset]]+=f
    need({str(k):n for k,n in positions.items()}==observed["position_multiplicity"]
         and {str(k):n for k,n in frames.items()}==observed["frame_multiplicity"]
         and sum(d*f for d,f in positions.items())==observed["deep"]
         and sum(positions.values())==observed["distinct_positions"]==sum(d*f for d,f in frames.items()),
         "shared position accounting")
    curve = []
    need(len(observed["ideal_hit"])==16,"missing widths")
    for m in range(1,17):
        none = prod(miss(d,m)**f for d,f in frames.items())
        need(float(1-none)==observed["ideal_hit"][m-1],"independent-frame probability mismatch")
        # Even without cross-frame independence one *entire* frame is a
        # lower bound on at least one hit if each subset is uniform.
        low = max(1-miss(d,m) for d in frames)
        high = min(1,sum(f*(1-miss(d,m)) for d,f in frames.items()))
        need(low<=1-none<=high,"invalid frame bounds")
        curve.append(dict(m=m,uniform_frame_any_bounds=[float(low),float(high)],
                          independent_frames_any=float(1-none),independent_frames_miss=float(none),
                          expected_distinct_marks=observed["distinct_positions"]*m/16))
    return dict(distinct_positions=sum(positions.values()),distinct_frames=sum(frames.values()),
                hypothetical_widths=curve)


def check(mass,release):
    need(mass["training_only"] is release["training_only"] is True and
         mass["runtime"]==release["runtime"] and mass["script"]==PINS["audit70/mass70.py"] and
         release["source"]==PINS["audit70/exposure70.py"] and len(release["seeds"])==2 and
         set(mass["arms"])==set(ARMS) and set(mass["receipts"])==
         {a+"-s"+str(s) for a in ARMS for s in (1,2)},"summary provenance")
    histogram(mass["pooled"],4)
    need(sum(f for *_,f in mass["pooled"])==QUESTIONS and all(0<=r<=h<=n and n>0
         for n,h,r,f in mass["pooled"]),"pooled denominator")
    output = {}
    for mode in MODES:
        arms = {}
        for arm in ARMS:
            record = mass["arms"][arm]
            terminal = Counter()
            for s in (1,2):
                terminal.update(release["terminal_wave"][f"{arm}-s{s}"])
            need(dict(terminal)==record["terminal"] and sum(terminal.values())==1024,"termination counts")
            data,weight = projection(arm,mode,record,release)
            a,b = one_choice(data,"potential"),one_choice(data,"posted")
            need(F(a["expected_HT_mass"])==F(b["expected_HT_mass"])==weight,"weighted identity")
            supported = sum(f for *_,f in data)
            arms[arm] = dict(posted_trajectories=supported,empty_trajectories=1024-supported,
                posts=sum(n*f for _,_,n,_,f in data),deep=sum(d*f for _,_,_,d,f in data),
                census_nested_mass=str(weight),census_abs_EM_MAE_gap_bound_pp=float(weight*100),
                hypothetical_one_of_64=a,hypothetical_one_post_if_nonempty=b,
                answer57_one_per_wave=wave_one(data))
        pooled = [(n,h if mode=="hard" else r,f) for n,h,r,f in mass["pooled"]]
        z = release["pooled"][mode]
        by_q = sum(F(d*f,QUESTIONS*n) for n,d,f in pooled)
        need(sum(n*f for n,_,f in pooled)==sum(a["posts"] for a in arms.values())==z["posts"] and
             sum(d*f for _,d,f in pooled)==sum(a["deep"] for a in arms.values())==z["deep"] and
             sum(f for _,d,f in pooled if d)==z["deep_questions"] and F(z["pooled_by_question"])==by_q,
             "pooled totals")
        output[mode] = dict(arms=arms,pooled_posts_by_question_mass=str(by_q),
                            pooled_deep_questions=z["deep_questions"],shared_wave=shared(mass,release,mode))
    return dict(status="training_histogram_checked",observed_EM_MAE_gap=None,
                fixed_stop_exposure=None,actual_draw_probability=None,results=output,
                definitions=[
                    "Hard compares EWR to H1. RD compares RD to R1. A mark is a root with later original "
                    "loss beyond the next wave. Only the recorded natural training trajectories are covered.",
                    "A common reference and reuse on identical boards bound the absolute difference of "
                    "EM absolute errors by the mark indicator. No answers were regenerated.",
                    "Census weight w = 1/(128*s*t*n) for s supported seeds, t supported trajectories "
                    "in this question-seed and n posts on the trajectory. Empty boards have no deletion.",
                    "Two mathematical benchmarks use a common random ranking of the 64 potential positions "
                    "within each trajectory across arms. Take the first position (pi=1/64), or the first "
                    "posted position on a nonempty board (pi=1/n). The latter uses post status and can "
                    "break common-position pairing. Neither is the frozen assignment.",
                    "The Horvitz-Thompson (HT) structural total sums w/pi at selected marked posts "
                    "when all census weights are known. It is a diagnostic only. A sample-renormalized "
                    "posted-only mean as in metrics67 can target a different quantity.",
                    "The existing answer57 design takes m readers per wave without replacement (pi=m/16), "
                    "sharing positions across arms and common waves. m=1 assigns four positions per natural "
                    "trajectory. Joint inclusion of distinct readers in a wave is m*(m-1)/(16*15).",
                    "Expected counts use uniform marginals. Independent probabilities and HT variances "
                    "additionally assume independent ideal drawings across trajectories or wave frames, "
                    "not independent outcomes. A single deterministic salt does not establish this.",
                    "Ratios refer to expected counts, never realized fractions. Policies may have different "
                    "numbers of eligible posts. These counts cannot measure runtime or monetary cost.",
                    "No claims about the relative quality of policies, future data, fixed-stop trajectories "
                    "or actual detection. No new assignment, subset, salt, width or policy was chosen."
                ])


def report():
    return check(*load())


if __name__=="__main__":
    print(json.dumps(report(),allow_nan=False,separators=(",",":")))
