"""Independent, label-side EM summaries of static edits versus actual re-answers.

One arm and protocol at a time. The caller must authenticate the full assignment,
score mapping, cluster projection and row order before calling this routine.
A row has no identifier, so a reorder or a missing whole seed in BOTH inputs
cannot be detected here. No raw text, labels, model calls or file access.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import fsum

SOURCE = ("question","seed","rollout","wave","reader")
FIELDS = set(SOURCE) | {"draw","cluster"}
STATUS = ("posted","unposted","uncalled")
INTACT = ("factual","repeat")
RULES = ("Card","H1","EWR","R0","R1","RD","Repair")
BRANCHES = INTACT + ("sham","actual") + RULES
ANCHORS = ("factual","sham")
# Full minus one wave is the paired depth comparison within each admission policy.
DEPTH = (("EWR","H1"),("RD","R1"))
PAIRS = DEPTH + (("H1","Card"),("R1","R0"),("EWR","Card"),("RD","R0"),
                 ("RD","EWR"),("R1","H1"),("R0","Card"),("Repair","EWR"))
LOSS = ("mae","mse","direction_error","bias")


def need(valid, why):
    if not valid:
        raise ValueError(why)


def _inventory(plan, rows, protocol):
    need(type(protocol) is str and protocol in ("natural","fixed"), "unknown protocol")
    need(type(plan) is list and plan and type(rows) is list and len(plan)==len(rows),
         "a nonempty plan and all assigned rows are required")
    clusters, seeds, sources, states = {}, defaultdict(set), {}, {}
    for p,r in zip(plan,rows):
        need(type(p) is dict and set(p)==FIELDS and
             all(type(v) is int and v>=0 for v in p.values()), "invalid anonymous plan")
        need(1 <= p["wave"] <= (4 if protocol=="natural" else 3) and p["reader"]<16, "invalid position")
        slot = tuple(p[k] for k in SOURCE)
        q,seed = slot[:2]
        need(clusters.setdefault(q,p["cluster"]) == p["cluster"], "ambiguous support cluster")
        seeds[q].add(seed)
        need(type(r) is dict and set(r)=={"status","scores"} and type(r["status"]) is str
             and r["status"] in STATUS, "invalid status or extra data")
        state, scores = r["status"],r["scores"]
        need(states.setdefault(slot,state)==state, "source changed status across draws")
        branches = BRANCHES if state=="posted" else INTACT
        need(type(scores) is dict and set(scores)==set(branches), "incomplete or inapplicable intervention")
        need(all(type(v) is int and v in (0,1) for v in scores.values()), "require integer EM outcomes")
        obs = sources.setdefault(slot,{})
        need(p["draw"] not in obs, "duplicate position and draw")
        obs[p["draw"]] = tuple(scores[b] for b in branches)
    all_seeds = set().union(*seeds.values())
    need(all(s==all_seeds for s in seeds.values()), "missing question-seed assignment")
    draws = sorted(next(iter(sources.values())))
    need(draws[0]==0 and all(sorted(d)==draws for d in sources.values()), "unequal continuation streams")
    return sources, states, clusters, draws, sorted(all_seeds)


def _sign(x):
    return int(x>0)-int(x<0)


def _intact(a,b):
    d = a-b
    return {"level.factual":a,"level.repeat":b,"factual_minus_repeat.delta":d,
            "factual_minus_repeat.disagree":int(a!=b),"factual_minus_repeat.abs":abs(d),
            "factual_minus_repeat.sq":d*d}


def _metrics(values):
    """Evaluate losses on one matched draw or exact within-source means."""
    x = dict(zip(BRANCHES,values,strict=True))
    out = _intact(x["factual"],x["repeat"])
    out.update({"level."+k:x[k] for k in BRANCHES[2:]})
    for a in INTACT:
        delta = x[a]-x["sham"]
        out.update({a+"_minus_sham."+k:v for k,v in dict(delta=delta,disagree=int(delta!=0),
                                                        abs=abs(delta),sq=delta*delta).items()})
    estimates = {k:x["factual"]-x[k] for k in RULES}
    out.update({"estimate."+k:v for k,v in estimates.items()})
    for anchor in ANCHORS:
        p = anchor+"_minus_actual."
        ref = x[anchor]-x["actual"]
        out.update({p+"credit":ref,p+"positive":int(ref>0),p+"negative":int(ref<0),p+"zero":int(ref==0)})
        losses = {}
        for name,y in estimates.items():
            err = y-ref
            losses[name] = dict(bias=err,mae=abs(err),mse=err**2,under=int(err<0),over=int(err>0),
                direction_error=int(_sign(y)!=_sign(ref)),opposite=int(y*ref<0),
                missed=int(y==0 and ref!=0),spurious=int(y!=0 and ref==0),
                positive=int(y>0),negative=int(y<0),zero=int(y==0))
            out.update({p+name+"."+k:v for k,v in losses[name].items()})
        for a,b in PAIRS:
            tag = p+a+"_minus_"+b+"."
            left,right = losses[a],losses[b]
            for key in LOSS:
                out[tag+key] = left[key]-right[key]
            d = left["mae"]-right["mae"]
            out.update({tag+"left_lower":int(d<0),tag+"right_lower":int(d>0),tag+"tie":int(d==0),
                        tag+"disagree":int(estimates[a]!=estimates[b])})
        for key in LOSS:
            out[p+"interaction."+key] = out[p+"RD_minus_R0."+key]-out[p+"EWR_minus_Card."+key]
            out[p+"depth_interaction."+key] = out[p+"RD_minus_R1."+key]-out[p+"EWR_minus_H1."+key]
    return {k:float(v) for k,v in out.items()}


def _denominators(slots):
    # No equal weighting of a raw pile of rows. Each question has mass one.
    positions = Counter(k[:3] for k in slots)
    rollouts = Counter(k[:2] for k in positions)
    seeds = Counter(k[0] for k in rollouts)
    return {k:positions[k]*rollouts[k[:2]]*seeds[k[0]] for k in positions}


def _coverage(slots,clusters,nd):
    qs = {k[0] for k in slots}
    return dict(assigned_sources=len(slots),draw_rows=len(slots)*nd,questions=len(qs),
                rollouts=len({k[:3] for k in slots}),question_seeds=len({k[:2] for k in slots}),
                support_clusters=len({clusters[q] for q in qs}))


def _mixture(hist, nq, evaluate):
    # Collapse identical score patterns, not questions. Histogram weights are
    # counts divided by the product of denominators within a question.
    masses = Counter()
    for (key,den),count in hist.items():
        masses[key] += Fraction(count,den)
    need(sum(masses.values())==nq, "lost question weight")
    # Keep only a small block of expanded metrics, even with many draws.
    entries = sorted(masses.items())
    blocks = []
    for start in range(0,len(entries),128):
        cells = [(float(mass/nq),evaluate(key)) for key,mass in entries[start:start+128]]
        blocks.append({k:fsum(w*v[k] for w,v in cells) for k in cells[0][1]})
    return {k:fsum(block[k] for block in blocks) for k in blocks[0]}


def _all_assigned(key):
    state,a,b = key
    return {**_intact(a,b),**{s:int(state==s) for s in STATUS}}


def _group(keys, sources, states, clusters, draws, evaluate, *, support=False):
    keys = list(keys)
    nd = len(draws)
    posted = sorted(k for k in keys if states[k]=="posted")
    statuses = Counter(states[k] for k in keys)
    out = dict(assigned=_coverage(keys,clusters,nd),applicable=_coverage(posted,clusters,nd),
               statuses={s:statuses[s] for s in STATUS},all_assigned=None,posted_only=None)
    if not keys:
        return out
    denominators = _denominators(keys)
    intact = Counter()
    for k in keys:
        for x in sources[k].values():
            intact[((states[k],x[0],x[1]),denominators[k[:3]]*nd)] += 1
    out["all_assigned"] = _mixture(intact,out["assigned"]["questions"],_all_assigned)
    if not posted:
        return out
    denominators = _denominators(posted)
    zero, individual, averaged = Counter(),Counter(),Counter()
    # Anonymous sums, never keyed by support IDs or question numbers in output.
    cols = [anchor+"_minus_actual."+a+"_minus_"+b+"."+key for anchor in ANCHORS
            for a,b in DEPTH for key in ("mae","mse","direction_error","disagree")]
    members, totals = defaultdict(set),defaultdict(Counter)
    for k in posted:
        obs,den = sources[k],denominators[k[:3]]
        zero[(obs[0],den)] += 1
        avg = obs[0]
        if nd > 1:
            for x in obs.values():
                individual[(x,den*nd)] += 1
            avg = tuple(Fraction(sum(col),nd) for col in zip(*obs.values()))
            averaged[(avg,den)] += 1
        if support:
            cluster = clusters[k[0]]
            members[cluster].add(k[0])
            vals = evaluate(avg)
            for field in cols:
                totals[cluster][field] += vals[field]/den
    n = out["applicable"]["questions"]
    first = _mixture(zero,n,evaluate)
    out["posted_only"] = dict(draw_zero=first,
        mean_draw_loss=_mixture(individual,n,evaluate) if nd>1 else first.copy(),
        loss_of_mean=_mixture(averaged,n,evaluate) if nd>1 else first.copy())
    if support:
        out["support_sums"] = dict(scope="posted_only.loss_of_mean",columns=cols,
            rows=[dict(n_questions=len(members[c]),sums=[totals[c][k] for k in cols]) for c in sorted(members)])
    return out


def summarize(plan, rows, *, protocol):
    """Return anonymous EM summaries for a nonempty supplied assignment.

    Each plan entry contains nonnegative integer question, cluster, seed,
    rollout, wave, reader, draw. Rows are positional dicts with status and
    scores only. Only posted assignments have a deletion and static answers.
    Natural wave four alone is valid. A protocol's inner wave summary only
    includes waves present in the supplied plan, including zero-post waves.
    """
    sources, states, clusters, draws, seeds = _inventory(plan,rows,protocol)
    waves = sorted({k[3] for k in sources})
    evaluate = lru_cache(maxsize=512)(_metrics)
    def group(keys,detail=False):
        return _group(keys,sources,states,clusters,draws,evaluate,support=detail)
    try:
        return dict(schema=67,metric="em",protocol=protocol,draws=draws,
                    all=group(sources,True),
                    by_seed={str(s):group(k for k in sources if k[1]==s) for s in seeds},
                    by_wave={str(w):group(k for k in sources if k[3]==w) for w in waves},
                    notes=[
                        "Single-arm scoring after external verification of the assignment, archive and row order.",
                        "All assigned positions have factual and repeat EM. No post means no intervention outcome.",
                        "Posted-only means condition on a post. Each rule uses exactly the same posted sources.",
                        "Average over positions per rollout, rollouts per seed, seeds per question, then questions.",
                        "Each conditional denominator includes only contributing units. Counts are unweighted.",
                        "Forecast = factual minus static. Reference = factual or sham minus actual.",
                        "Negative EWR_minus_H1 or RD_minus_R1 paired loss indicates lower full-recursion error.",
                        "Left_lower and right_lower compare absolute errors. Disagree compares static forecasts.",
                        "Interaction = (RD minus R0) minus (EWR minus Card) on the stated loss. "
                        "Depth interaction uses R1 and H1 in place of R0 and Card.",
                        "Draw zero is the original stream. Mean draw loss averages matched draw losses. "
                        "Loss of mean scores within-source mean effects. Repetitions are not independent samples.",
                        "Noise is reported separately without subtraction. No inference about training gains."
                    ])
    finally:
        evaluate.cache_clear()
