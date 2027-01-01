"""Label-side paired diagnostic for real QA. Pure Python, no I/O or generation.

Use summarize(plan, scores, *, seal, metric, strata=None). See test_errors.py
for a complete synthetic example. A plan assigns source positions BEFORE
looking for accepted posts. Nonposts still require factual + repeat outcomes.

The caller must independently authenticate the blind archive and its seal
and verify all prefixes, inputs, common random streams, readout settings and
policy checkpoints before scoring. This helper checks numeric schema, plan
coverage and digest bindings, not provenance of model output or tokenization.
One invocation = one data source / writer arm / readout policy / schedule /
score unit. Never project a teacher estimate against an EM reference.

Branch meanings for a common assigned source and draw:
  factual  intact answer. repeat  re-execute intact, no masking.
  sham     replay the deletion procedure with no write suppressed.
  actual   suppress the source proposal, re-admit and regenerate downstream.
  Card, EWR, Repair, R0, RD  readouts after each of the five frozen edits.

Archive and label-side fields are deliberately disjoint. This module accepts
neither raw questions nor answer aliases, text, tokens or model predictions.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import math
from fractions import Fraction
import re


RULES = ("Card","EWR","Repair","R0","RD")
BRANCHES = ("factual","repeat","sham","actual")+RULES
STATUS = ("posted","unposted","uncalled")
STRUCTURE = ("exclusive","shared","timely","late","self_only","other","no_root")
GATES = ("binary","alias_present","no_alias")
BOARD = ("question","seed","rollout")
SOURCE = BOARD+("wave","reader")
DRAW = SOURCE+("draw",)
SCHEMA = set(DRAW)|{"cluster"}


def require(ok,why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False,
                             ensure_ascii=False).encode()).hexdigest()


def key(record,names):
    values = tuple(record[n] for n in names)
    require(all(type(v) is int and v>=0 for v in values),"nonnegative anonymous integer indices required")
    return values


def sealed(plan,seal):
    require(type(plan) is list and plan and type(seal) is dict and
            set(seal)=={"plan_sha256","archive_sha256","complete","n_rows","protocol"},
            "missing blind plan or seal")
    require(seal["complete"] is True and type(seal["n_rows"]) is int and seal["n_rows"]==len(plan)
            and seal["protocol"] in ("natural","fixed") and
            isinstance(seal["archive_sha256"],str) and re.fullmatch("[0-9a-f]{64}",seal["archive_sha256"]),
            "incomplete archive or readout protocol")
    clusters,expected,draws = {},set(),defaultdict(set)
    for row in plan:
        require(type(row) is dict and set(row)==SCHEMA,"unexpected field in blind assignment")
        identity = key(row,DRAW)
        c, = key(row,("cluster",))
        require(row["wave"]>0 and identity not in expected,"invalid wave or repeated assignment")
        expected.add(identity)
        draws[identity[:-1]].add(row["draw"])
        require(clusters.setdefault(row["question"],c)==c,"ambiguous support cluster")
    require(digest(plan)==seal["plan_sha256"],"plan was changed after commitment")
    shared = next(iter(draws.values()))
    require(0 in shared and all(s==shared for s in draws.values()),"unmatched continuation draw sets")
    return clusters,sorted(shared)


def validate(plan,scores,seal,metric):
    clusters,draws = sealed(plan,seal)
    require(metric in ("em","teacher_sync"),"select one score unit")
    require(type(scores) is list and len(scores)==len(plan),"require all assigned positions")
    inventory = {}
    for p,s in zip(plan,scores,strict=True):
        require(type(s) is dict and set(s)==set(DRAW)|{"status","structure","protocol","archive_sha256","scores"},
                "unexpected scored record fields")
        identity = key(s,DRAW)
        require(identity==key(p,DRAW) and s["protocol"]==seal["protocol"] and
                s["archive_sha256"]==seal["archive_sha256"],"wrong order, schedule or archive")
        mode,category = s["status"],s["structure"]
        require(mode in STATUS and category in STRUCTURE and
                (mode=="posted")== (category!="no_root"),"invalid source status or routing category")
        source = inventory.setdefault(identity[:-1],dict(status=mode,structure=category,draws={}))
        require((mode,category)==(source["status"],source["structure"]),"status drift within a fixed source")
        required = BRANCHES if mode=="posted" else ("factual","repeat")
        require(type(s["scores"]) is dict and set(s["scores"])==set(required),
                "incomplete branch coverage or invented deletion without a post")
        values = {}
        for branch,value in s["scores"].items():
            require(type(value) is dict and set(value)=={metric},"mixed score units")
            y = value[metric]
            require(type(y) in (float,int) and 0<=y<=1 and math.isfinite(y) and
                    (metric!="em" or y in (0,1)),"invalid score")
            values[branch] = y
        source["draws"][identity[-1]] = values
    return inventory,clusters,draws


def postseal_groups(strata,inventory,seal,metric):
    """One optional, complete partition of *original* boards. Never a subset selector."""
    groups = {}
    binary = {}
    require(type(strata) is list,"expected complete board annotations")
    for row in strata:
        require(type(row) is dict and set(row)==set(BOARD)|{"archive_sha256","group"} and
                row["archive_sha256"]==seal["archive_sha256"],"unbound or extra annotation")
        board = key(row,BOARD)
        label = row["group"]
        require(board not in groups and label in GATES,"duplicate or unknown board annotation")
        require(binary.setdefault(board[0],label=="binary")== (label=="binary"),
                "binary status changed within question")
        groups[board] = label
    require(set(groups)=={k[:3] for k in inventory},"missing or excess board annotations")
    if metric=="teacher_sync":
        for k,v in inventory.items():
            if groups[k[:3]]=="no_alias":
                for scores in v["draws"].values():
                    require(all(scores[b]==0 for b in ("factual","Card","EWR") if b in scores),
                            "ungated score for a deletion-only board without an alias")
    return groups


def mean(rows):
    keys = rows[0].keys()
    require(all(row.keys()==keys for row in rows),"unequal endpoint coverage")
    return {k:math.fsum(row[k] for row in rows)/len(rows) for k in keys}


def signed(x):
    return int(x>0)-int(x<0)


def noise(a,b):
    return {"delta":a-b,"disagree":int(a!=b),"abs":abs(a-b),"sq":(a-b)**2}


def evaluate(values):
    """All estimators use the factual level. References differ by their intact anchor.

    factual - actual is directly comparable to factual - static, with the
    common baseline canceling out in the residual. sham - actual measures
    the change within the replay procedure. We do not subtract a noise floor.
    """
    out = {"level."+b:v for b,v in values.items()}
    for a,b in (("factual","repeat"),("factual","sham"),("repeat","sham")):
        if b in values:
            for name,v in noise(values[a],values[b]).items():
                out[a+"_minus_"+b+"."+name] = v
    if "actual" not in values:
        return out
    forecasts = {r:values["factual"]-values[r] for r in RULES}
    for name,y in forecasts.items():
        out["estimate."+name] = y
    for anchor in ("factual","sham"):
        ref = values[anchor]-values["actual"]
        prefix = anchor+"_minus_actual."
        out[prefix+"credit"] = ref
        out[prefix+"positive"] = int(ref>0)
        out[prefix+"negative"] = int(ref<0)
        out[prefix+"zero"] = int(ref==0)
        losses = {}
        for r,y in forecasts.items():
            # Equivalent to (factual - static) - (anchor - actual).
            # Direct cancellation avoids drift if both terms share the intact score.
            e = (values["actual"]-values[r]) if anchor=="factual" else y-ref
            item = dict(bias=e,mae=abs(e),mse=e*e,under=int(e<0),over=int(e>0),
                        direction_error=int(signed(y)!=signed(ref)),opposite=int(signed(y)*signed(ref)<0),
                        missed=int(y==0 and ref!=0),spurious=int(y!=0 and ref==0),
                        positive=int(y>0),negative=int(y<0),zero=int(y==0))
            losses[r] = item
            out.update({prefix+r+"."+k:v for k,v in item.items()})
        # Earlier rule minus later rule, with recursive methods listed first
        # for direct vs recursive comparisons. Negative signed loss favors the left.
        for a,b in combinations(("EWR","Card","RD","R0","Repair"),2):
            tag = prefix+a+"_minus_"+b+"."
            for key_ in ("mae","mse","direction_error","bias"):
                out[tag+key_] = losses[a][key_]-losses[b][key_]
            x,y = losses[a]["mae"],losses[b]["mae"]
            out[tag+"left_lower"] = int(x<y)
            out[tag+"tie"] = int(x==y)
            out[tag+"right_lower"] = int(x>y)
        for k in ("mae","mse","direction_error","bias"):
            out[prefix+"interaction."+k] = ((losses["RD"][k]-losses["R0"][k])-
                                           (losses["EWR"][k]-losses["Card"][k]))
    return out


def source_metrics(source,draws):
    rows = [source["draws"][d] for d in draws]
    scored = [evaluate(x) for x in rows]
    # Keep E[loss] separate from loss of the mean paired effect.
    levels = mean(rows)
    # Compute signs of mean changes before rounding to floating point.
    exact = {k:sum(Fraction(x[k]) for x in rows)/len(rows) for k in levels}
    aggregate = {k:float(v) for k,v in evaluate(exact).items()}
    if "actual" in levels:
        require(all(math.isclose(aggregate[a+"_minus_actual.credit"],
                                 math.fsum(x[a+"_minus_actual.credit"] for x in scored)/len(rows),
                                 abs_tol=1e-14) for a in ("factual","sham")),"credit arithmetic")
    return dict(draw_zero=scored[draws.index(0)],mean_draw_loss=mean(scored),loss_of_mean=aggregate)


def equal_questions(items):
    """Average slots in rollout, rollouts in seed, seeds in question, then questions."""
    for level in (3,2,1):
        groups = defaultdict(list)
        for unit,stats in items.items():
            groups[unit[:level]].append(stats)
        items = {g:mean(cells) for g,cells in groups.items()}
    return {unit[0]:stats for unit,stats in items.items()}


def coverage(keys,clusters,draws):
    return dict(assigned_sources=len(keys),draw_rows=len(keys)*len(draws),
                rollouts=len({x[:3] for x in keys}),question_seeds=len({x[:2] for x in keys}),
                questions=len({x[0] for x in keys}),support_clusters=len({clusters[x[0]] for x in keys}))


def group(keys,inventory,metrics,clusters,draws,*,detail=False):
    keys = list(keys)
    applicable = [k for k in keys if inventory[k]["status"]=="posted"]
    status = Counter(inventory[k]["status"] for k in keys)
    out = dict(assigned=coverage(keys,clusters,draws),applicable=coverage(applicable,clusters,draws),
               statuses={s:status[s] for s in STATUS},all_assigned=None,posted_only=None)
    if not keys:
        return out
    unrestricted = {}
    for k in keys:
        source = inventory[k]
        initial = metrics[k]["mean_draw_loss"]
        unrestricted[k] = {field:initial[field] for field in (
            "level.factual","level.repeat","factual_minus_repeat.delta","factual_minus_repeat.disagree",
            "factual_minus_repeat.abs","factual_minus_repeat.sq")}
        unrestricted[k].update({s:int(source["status"]==s) for s in STATUS})
    out["all_assigned"] = mean(list(equal_questions(unrestricted).values()))
    if not applicable:
        return out
    result = {}
    for name in ("draw_zero","mean_draw_loss","loss_of_mean"):
        by_question = equal_questions({k:metrics[k][name] for k in applicable})
        result[name] = mean(list(by_question.values()))
        if detail and name=="loss_of_mean":
            # Anonymous cluster sums for paired mean-error reconstruction.
            fields = [k for k in result[name] if k.endswith((".mse",".mae",".direction_error"))
                      and any(part in k for part in ("EWR_minus_Card","RD_minus_R0","interaction"))]
            grouped = defaultdict(list)
            for q,stats in by_question.items():
                grouped[clusters[q]].append(stats)
            out["support_sums"] = dict(scope="posted_only.loss_of_mean",columns=fields,
                rows=[dict(n_questions=len(cells),sums=[math.fsum(c[k] for c in cells) for k in fields])
                      for cells in grouped.values()])
    out["posted_only"] = result
    return out


def summarize(plan,scores,*,seal,metric,strata=None):
    """Validate and aggregate complete post-seal records.

    See example() in test_errors.py. A blind plan row contains nonnegative
    integer question, cluster, seed, rollout, wave, reader and draw indices.
    A scores row repeats the indices except cluster, binds the protocol and
    archive digest and reports observation status, structure and per-branch
    typed scores. Draw zero is the original action stream. Additional draws
    use matched offsets. Never exclude errors or unsuccessful assigned cases.
    """
    inventory,clusters,draws = validate(plan,scores,seal,metric)
    tags = postseal_groups(strata,inventory,seal,metric) if strata is not None else None
    metrics = {k:source_metrics(v,draws) for k,v in inventory.items()}

    def subset(fn):
        return group([k for k,v in inventory.items() if fn(k,v)],inventory,metrics,clusters,draws)

    out = dict(schema=1,metric=metric,protocol=seal["protocol"],draws=draws,
        all=group(inventory,inventory,metrics,clusters,draws,detail=True),
        structures={name:subset(lambda k,v:v["structure"]==name) for name in STRUCTURE},
        by_seed={str(seed):subset(lambda k,v:k[1]==seed) for seed in sorted({k[1] for k in inventory})},
        postseal_alias_groups=None,
        notes=[
            "A score is EM or a synchronized reference likelihood, always the same unit within this report.",
            "Only one policy and readout schedule. All five static edits read the same assigned sources.",
            "Forecast is factual minus static. References are factual minus actual and sham minus actual.",
            "Bias is estimate minus reference. Negative paired loss difference favors the left method.",
            "Direction error includes missed, spurious and opposite signs, with zero treated separately.",
            "Interaction is (RD minus R0) minus (EWR minus Card) on the stated error metric.",
            "Draw zero is the original stream. Mean draw loss averages individual paired losses. "
            "Loss of mean compares mean credits within a source. All sources retain every draw.",
            "Average within rollout, then within training seed, then within question. Give questions equal weight.",
            "All assigned reports factual and repeat results and availability. Missing posts have no "
            "deletion credit. Posted-only means are conditional and cannot establish a policy advantage.",
            "No estimate of noise is subtracted. No statistical test, causal claim or independent replication.",
            "Structural and post-seal strata are descriptive only. Never select branches or questions from them."
        ])
    if tags is not None:
        out["postseal_alias_groups"] = {g:subset(lambda k,v:tags[k[:3]]==g) for g in GATES}
    return out

