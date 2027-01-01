"""Exact on-policy gradient experiment. Python 3.10+, standard library."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import task

PIN = "edb23036a9ac7be5526ac8a81800e48a9d6f101acda5ebde59040d96c446bff7"
ARMS = ("Card","EWR","R0","RD","Team","Rerun")
CONTEXTS = ("sole","irrelevant","alias_good","alias_bad","exact_good","exact_bad",
            "switch_good","switch_bad")
ROLES = ("both","router","clerk")
START = (.25,.5,.75)
STEPS = 32


def design():
    def rank(c):
        return sha256(("finite-v1/%d/%d/%d"%c).encode("ascii")).digest()
    stocks = sorted(((a,b,c) for a in range(1,9) for b in range(a,9)
                     for c in (9,10)),key=rank)
    manifest = {}
    for split,subset in (("train",stocks[:32]),("held",stocks[32:48])):
        material = []
        for stock in subset:
            worlds = task.create_block(stock)
            task.check(len(set(worlds))==16,"unbalanced worlds")
            for w in worlds:
                candidates = tuple(product(*w.ledgers))
                task.check(len(set(task.solve(stock,*v)[0] for v in candidates))==4 and
                           all(task.solve(stock,*v)[1]==1 for v in candidates),"ambiguous target")
                for s in (0,1):
                    ledger = w.ledgers[s]
                    active = w.route[s]
                    # In any world, relabel current -> 1, other -> 0.
                    for a,b in product((0,1),repeat=2):
                        selected = active if a else 1-active
                        output = ledger[selected if b else 1-selected]
                        task.check((output==task.truth(w)[s])==(a==b),"relabeling mismatch")
                material.append((w.stock,w.route,w.ledgers,task.truth(w)))
        manifest[split] = dict(stocks=subset,worlds=len(material),digest=task.stable(material))
    return manifest


def candidates(context,primary):
    # Each attempt is (sender, slot, name). Distinct aliases have different names.
    first = ("primary",primary,"normal") if context!="irrelevant" else ("primary",None,"unused")
    if context in ("sole","irrelevant"):
        return [first]
    channel,kind = context.split("_")
    return [first,("standby",int(kind=="good"),"alias" if channel=="alias" else "normal")]


def admit(raw):
    kept = []
    for post in raw:
        if not any(p[1:]==post[1:] for p in kept):
            kept.append(post)
    return kept


def live(context,posts):
    # Preserve encounter order. In the switch context the same clerk accepts both tickets.
    groups = {}
    for sender,ticket,name in posts:
        if ticket is not None:
            groups.setdefault(0 if context.startswith("switch") else ticket,[]).append(ticket)
    return groups


def dispatch(context,posts,draws):
    return {agent:slots[0] if draws[agent] else 1-slots[0]
            for agent,slots in live(context,posts).items()}


def terminal(reports):
    return sum(reports.values())/len(reports) if reports else .5


def pattern(context,arm,a,x,y):
    draws = (x,y)
    raw = candidates(context,a)
    admitted = admit(raw)
    reports = dispatch(context,admitted,draws)
    factual = terminal(reports)
    surviving = admit(raw[1:])
    actual = terminal(dispatch(context,surviving,draws))
    if arm=="Team":
        edited = 0.
    elif arm=="Rerun":
        edited = actual
    else:
        remaining = surviving if arm in ("R0","RD") else admitted[1:]
        valid = live(context,remaining)
        edited = terminal({k:v for k,v in reports.items() if arm in ("Card","R0") or k in valid})
    clerk = []
    for k in reports:
        after = terminal({j:v for j,v in reports.items() if j!=k})
        clerk.append((draws[k],factual if arm=="Team" else factual-after))
    return factual,actual,factual-edited,clerk


def inventory():
    return {(context,arm):[(a,x,y,*pattern(context,arm,a,x,y))
                for a,x,y in product((0,1),repeat=3)] for context,arm in product(CONTEXTS,ARMS)}


def moments(rows,p,q):
    # Exact expectation over both sides: a unilateral credit is multiplied by the
    # unaffected side's score. Doubling gives the shared-logit gradient.
    u = v = u2 = nz = credit = err = gain = harm = gp = gq = 0.
    for a,x,y,score,cut,c,clerks in rows:
        prob = (p if a else 1-p)*(q if x else 1-q)*(q if y else 1-q)
        u += prob*score
        u2 += prob*score*score
        v += prob*cut
        nz += prob*(score>0)
        credit += prob*c
        err += prob*(c-score+cut)**2
        gain += prob*(score>cut)
        harm += prob*(score<cut)
        gp += prob*c*(a-p)
        for followed,signal in clerks:
            gq += prob*signal*(followed-q)
    return dict(success=u*u,downstream=u,cut=v,delta=u-v,vs_silent=u-.5,team_vs_silent=u*u-.25,
                primary_signal=credit*u,rerun_credit=(u-v)*u,mse=err*u2,beneficial=gain*nz,
                harmful=harm*nz,g_router=2*gp*u,g_clerk=2*gq*u)


def sigmoid(x):
    return 1/(1+math.exp(-x))


def fit(bank,contexts,arm,role,p0,q0):
    a = math.log(p0/(1-p0))
    b = math.log(q0/(1-q0))
    history = []
    snapshots = {}
    for step in range(STEPS+1):
        p,q = sigmoid(a),sigmoid(b)
        state = {c:moments(bank[c,arm],p,q) for c in contexts}
        dp = fmean(x["g_router"] for x in state.values()) if role!="clerk" else 0.
        dq = fmean(x["g_clerk"] for x in state.values()) if role!="router" else 0.
        history.append([a,b,dp,dq])
        if step in (0,STEPS):
            snapshots[str(step)] = state
        if step<STEPS:
            a += dp
            b += dq
    return dict(arm=arm,role=role,train="mix" if len(contexts)>1 else contexts[0],
                p0=p0,q0=q0,history=history,endpoints=snapshots)

def aggregate(runs):
    cells = {}
    for trial in runs:
        for step,state in trial["endpoints"].items():
            for context,metrics in state.items():
                labels = (context,"all") if trial["train"]=="mix" else (context,)
                for name in labels:
                    key = (trial["train"],trial["role"],step,name)
                    cells.setdefault(key,{}).setdefault(trial["arm"],[]).append(metrics)
    for (train,role,step,context),byarm in cells.items():
        values = {}
        for arm in ARMS:
            rows = byarm[arm]
            task.check(len(rows)==(72 if context=="all" else 9),"incomplete paired grid")
            values[arm] = {k:fmean(m[k] for m in rows) for k in rows[0]}
        for name,a,b in (("D0","EWR","Card"),("D1","RD","R0"),("interaction","D1","D0")):
            values[name] = {k:values[a][k]-values[b][k] for k in values[a]}
        for arm,result in values.items():
            yield dict(train=train,role=role,step=step,context=context,arm=arm,**result)


def main(out):
    task.check(sha256((D/"PROTOCOL.md").read_bytes()).hexdigest()==PIN,"protocol drift")
    task.check(not out.exists(),"use a new directory")
    data = design()
    bank = inventory()
    runs = [fit(bank,contexts,arm,role,p,q)
            for contexts in [CONTEXTS,*[(c,) for c in CONTEXTS]]
            for role,p,q,arm in product(ROLES,START,START,ARMS)]
    task.check(len(runs)==1458,"incomplete training")
    out.mkdir()
    full = dict(protocol=PIN,design=data,history_columns=["router_logit","clerk_logit",
            "applied_router_direction","applied_clerk_direction"],runs=runs)
    payload = json.dumps(full,separators=(",",":"),allow_nan=False).encode()
    (out/"all.json.gz").write_bytes(gzip.compress(payload,mtime=0))
    summaries = list(aggregate(runs))
    with (out/"means.csv").open("x",encoding="ascii",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print("complete finite-policy run, awaiting verification")


if __name__=="__main__":
    main(Path(sys.argv[1]))

