"""Independent reconstruction by closed form. Imports neither fit nor task."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product,permutations
import json
import math
from pathlib import Path
from random import Random
import sys

PIN = "edb23036a9ac7be5526ac8a81800e48a9d6f101acda5ebde59040d96c446bff7"
MODES = ["irrelevant","sole","exact_bad","exact_good","switch_bad","switch_good",
         "alias_bad","alias_good"]
RULES = ["Rerun","Team","R0","RD","EWR","Card"]


def check(ok,message):
    if not ok:
        raise ValueError(message)


def stable(v):
    return sha256(json.dumps(["two-stage-allocation-v1",v],separators=(",",":")).encode()).hexdigest()


def independent_block(s):
    rng = Random(int(stable(["ledger",s]),16))
    available = list(product(*[range(m+1) for m in s]))
    pool = list(product(range(1,8),repeat=3))
    while True:
        x,y,u,v = rng.sample(pool,4)
        optima = set()
        for A,B in product((x,y),(u,v)):
            scores = [sum(a*i for a,i in zip(A,k))*sum(b*(n-i) for b,n,i in zip(B,s,k))
                      for k in available]
            high = max(scores)
            if scores.count(high)==1:
                optima.add(available[scores.index(high)])
        if len(optima)==4:
            break
    labels = defaultdict(int)
    for A,B in product(permutations((x,y)),permutations((u,v))):
        for i,j in product(range(2),repeat=2):
            current = (A[i],B[j])
            labels[current] += 1
            yield (s,(i,j),(A,B),current)
    check(sorted(labels.values())==[4,4,4,4],"unbalanced labels")


def design(data):
    order = sorted(((i,j,k) for i,j,k in product(range(1,9),range(1,9),(9,10)) if i<=j),
                   key=lambda c:sha256(f"finite-v1/{c[0]}/{c[1]}/{c[2]}".encode()).hexdigest())
    for name,stocks in (("held",order[32:48]),("train",order[:32])):
        record = data[name]
        check(list(map(tuple,record["stocks"]))==stocks,"split identity")
        worlds = [w for s in stocks for w in independent_block(s)]
        check(record["worlds"]==len(worlds)==16*len(stocks) and
              record["digest"]==stable(worlds),"material inventory")


def reference(p,q,mode,arm):
    # t = chance primary alone leads to a correct report. h = router derivative.
    t = p*q+(1-p)*(1-q)
    h = p*(1-p)*(2*q-1)
    j = q*(1-q)*(2*p-1)
    if mode=="irrelevant":
        U = B = .5
        U2 = .25
        positive = negative = dp = dq = 0.
        nonzero = 1.
        edited = .5
        error = 0.
    elif mode=="sole":
        U = U2 = nonzero = positive = t
        negative = 1-t
        dp,dq = h,j
        B = edited = .5
        error = 0.
        if arm in ("R0","Card"):
            dp,edited,error = 0.,U,.25
    else:
        good = mode.endswith("good")
        B = q if good else 1-q
        same = p if good else 1-p
        diff = 1-same
        if mode.startswith("switch"):
            U = U2 = nonzero = t
            positive = diff*(1-B)
            negative = diff*B
            dq = j
            if arm=="EWR":
                dp,edited,error = h/2,U+same*(.5-B),diff+.25*same
            elif arm in ("Card","R0","RD"):
                dp,edited,error = 0.,U,diff
            else:
                dp,edited,error = h,B,0.
        else:
            U = (t+B)/2
            U2 = same*B+diff*(1+2*q*(1-q))/4
            nonzero = same*B+diff*(1-q*(1-q))
            positive = diff*(1-B)**2
            negative = diff*B**2
            dq = q*(1-q)*(p-(0 if good else 1))
            if arm in ("Card","R0"):
                dp,edited,error = 0.,U,diff*(q*q+(1-q)**2)/4
            elif arm=="EWR" and mode.startswith("exact"):
                dp,edited,error = h,B+same*(.5-B),.25*same
            else:
                dp,edited,error = h/2,B,0.
    if arm=="Team":
        edited,error = 0.,.25 if mode in ("sole","irrelevant") else B
    return dict(success=U**2,downstream=U,cut=B,delta=U-B,vs_silent=U-.5,team_vs_silent=U**2-.25,
                primary_signal=(U-edited)*U,rerun_credit=(U-B)*U,mse=error*U2,
                beneficial=positive*nonzero,harmful=negative*nonzero,
                g_router=2*U*dp,g_clerk=2*U*dq)

def compare(given,expected,context):
    check(given.keys()==expected.keys(),"schema "+context)
    for k,value in expected.items():
        check(abs(float(given[k])-value)<=1e-10,"disagreement "+context+" "+str(k))


def verify(out):
    check(sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest()==PIN,"policy drift")
    data = json.loads(gzip.decompress((out/"all.json.gz").read_bytes()))
    check(data["protocol"]==PIN,"run plan")
    design(data["design"])
    runs = {(x["train"],x["arm"],x["role"],x["p0"],x["q0"]):x for x in data["runs"]}
    starts = [.25,.50,.75]
    expected = set(product(["mix"]+MODES,RULES,["both","clerk","router"],starts,starts))
    check(expected==set(runs) and len(data["runs"])==len(runs),"incomplete runs")
    totals = defaultdict(list)
    for (train,arm,role,p0,q0),rec in runs.items():
        a,b = math.log(p0)-math.log(1-p0),math.log(q0)-math.log(1-q0)
        contexts = [train] if train!="mix" else MODES
        check(len(rec["history"])==33 and set(rec["endpoints"])=={"0","32"},"trajectory")
        for i,history in enumerate(rec["history"]):
            p,q = math.exp(a)/(1+math.exp(a)),math.exp(b)/(1+math.exp(b))
            state = {m:reference(p,q,m,arm) for m in contexts}
            dp = 0 if role=="clerk" else sum(m["g_router"] for m in state.values())/len(state)
            dq = 0 if role=="router" else sum(m["g_clerk"] for m in state.values())/len(state)
            compare(dict(enumerate(history)),dict(enumerate([a,b,dp,dq])),"trajectory")
            if i in (0,32):
                stage = rec["endpoints"][str(i)]
                check(set(stage)==set(contexts),"missing endpoint")
                for m,e in state.items():
                    compare(stage[m],e,m+" "+arm)
                    totals[train,role,str(i),m,arm].append(e)
                    if train=="mix":
                        totals[train,role,str(i),"all",arm].append(e)
            a += dp
            b += dq
    summary = {k:{f:sum(r[f] for r in rows)/len(rows) for f in rows[0]} for k,rows in totals.items()}
    for condition in {k[:-1] for k in totals}:
        for label,x,y in (("D0","EWR","Card"),("D1","RD","R0"),("interaction","D1","D0")):
            u = summary[(*condition,x)]
            v = summary[(*condition,y)]
            summary[(*condition,label)] = {k:u[k]-v[k] for k in u}
    with (out/"means.csv").open(newline="",encoding="ascii") as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in ("train","role","step","context","arm"))
            compare(row,summary.pop(key),"summary")
    check(not summary,"missing summary")
    print("verified inventory, 1458 training runs, 48114 trajectory records and all summary cells")


if __name__=="__main__":
    verify(Path(sys.argv[1]))

