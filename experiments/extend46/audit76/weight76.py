"""Independent aggregate-only audit of equal question and equal post weights.
python -B audit76/weight76.py
No model calls, hidden rows, questions, predictions or answers. The immutable
audit75 ledger binds every input. verify_server(report, expected) checks a
separate private-side report against necessary conditions, not sufficiency.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from math import fsum, isfinite, sqrt
from pathlib import Path
import json

J=Path(__file__).resolve().parents[1]
SEAL="a031e7ca5af3f884ef0dec158424a4d7e687e9b95758d358f368766706b5ecf4"
ARMS=("R0","RD","F-CS","S")
X,Y,I=KEYS=("S_vs_FCS","RD_vs_R0","interaction")
FLAGS=("hard_deep","rd_deep","rescued_roots")
EPS=1e-11

def need(ok,note):
    if not ok: raise ValueError(note)

def close(x,y):
    need(isfinite(x) and isfinite(y) and abs(x-y)<EPS,"margin mismatch")

def store():
    p=J/"audit75/evidence.sha256"
    data=p.read_bytes()
    need(p.resolve()==p and sha256(data).hexdigest()==SEAL,"inventory changed")
    pins={}
    for line in data.decode().splitlines():
        h,n=line.split("  ")
        need(n not in pins,"duplicate path")
        pins[n]=h
    def get(n):
        name="evidence/"+n+".json"
        p=J/name
        need(name in pins and p.resolve()==p and J in p.parents,"unknown path")
        data=p.read_bytes()
        need(sha256(data).hexdigest()==pins[name],"input changed")
        return json.loads(data),pins[name]
    return get

def credits(a,s,upper,minimum=2):
    """A changed contrast needs a lost original descendant, hence >=2 posts.
    Positive and negative masses get conservative separate denominators.
    Result bounds the sum of signed board averages, then the sum of means
    of absolute per-post deltas. It does not bound the mean absolute gradient.
    """
    need(a>=0 and isfinite(a) and isfinite(s) and abs(s)<=a+EPS,"bad mass")
    if not a:return ([0.,0.],[0.,0.])
    need(upper>=minimum>0,"impossible occupied length")
    p,n=max(0.,(a+s)/2),max(0.,(a-s)/2)
    return ([p/upper-n/minimum,p/minimum-n/upper],[a/upper,a/minimum])

def event_bound(h,t,u,tail):
    """h marked posts on at most t nonempty boards with length <=u.
    Marked roots lose a later post. No final-wave post can be marked.
    Deep marks also exclude the previous wave. For r marks on one board,
    r / board_length <= r/(r+tail). Concavity maximizes the sum at
    balanced positive integer r. Same argument applies to question pools.
    """
    need(all(type(v)is int and v>=0 for v in (h,t,u,tail)) and tail>0,"bad event")
    if not h:return [0.,0.]
    t=min(t,h)
    need(t and h<=t*(u-tail),"capacity")
    q,r=divmod(h,t)
    return [h/u,(t-r)*q/(q+tail)+r*(q+1)/(q+1+tail)]

def add(rows,n=1):
    items=list(rows)
    return [fsum(z[i] for z in items)/n for i in range(2)]

def intersect(a,b):
    lo,hi=max(a[0],b[0]),min(a[1],b[1])
    need(lo<=hi+EPS,"disjoint bounds")
    return [min(lo,hi),hi]

def run(get,head,depth,path,receipt):
    seed=int(head[-1])
    file="2-s1" if head in ("RD-s1","R0-s1") else head
    costs=get("audit62/cost-musique-"+file)[0]["runs"][head]
    proof,pin=get("fit50/verified/musique/"+head)
    need(pin==receipt==costs["receipt"]==depth["receipt"]==path["receipt"],"receipt")
    need(proof["rollouts"]==512 and proof["run"]==head and not proof["review"],"unaccepted run")
    rescue,_=get("audit61/rescue-musique-"+head)
    need(rescue["proof"]==pin and not rescue["partial"],"rescue")
    signal,sig=get("audit62/signal-musique-"+head)
    need(sig==path["signal"]==depth["signal"] and signal["questions"]==128,"signal")
    d=depth["summary"]
    empty=costs["totals"]["empty"]
    need(0<=empty<=512 and 512-empty==d["hard"]["all"]["rollouts"]==d["rd"]["all"]["rollouts"],"empty")
    cells=[]
    for step in range(1,9):
        row,h=get(f"audit50/shadow-musique-{head}-{step}")
        r=rescue["steps"][step-1]
        z=depth["steps"][step-1]
        src=signal["steps"][step-1]
        need(h==src["shadow"]==r["shadow"] and row["step"]==step==z["step"],"batch identity")
        need(proof["files"][f"results/clean_train/{head}/update_{step}/summary.json"]
             ==src["summary"]==row["source"] and row["head"]==head and row["training_only"],"summary")
        c=row["counts"]
        n=c["roots"]
        need(n==z["roots"]==r["counts"]["roots"],"batch size")
        deep=z["hard_deep"]
        need(deep==r["counts"].get("deep",0) and deep>=z["rd_deep"],"depth")
        hits=c["roots_with_rescue"]
        need(hits==r["counts"].get("roots_with_rescue",0)<=c["saved_original_descendants"],"rescues")
        need(c["hard_cascades"]>=c["repaired_cascades"]>=z["rd_deep"],"nesting")
        terms=row["contrasts"]
        close(terms[Y]["sum_signed"]-terms[X]["sum_signed"],terms[I]["sum_signed"])
        for key,v in terms.items():
            need(0<=v["affected_questions"]<=v["affected_rollouts"]<=v["changed"]<=c["hard_cascades"],"support")
        # In this batch of 64, at least 63-empty OTHER boards have >=1 post.
        # Width=16 alone would not be a proof of total board length <=64.
        cells.append(dict(roots=n,hard_deep=deep,rd_deep=z["rd_deep"],rescued_roots=hits,
                    hard_roots=c["hard_cascades"],rd_roots=c["repaired_cascades"],
                    hard_pairs=r["counts"]["hard_lost"],rescued_pairs=c["saved_original_descendants"],
                    upper=n-max(0,63-empty),empty=empty,terms=terms))
    for name in ("hard","rd"):
        need(sum(z[name+"_deep"] for z in cells)==d[name]["deep"]["counts"]["deep"],"deep sum")
    for name in FLAGS+("hard_roots","rd_roots","hard_pairs","rescued_pairs","roots"):
        need(sum(z[name] for z in cells)==path["counts"]["posts" if name=="roots" else name],"path totals")
    occupied={k+"_deep":d[k]["deep"]["rollouts"] for k in ("hard","rd")}
    occupied["rescued_roots"]=min(512-empty,4*path["questions"]["rescued_roots"])
    for key in KEYS:
        t=signal["strata"]["all"]["contrasts"][key]
        for field in ("changed","sum_abs","sum_signed","affected_questions","affected_rollouts"):
            close(t[field],fsum(z["terms"][key][field] for z in cells))
    return cells,occupied

def head_limits(cells,occupied,cap=None):
    upper=lambda z:min(z["upper"],cap) if cap else z["upper"]
    result={}
    for key in FLAGS:
        tail=1 if key=="rescued_roots" else 2
        total=sum(z[key] for z in cells)
        per=add(event_bound(z[key],64,upper(z),tail) for z in cells)
        result[key]=intersect(per,event_bound(total,occupied[key],max(map(upper,cells)),tail))
    for key in KEYS:
        limits=[credits(z["terms"][key]["sum_abs"],z["terms"][key]["sum_signed"],upper(z)) for z in cells]
        result[key]=add(x[0] for x in limits)
        result[key+"_abs"]=add(x[1] for x in limits)
    return result

def histogram(get,runs):
    """Earlier s1+s2 per-arm board length/depth histogram gives exact
    weighted deep rates for those arms. Here even empty boards get weight."""
    d,_=get("audit70/mass-musique-s1-s2")
    totals={}
    for arm,v in d["arms"].items():
        rows=v["hist"]
        group=[x for seed in (1,2) for x in runs[f"{arm}-s{seed}"][0]]
        for row in rows:
            _,_,n,h,r,t=row
            need(0<=r<=h<=max(0,n-2) and n<=64 and t>0,"histogram")
        need(sum(r[-1] for r in rows)==1024,"histogram size")
        need(sum(r[-1] for r in rows if r[2]==0)==group[0]["empty"]+group[8]["empty"],"missing empties")
        for i,key in enumerate(("roots","hard_deep","rd_deep"),2):
            need(sum(r[i]*r[-1] for r in rows)==sum(x[key] for x in group),"historical totals")
        totals[arm]={k:float(sum(Fraction(r[i]*r[-1],r[2]) for r in rows if r[2]))
                     for i,k in enumerate(("hard_deep","rd_deep"),3)}
    return totals

def summarize(heads,runs,history,paths):
    rows=[r for h in heads for r in runs[h][0]]
    episodes=64*len(rows)
    roots=sum(z["roots"] for z in rows)
    empty=sum(runs[h][0][0]["empty"] for h in heads)
    def envelope(cap):
        margins={h:head_limits(*runs[h],cap=cap) for h in heads}
        combined={key:add((item[key] for item in margins.values()),episodes)
                  for key in next(iter(margins.values()))}
        for key in FLAGS[:2]:
            remaining=set(heads)
            exact=0
            for a in ARMS:
                first={a+"-s1",a+"-s2"}
                if first<=remaining:
                    remaining-=first
                    exact+=history[a][key]
            combined[key]=intersect(combined[key],add([[exact,exact]]+[margins[h][key] for h in sorted(remaining)],episodes))
        return combined
    spans=envelope(None)
    conditional=envelope(64)
    item=dict(episodes=episodes,empty=empty,roots=roots,contrasts={},events={})
    for key in KEYS:
        values=[z["terms"][key] for z in rows]
        amount=fsum(z["sum_signed"] for z in values)
        total=fsum(z["sum_abs"] for z in values)
        affected=sum(z["affected_questions"] for z in values)
        item["contrasts"][key]=dict(mean=spans[key],abs_mean=spans[key+"_abs"],
            mean_if_cap64=conditional[key],abs_mean_if_cap64=conditional[key+"_abs"],
            signed_sum=amount,absolute_sum=total,root_mean=amount/roots,root_abs_mean=total/roots,
            mean_episode_total=amount/episodes,
            fraction_episodes_with_changed_root=sum(z["affected_rollouts"] for z in values)/episodes,
            fraction_question_arm_seed_cells_with_changed_root=affected/(128*len(heads)))
    for key in FLAGS:
        count=item[key]=sum(z[key] for z in rows)
        support=sum(paths["runs"][h]["questions"][key] for h in heads)
        occupied=sum(runs[h][1][key] for h in heads)
        event=dict(root_fraction=count/roots,mean=spans[key],mean_if_cap64=conditional[key],
                   question_arm_seed_hit_fraction=support/(len(heads)*128))
        if key=="rescued_roots":
            # Only upper/lower bounds on the number of episodes with rescues.
            event["episodes_with_event"]=[sum(max(paths["runs"][h]["questions"][key],
                    sum(z[key]>0 for z in runs[h][0])) for h in heads),min(count,occupied)]
        else:event["episodes_with_event"]=[occupied,occupied]
        item["events"][key]=event
    return item

def pool_questions(paths):
    """A separate estimand pools all roots of each question across runs,
    then weights 128 question-specific rates equally. Distinct questions
    are not additive. The rate E[h_q/n_q] is bounded by Cauchy and integer
    balancing on the questions with hits. If H=sum h_q and l are active,
    sum sqrt(h_q) >= sqrt(H-l+1)+l-1 by concavity and integer counts."""
    rows=paths["all"]
    q=rows["questions"]
    c=rows["counts"]
    need(q["posts"]==128,"question scope")
    ans={}
    for key in FLAGS:
        hits,active=c[key],q[key]
        tail=1 if key=="rescued_roots" else 2
        cap=c["posts"]-(128-active)
        lo=(sqrt(hits-active+1)+active-1)**2/cap if active else 0
        hi=event_bound(hits,active,c["posts"],tail)[1]
        need(lo<=hi+EPS,"question bound")
        ans[key]=dict(questions=active,any_fraction=active/128,mean_pooled_fraction=[lo/128,hi/128],
            count_per_question=hits/128)
    return ans

def recount(rows,doc,mass):
    totals={k:sum(z[k] for z in rows) for k in FLAGS+("roots","hard_roots","rd_roots","hard_pairs","rescued_pairs")}
    for k,v in totals.items():need(v==doc["counts"]["posts" if k=="roots" else k],"event mismatch")
    totals["batches"]=len(rows)
    totals["contrasts"]={}
    for key in KEYS:
        terms=[r["terms"][key] for r in rows]
        counts={field:sum(t[field] for t in terms) for field in ("changed","gt_1em3")}
        counts.update({field:fsum(t[field] for t in terms) for field in ("sum_abs","sum_signed")})
        for field,v in counts.items():close(v,mass["contrasts"][key][field])
        totals["contrasts"][key]=counts
    return totals

def example():
    """Hypothetical two abstract boards from a single question. Same root
    values, supports, board lengths and per-question root totals. They do
    not claim to reconstruct either a particular prompt or its probabilities."""
    vectors={X:[.5,-.25],Y:[.4,-.2],I:[-.1,.05]}
    return dict(abstract=True,lengths=[3,8],changed_root_deltas=vectors,
        mean_by_assignment={key:[fsum(x/n for x,n in zip(v,lengths))/2
                             for lengths in ((3,8),(8,3))] for key,v in vectors.items()})

def report():
    get=store()
    paths=get("audit72/paths-musique-through-s4")[0]
    mass=get("audit73/mass-musique-through-s4")[0]
    runs={}
    duplicates=[]
    for seed in range(1,5):
        heads=[f"{arm}-s{seed}" for arm in ARMS]
        table=get("audit63/depth-musique-"+"+".join(heads))[0]["runs"]
        first=None
        for head in heads:
            path=paths["runs"][head]
            runs[head]=run(get,head,table[head],path,mass["runs"][head]["receipt"])
            cells=runs[head][0]
            same={k:v for k,v in cells[0].items() if k not in ("upper","empty")}
            if first is None:first=same
            else:need(same==first,"first update")
            duplicates.extend(cells if head==heads[0] else cells[1:])
    history=histogram(get,runs)
    all_rows=[r for batch,_ in runs.values() for r in batch]
    raw=recount(all_rows,paths["all"],mass["all"])
    once=recount(duplicates,paths["common_once"],mass["common_once"])
    def summarize_group(group):
        return summarize(list(group),runs,history,paths)
    return dict(scope="Static training deltas only. 128 questions, four arms and four seeds. "
                "Use all 8192 episodes. Shared-first dedup gives 16 questions only one quarter "
                "of the exposure of the other 112 and is not an equal-question statistic.",
                interpretation="Each episode averages all posted roots. Empty boards contribute zero. "
                "Intervals are necessary outer bounds, not sampling intervals. root_mean pools positions. "
                "mean_episode_total divides the root sum by 8192 pooled episodes without normalizing "
                "for board length. Question-pooled fractions use a separate denominator. "
                "The 64-post refinement requires distinct (reader,wave) pairs in four waves of 16. "
                "Run-level anonymous summaries cannot prove this premise. No new model responses.",
                inventory=SEAL,all_counts=raw,common_once_counts=once,
                runs={h:summarize_group([h]) for h in runs},
                arms={a:summarize_group(h for h in runs if h.split("-s")[0]==a) for a in ARMS},
                seeds={str(n):summarize_group(h for h in runs if h.endswith(f"-s{n}")) for n in range(1,5)},
                pooled=summarize_group(runs),pooled_by_question=pool_questions(paths),
                exact_first_two_deep={a:{k:v/1024 for k,v in x.items()} for a,x in history.items()},
                counterexample=example())

def verify_server(report,expected,*,cap64=False):
    """Validate the parallel full-census report. Caller pins its contents."""
    need(set(report["runs"])==set(expected["runs"]) and set(report["seeds"])==set(expected["seeds"]),"roster")
    def check(row,z):
        for f in ("episodes","empty","roots",*FLAGS):
            need(type(row[f])is int and row[f]==z[f],"count "+f)
        for k in KEYS:
            t=row["contrasts"][k]
            w=z["contrasts"][k]
            close(t["root_mean"],w["root_mean"])
            for m in ("mean","abs_mean"):
                v=t[m]
                lo,hi=w[m+("_if_cap64" if cap64 else "")]
                need(isfinite(v) and lo-EPS<=v<=hi+EPS,"outside "+m+" interval")
            need(abs(t["mean"])<=t["abs_mean"]+EPS,"triangle")
        c=row["contrasts"]
        close(c[X]["mean"]+c[I]["mean"],c[Y]["mean"])
    for h,row in report["runs"].items():check(row["stats"],expected["runs"][h])
    for s,row in report["seeds"].items():check(row,expected["seeds"][s])
    check(report["pooled"],expected["pooled"])
    for seed,r in list(report["seeds"].items())+[(None,report["pooled"])]:
        rows=[z["stats"] for h,z in report["runs"].items() if seed is None or h.endswith("-s"+seed)]
        for k in KEYS:
            for name in ("mean","abs_mean"):
                close(r["contrasts"][k][name],fsum(z["contrasts"][k][name] for z in rows)/len(rows))
    return True

if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,allow_nan=False))
