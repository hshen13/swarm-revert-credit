"""Offline, first-update only. python -B audit69/paired_seeds69.py 2

Read original paired reports for seeds 1..k, without a full-run prerequisite.
Available first-step shadow and decomposition copies are cross-checks on the
same training batch. They are not additional replications. No model or raw data.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

E = Path(__file__).resolve().parents[1]/"evidence"
PINS = {1:"43ddc7d518a06e8f03e0911ebcd5e5f1e41c9e011c920244919f5c643a3e5a78",
        2:"8c3be4271fa7742e56784e9b696fa1fe713c7dc1281123ce6b0bdf4960acf6e6"}
RUNTIME = "8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9"
SHADOW = "29740bfe508206f6cbd32b43aa0239062ffb6ae229b0efe743a51dcf403fbcc5"
DECOMP = "dfdc6dd48d369fa3cc7c1b8a8e8a5c40f324b7f8f248e4decd6b1fa8d6f1fe55"
EPS = 1e-12
TEACHER = ("board_groups","groups_all_inputs_same","sequences","same_input","different_input")
DELTAS = ("changed","gt_1e_6","gt_1e_3","gt_1e_2","max_abs","sum_abs","sum_signed")
SIGNS = ("zero_to_nonzero","nonzero_to_zero","sign_reversals","affected_episodes","affected_questions")
X,Y = "S_vs_FCS","RD_vs_R0"


def need(ok,why):
    if not ok:
        raise ValueError(why)


def counts(*values):
    need(all(type(x) is int and x>=0 for x in values),"invalid count")


def unique(pairs):
    need(len(dict(pairs))==len(pairs),"duplicate key")
    return dict(pairs)


def read(path):
    need(path.resolve()==path,"path alias")
    raw = path.read_bytes()
    return json.loads(raw,object_pairs_hook=unique),sha256(raw).hexdigest()


def overlap(a,b,h,c=None):
    """Necessary bounds for |supp(X) intersect supp(Y)| within h hard cascades.

    Every exclusive root has Y-X nonzero. Every nonzero Y-X is in the union.
    Thus a+b-2t <= c <= a+b-t. These bounds use counts, not root identities.
    """
    counts(a,b,h)
    lo,hi = max(0,a+b-h),min(a,b)
    if c is not None:
        counts(c)
        lo,hi = max(lo,(a+b-c+1)//2),min(hi,a+b-c)
    need(lo<=hi,"impossible support intersection")
    return [lo,hi]


def teacher(rows,plan,plans,roots,n,repair):
    groups = dict(factual=64,edit_non_cascade=roots-n,edit_cascade=n,correction=n if repair else 0)
    need(set(rows)=={"all",*groups},"teacher strata")
    for key,expected in {**groups,"all":sum(groups.values())}.items():
        t = rows[key]
        boards,equal,seq,hit,miss = (t[k] for k in TEACHER)
        counts(boards,equal,seq,hit,miss)
        need(boards==expected and boards<=seq==hit+miss and bool(seq)==bool(boards)
             and equal<=min(boards,hit) and boards-equal<=miss and (equal==boards)==(miss==0),
             "teacher group size")
        if repair or key not in ("all","edit_cascade"):
            need(not miss,"unmatched input outside hard edit")
        for sub in ("same_input_logp","same_input_token_logp"):
            d = t[sub]
            counts(d["n"])
            need(set(d)=={"n",*DELTAS} and all(type(d[k]) in (int,float) and d[k]==0 for k in DELTAS),
                 "matched likelihood drift")
        tokens = t["same_input_token_logp"]["n"]
        need(hit==t["same_input_logp"]["n"] and tokens>=hit and bool(tokens)==bool(hit) and
             t["same_input_sequences_any_token_changed"]==t["same_input_groups_any_token_changed"]==0,
             "matched token denominator")
        for sub in ("shape_changed","row_changed","ordered_batch_inputs_changed"):
            need(t[sub]==dict(same_input=0,logp_changed=0,any_token_changed=0),"physical packing drift")
    a = rows["all"]
    nt = lambda key: rows[key]["same_input_token_logp"]["n"]
    need(all(a[k]==sum(rows[g][k] for g in groups) for k in TEACHER) and
         nt("all")==sum(nt(k) for k in groups) and a["sequences"]==plan["sequences"]
         and rows["factual"]["sequences"]==plans["G"]["sequences"]
         and nt("factual")==plans["G"]["completion_tokens"],"teacher partitions")
    missing = plan["completion_tokens"]-nt("all")
    need(missing>=a["different_input"] and bool(missing)==bool(a["different_input"]),"target token count")
    if repair:
        need(rows["correction"]["sequences"]==rows["edit_cascade"]["sequences"]==
             plan["sequences"]-plans["D"]["sequences"] and
             nt("correction")==nt("edit_cascade")==plan["completion_tokens"]-plans["D"]["completion_tokens"],
             "repair projection")
    return dict(sequences=a["sequences"],same_input=a["same_input"],different_input=a["different_input"],
                matched_tokens=nt("all"),matched_logp_changes=a["same_input_logp"]["changed"],
                matched_token_changes=a["same_input_token_logp"]["changed"])


def actions(row,roots,n):
    need(row["same_microbatch_indices"] is True and type(row["same_after_update"]) is bool,"pair metadata")
    adv = row["advantages"]
    readers,answers = adv["readers"]["n"],adv["answerers"]["n"]
    total = readers+answers
    need(16*64<=readers<=64*64 and 64<=answers<=3*64 and n<=roots<=readers,"reader inventory")
    sizes = dict(all=total,readers=readers,answerers=answers,posted_cascade=n,posted_non_cascade=roots-n,
                 unposted=readers-roots,all_except_cascades=total-n,posted_non_cascade_or_answerer=roots-n+answers)
    need(set(adv)==set(sizes),"action strata")
    d = adv["posted_cascade"]
    for k,size in sizes.items():
        v = adv[k]
        counts(*(v[f] for f in ("n",*DELTAS[:4],*SIGNS)))
        need(v["n"]==size and set(v)=={"n",*DELTAS,*SIGNS},"action denominator")
        changed = k in ("all","readers","posted_cascade")
        need(all(type(v[f]) in (int,float) and isfinite(v[f]) and v[f]==(d[f] if changed else 0)
                 for f in (*DELTAS,*SIGNS)),"noncascade drift or incomplete advantage totals")
    m,q,e = d["changed"],d["affected_questions"],d["affected_episodes"]
    need(d["gt_1e_2"]<=d["gt_1e_3"]<=d["gt_1e_6"]<=m<=n and sum(d[f] for f in SIGNS[:3])<=m and
         q<=16 and q<=e<=min(m,4*q) and bool(q)==bool(m),"advantage support")
    need(0<=d["max_abs"]<=d["sum_abs"]<=m*d["max_abs"]+EPS and abs(d["sum_signed"])<=d["sum_abs"]+EPS
         and bool(d["max_abs"])==bool(m) and all((d["max_abs"]>t)==bool(d[f])
         for f,t in zip(DELTAS[1:4],(1e-6,.001,.01))),"advantage magnitudes")
    need(row["noncascade_joint_occurrence_with_changed_sequence_logp"]==
         dict(both=0,edit_only=0,factual_only=0,neither=0) and
         row["noncascade_fraction_of_abs_delta"]==(0 if m else None),"residual drift")
    return (dict(actions=total,readers=readers,answerers=answers,roots=roots,unposted=readers-roots),
            dict(cascades=n,other_actions=total-n,other_changes=adv["all_except_cascades"]["changed"],
                 same_after_update=row["same_after_update"],**{f:d[f] for f in (*DELTAS,*SIGNS)}))


def paired(p,seed):
    need(p["dataset"]=="musique" and p["seed_index"]==seed and p["step"]==1 and p["rollouts"]==64
         and p["backend"]=="trainer_union50" and p["stage"]=="completed" and p["violations"]==[]
         and all(p[k] is True for k in ("passed","same_union","same_initial_weights",
                                         "same_sampled_calls_and_final_boards"))
         and re.fullmatch("[a-f0-9]{64}",p["union_sha256"]),"uncommitted paired report")
    need(p["delta"]=="Right minus left. Exact comparisons of recorded log probabilities and advantages."
         and p["definitions"]==dict(F_CS_vs_S="original cone",R0_vs_RD="surviving cascade after re-admission",
                                    plans="D direct, H recursive, P paired, G factual only"),"contrast definitions")
    hard,rd = p["hard_cascades"],p["after_readmission_cascades"]
    costs = p["cost"]
    phys,plans = costs["physical"],costs["logical"]
    need(set(plans)==set("DHPG"),"logical plan coverage")
    roots = plans["D"]["boards"]-64
    counts(hard,rd,roots)
    need(rd<=hard<=roots,"cascade subsets")
    for z in (phys,*plans.values()):
        counts(*z.values())
        need(0<z["sequences"]<=min(z["prompt_tokens"],z["completion_tokens"]),"scoring costs")
    need(phys["microbatches"]<=phys["sequences"]<=8*phys["microbatches"] and
         all(phys[k]<=sum(z[k] for z in plans.values())
             for k in ("sequences","prompt_tokens","completion_tokens")),"physical costs")
    for k,z in plans.items():
        n,m = z["boards"],z["multi_alias_boards"]
        need(n==64+(0 if k=="G" else roots)+(rd if k=="P" else 0) and m<=n and n+m<=z["sequences"]
             and bool(m)==(n<z["sequences"]),"board and alias counts")
    need(all(plans["G"][k]<=plans["D"][k]==plans["H"][k]<=plans["P"][k]
             for k in ("multi_alias_boards","sequences","completion_tokens")),"logical targets")
    extra = plans["P"]["multi_alias_boards"]-plans["D"]["multi_alias_boards"]
    need(extra<=rd and bool(extra)==(plans["P"]["sequences"]-plans["D"]["sequences"]>rd),
         "correction aliases")
    out = dict(seed=seed,physical_sequences=phys["sequences"],rollouts=64)
    for k,label,n,mode in (("F_CS_vs_S",X,hard,"D"),("R0_vs_RD",Y,rd,"P")):
        inventory,details = actions(p[k],roots,n)
        need(out.setdefault("inventory",inventory)==inventory,"different sampled action counts")
        t = teacher(p[k]["teacher"],plans[mode],plans,roots,n,mode=="P")
        out[label] = dict(**details,teacher=t)
    need(p["F_CS_vs_S"]["teacher"]["factual"]==p["R0_vs_RD"]["teacher"]["factual"],"factual mismatch")
    out["paired_only_overlap"] = overlap(out[X]["changed"],out[Y]["changed"],hard)
    return out


def interaction(x,y,i,decomp=None):
    """Never infer overlap just from equal marginal counts or equal signed sums."""
    a,b,c = x["changed"],y["changed"],i["changed"]
    q,e,g = i["affected_questions"],i["affected_rollouts"],i["gt_1em3"]
    counts(c,q,e,g)
    h = x["cascades"]
    lo,hi = overlap(a,b,h,c)
    ds = y["sum_signed"]-x["sum_signed"]
    da = y["sum_abs"]-x["sum_abs"]
    mag = i["sum_abs"]
    need(g<=c and q<=16 and q<=e<=min(c,4*q) and bool(q)==bool(c)
         and isfinite(mag) and mag>=.001*g and bool(mag)==bool(c)
         and isclose(i["sum_signed"],ds,rel_tol=0,abs_tol=EPS)
         and max(abs(ds),abs(da))<=mag+EPS and mag<=x["sum_abs"]+y["sum_abs"]+EPS,
         "invalid interaction mass")
    need(all(abs(x[k]-y[k])<=c for k in DELTAS[1:4]),"threshold support discrepancy")
    if c==0:
        need(all(x[k]==y[k] for k in (*DELTAS,"affected_questions","affected_episodes")),
             "unequal deltas under zero interaction")
    out = dict(changed=c,affected_questions=q,affected_rollouts=e,gt_1em3=g,
               sum_signed=i["sum_signed"],sum_abs=mag,changed_root_overlap=[lo,hi],
               common_equal_nonzero=[a+b-hi-c,a+b-lo-c],
               common_unequal_nonzero=[2*lo+c-a-b,2*hi+c-a-b],
               exclusive=[a+b-2*hi,a+b-2*lo],unique_delta_direction=None)
    if c==1:
        need(isclose(abs(i["sum_signed"]),mag,rel_tol=0,abs_tol=EPS),"one-term magnitude")
        # The one differing root contributes all signed and absolute-sum differences.
        # Strict reverse triangle inequality slack certifies opposite signs.
        if abs(da)+EPS<mag:
            need(a==b and lo==hi==a,"opposite changes require common support")
            out["unique_delta_direction"] = "X_positive_Y_negative" if ds<0 else "X_negative_Y_positive"
    if decomp is not None:
        d = Counter(decomp)
        counts(*d.values())
        need(c==d["nonbinary"]==d["positive"]+d["negative"]==d["gate_changed"]+d["gate_unchanged"]
             and d["binary"]==0 and c<=d["joint"]<=h and d["saved"]<=min(c,d["joint_saved"])
             and d["gate_changed"]<=d["joint_gate_change"]
             and ((d["negative"]==0 and isclose(mag,i["sum_signed"],abs_tol=EPS)) or d["negative"]>0)
             and ((d["positive"]==0 and isclose(mag,-i["sum_signed"],abs_tol=EPS)) or d["positive"]>0),
             "interaction decomposition")
        out["decomposition"] = {k:d[k] for k in ("positive","negative","joint","gate_changed","saved",
                                                 "direct_score_changed","recursive_score_changed")}
    return out


def attach(out,p,shadow,dec):
    n = shadow["counts"]
    counts(*n.values())
    need(shadow["physical"]==out["physical_sequences"] and shadow["union_sha256"]==p["union_sha256"]
         and (n["roots"],n["hard_cascades"],n["repaired_cascades"])==
             (out["inventory"]["roots"],out[X]["cascades"],out[Y]["cascades"])
         and n["hard_cascades"]-n["repaired_cascades"]<=n["roots_with_rescue"]
         <=min(n["roots_with_insertion"],n["saved_original_descendants"],n["hard_cascades"]),
         "shadow support")
    if dec is not None:
        need(all(dec[k]==v for k,v in n.items()),"decomposition counts")
    for label,flips in ((X,"hard_sign_flips"),(Y,"repaired_sign_flips")):
        d = out[label]
        need(shadow["contrasts"][label]==dict(changed=d["changed"],affected_questions=d["affected_questions"],
             affected_rollouts=d["affected_episodes"],gt_1em3=d["gt_1e_3"],sum_signed=d["sum_signed"],
             sum_abs=d["sum_abs"]) and d["sign_reversals"]==n[flips],"paired vs shadow mismatch")
    return interaction(out[X],out[Y],shadow["contrasts"]["interaction"],dec)


def one(seed):
    p,pin = read(E/"audit50"/f"paired-musique-s{seed}.json")
    need(seed not in PINS or pin==PINS[seed],"frozen release drift")
    out = paired(p,seed)
    shadows,decomps = [],[]
    for arm in ("F-CS","S","R0","RD"):
        head = f"{arm}-s{seed}"
        path = E/"audit50"/f"shadow-musique-{head}-1.json"
        if not path.exists():
            continue
        s,h = read(path)
        need((s["head"],s["step"],s["dataset"],s["runtime"],s["script"])==(head,1,"musique",RUNTIME,SHADOW)
             and s["training_only"] is True and re.fullmatch("[0-9a-f]{64}",s["source"]),"shadow provenance")
        shadows.append({k:s[k] for k in ("counts","contrasts","physical","union_sha256")})
        path = E/"audit51"/f"decomp-musique-{head}.json"
        if path.exists():
            d,_ = read(path)
            step = d["steps"][0]
            need(d["script"]==DECOMP and d["head"]==head and d["dataset"]=="musique"
                 and step["step"]==1 and step["shadow"]==h,"decomposition binding")
            decomps.append(step["counts"])
    need(all(x==shadows[0] for x in shadows) and all(x==decomps[0] for x in decomps),
         "same-step copies disagree")
    extra = attach(out,p,shadows[0],decomps[0] if decomps else None) if shadows else None
    return dict(**out,sha256=pin,shadow_copies=len(shadows),decomposition_copies=len(decomps),interaction=extra)


def verify(k=2):
    need(type(k) is int and 1<=k<=5,"provide a prefix of 1..5 seeds")
    runs = [one(seed) for seed in range(1,k+1)]
    return dict(status="paired_checked",by_seed={str(z["seed"]):z for z in runs},
        scope="First training update only. X=S minus F-CS. Y=RD minus R0. Interaction=Y minus X.",
        notes=[
            "Within each seed count the common trajectory once. Do not assume independent questions across seeds.",
            "Matched teacher input means equal log probabilities, not necessarily equal credits. R0 and RD use "
            "the same measured requests but different choices of edited scores.",
            "Overlap is a within-seed count of roots with nonzero X and nonzero Y. With c nonzero interactions, "
            "a+b-2t <= c <= a+b-t. Only marginal bounds are given when no shadow is present.",
            "Unique delta direction concerns signs of X and Y, distinct from within-pair credit sign reversals.",
            "No raw replay, full-training claims, independent trials, QA scores or causal inference."])


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("k",type=int,nargs="?",default=2)
    try:
        print(json.dumps(verify(parser.parse_args(argv).k),separators=(",",":"),allow_nan=False))
        return 0
    except FileNotFoundError:
        print(json.dumps(dict(status="incomplete")))
        return 2
    except (ValueError,TypeError,IndexError,KeyError,OverflowError,OSError,AttributeError) as exc:
        print(json.dumps(dict(status="failed",reason=type(exc).__name__)))
        return 1


if __name__=="__main__":
    raise SystemExit(cli())
