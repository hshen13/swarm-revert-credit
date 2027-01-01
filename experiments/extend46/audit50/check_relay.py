"""Independent cross-check by conditioning on the answer and using affine maps modulo three.

This module does not import the enumerator. It checks every number in the bound
file, including all answer-frequency histograms and intervention denominators.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json
import math


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inverse_rows():
    """Choose true X,Y,Z and one of the two slopes per table. A table is (slope, intercept)."""
    output = []
    for z,y,x in product(range(3), repeat=3):
        for a,b in product((1,2), repeat=2):
            p = (a,(y-a*x)%3)
            q = (b,(z-b*y)%3)
            output.append((z,x,p,q))
    require(len(set(output))==108 and len({(x,p,q) for _,x,p,q in output})==108,
            "not all affine tables covered")
    return output


def profile(observations):
    buckets = {}
    for key,z in observations:
        buckets.setdefault(key,[0,0,0])[z] += 1
    signatures = Counter(tuple(t) for t in buckets.values())
    n = sum(sum(t) for t in buckets.values())
    correct = sum(max(counts) for counts in buckets.values())
    divisor = math.gcd(n,correct)
    return dict(n=n,views=len(buckets),best_correct=correct,optimal=[correct//divisor,n//divisor],
                frequencies=[[*s,signatures[s]] for s in sorted(signatures)])


def check(data):
    require(set(data)=={"schema","cells","bottlenecks","ambiguity_control","identity_control",
                        "profiles","interpretation","assumptions_to_audit"} and data["schema"]==1,"schema")
    base = inverse_rows()
    profiles = data["profiles"]
    used = set()
    def verify_views(record, expected, label):
        require(record.keys() == expected.keys(), f"{label} view keys")
        for k, observed in expected.items():
            name = record[k]
            used.add(name)
            require(profiles[name] == profile(observed), f"{label} {k}: inconsistent histogram")
    reduced = {}
    for name in ["empty","X","P","Q","XP","XQ","PQ","XPQ"]:
        reduced[name] = [(tuple(v for key,v in zip("XPQ",(x,p,q)) if key in name),z) for z,x,p,q in base]
        require(profile(reduced[name])["best_correct"] == (108 if name=="XPQ" else 36), "missing table bound")
    verify_views(data["bottlenecks"],reduced,"missing table")

    # Derive retention analytically from source membership. No card validator
    # or replay routine is shared with the enumeration.
    conds = {"exclusive","same_title","distinct_titles","misleading","unrelated"}
    names = {"intact","drop_primary","drop_backup","drop_both","drop_first_accepted"}
    require(data["cells"].keys()==conds,"conditions")
    tests = 0
    for kind in conds:
        grouped = data["cells"][kind]
        equal = kind in ("same_title","distinct_titles")
        duplicated = kind == "same_title"
        wrong = kind == "misleading"
        exists = kind != "exclusive"
        N = 216 if wrong else 108
        require(grouped.keys()=={"primary_first","backup_first"},"slot order")
        for order,block in grouped.items():
            first_main = order=="primary_first" or not exists
            require(block.keys()==names,"interventions")
            for action,record in block.items():
                a = ("drop_primary" if first_main else "drop_backup") if action=="drop_first_accepted" else action
                main = a in ("intact","drop_backup")
                spare = exists and a in ("intact","drop_primary")
                usable = spare and (wrong or equal)
                live = int(main or usable)
                kept = int((main if first_main else spare) if duplicated else live)
                restored = duplicated and live and not kept
                posts = int(live) if duplicated else int(main)+int(spare)
                fields = dict(worlds=N,original_parent_slots=N*(1+int(kind=="distinct_titles" or wrong)),
                              original_trigger_strings=N*(1+int(wrong)),primary_first=N*int(first_main),
                              visible_cards=N*posts,readmitted=N*int(restored),source_recalls=N*posts*int(equal),
                              hard_keep=N*kept,rd_keep=N*live,rd_rescue=N*int(restored),
                              rd_keeps_changed_reply=N*int(not main and spare and wrong),
                              specified_correct=N*int(main or (spare and equal)),
                              specified_wrong=N*int(not main and spare and wrong),
                              specified_abstain=N*(1-live))
                require(record.keys()=={"counts","views"} and record["counts"]==fields,
                        f"{kind} {order} {action}: structural mismatch")
                obs = defaultdict(list)
                for z,x,p,q in base:
                    for j in (tuple(k for k in range(3) if k!=x) if wrong else (x if equal else 3,)):
                        keep_p = main and not (duplicated and spare and not first_main)
                        keep_b = spare and not (duplicated and main and first_main)
                        dated = (x if keep_p else -1,j if keep_b else -1)
                        bag = tuple(sorted(v for v in dated if v>=0))
                        obs["both_tables_and_recency"].append(((p,q,dated),z))
                        obs["both_tables_values_only"].append(((q,p,bag),z))
                        obs["without_first_table"].append(((bag,q),z))
                        obs["without_second_table"].append(((bag,p),z))
                        obs["source_values_only"].append((bag,z))
                verify_views(record["views"],obs, f"{kind}/{order}/{action}")
                best = profiles[record["views"]["both_tables_and_recency"]]["best_correct"]
                require(fields["specified_correct"] <= best, "rule exceeds optimal bound")
                tests += 1

    require(tests==50,"missing scenarios")
    require(data["ambiguity_control"].keys()=={"misleading","independent_noise"},"noise regimes")
    for kind,record in data["ambiguity_control"].items():
        obs = defaultdict(list)
        right = 0
        independent = kind=="independent_noise"
        for z,x,p,q in base:
            for shift in range(0 if independent else 1,3):
                j = (x+shift)%3
                pred = (q[0]*(p[0]*j+p[1])+q[1])%3
                right += int(pred==z)
                obs["backup_alone"].append(((p,q,j),z))
                obs["unordered_pair"].append(((p,q,frozenset([x,j])),z))
                obs["fixed_primary_first"].append(((p,q,x,j),z))
                for pair in ((x,j),(j,x)):
                    obs["balanced_order"].append(((p,q,pair),z))
        require(right==record["follow_backup_correct"]==(108 if independent else 0),"forced follow result")
        require(record["n"]==(324 if independent else 216),"noise world count")
        verify_views({k:v for k,v in record.items() if k not in ("follow_backup_correct","n")},obs,kind)
    require(used==profiles.keys() and len(set(json.dumps(x,sort_keys=True) for x in profiles.values()))==len(used),
            "unused or duplicated profiles")

    # Conditional on a value, all cue orientations are fair independent flips.
    # Conditioning on one perfectly identifying binary cue halves the number
    # of states. When that cue is hidden, exactly half remain identifiable by chance.
    identity = {}
    for kind,n in (("same_title",24),("distinct_titles",48)):
        signals = {"exchangeable":None,"first_is_primary":"constant",
                   "newer_is_primary":"with_time","style_marks_primary":"with_style"}
        if kind=="distinct_titles":
            signals["title_marks_primary"] = "with_title"
        identity[kind] = {}
        for experiment,signal in signals.items():
            size = n if signal is None else n//2
            correct = {cue: size if signal=="constant" or (signal is not None and cue in (signal,"full"))
                       else size//2 for cue in ("value","with_time","with_style","with_title","full")}
            identity[kind][experiment] = {"n":size,"best_correct":correct}
    require(identity == data["identity_control"],"source identity leakage")
    return dict(scenarios=tests,view_histograms_verified=tests*5+8+2*4,
                distinct_histograms=len(used),identity_cases=sum(map(len,identity.values())),
                primary_assignment_worlds=4*108+216, status="pass")


if __name__ == "__main__":
    print(json.dumps(check(json.loads(Path(__file__).with_name("relay_bound.json").read_bytes())),sort_keys=True))
