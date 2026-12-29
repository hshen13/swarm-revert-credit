"""Pair inference settings and generated outputs without consulting labels or reward files."""
from itertools import combinations
from pathlib import Path
from statistics import mean
import argparse
from clean_io import check, commit, digest, predictions, read, sha


def compare(runs):
    check(len(runs)>=2, "supply two or more directories for the same reference mode")
    groups=[]
    for folder in runs:
        plan,rows=predictions(folder)
        check(plan["mode"]!="swarm","expected single-agent rows")
        stack=sha(folder/"stack.json")
        check(read(folder/"generated.json")["stack_sha256"]==stack, "stack changed")
        check(not any(x[0]["cap"]==plan["cap"] for x in groups),"repeated cap")
        groups.append((plan,rows,stack))
    groups.sort(key=lambda x:x[0]["cap"])
    result=[]
    for (a,lo,stack1),(b,hi,stack2) in combinations(groups,2):
        check(stack1==stack2,"engine settings differ")
        check({k:v for k,v in a.items() if k not in ("cap","arm")}==
              {k:v for k,v in b.items() if k not in ("cap","arm")},"configurations differ beyond the cap")
        lengths=[]
        for first,second in zip(lo,hi,strict=True):
            c,d=first["call"],second["call"]
            for name in ("problem","prompt_sha256","prompt_tokens","seed","action","thinking","temperature",
                         "request_without_cap_sha256","adapter"):
                check(c[name]==d[name],f"unpaired reference {name}")
            check(c["cap"]==a["cap"] and d["cap"]==b["cap"],"incorrect cap")
            for z in (c,d):
                check(digest(z["completion_ids"])==z["completion_sha256"] and
                      z["completion_tokens"]==len(z["completion_ids"])<=z["cap"],"broken completion digest")
            prev,cur=c["completion_ids"],d["completion_ids"]
            idx=next((i for i,(u,v) in enumerate(zip(prev,cur)) if u!=v),min(len(prev),len(cur)))
            lengths.append(dict(short=len(prev),long=len(cur),short_cut=first["cut"],long_cut=second["cut"],
                                identical=prev==cur,short_is_prefix=idx==len(prev),prefix_tokens=idx))
        result.append({"caps":[a["cap"],b["cap"]],"n":len(lengths),
                       "same_prompt_settings_seed":True,
                       "short_is_prefix":sum(x["short_is_prefix"] for x in lengths),
                       "short_cut":sum(x["short_cut"] for x in lengths),
                       "long_cut":sum(x["long_cut"] for x in lengths),
                       "different_despite_not_cut":sum(not x["short_cut"] and not x["identical"] for x in lengths),
                       "short_mean_tokens":mean(x["short"] for x in lengths),
                       "long_mean_tokens":mean(x["long"] for x in lengths),"observations":lengths})
    return {"mode":groups[0][0]["mode"],"pairs":result}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=compare(args.runs)
    commit(args.out,report)
    for row in report["pairs"]:
        print({k:v for k,v in row.items() if k!="observations"})
