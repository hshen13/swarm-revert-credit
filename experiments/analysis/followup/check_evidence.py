"""Reconcile anonymous receipts with row-level outcomes and total cost records."""
from collections import Counter
from pathlib import Path
import json
import math
from statistics import mean
from itertools import combinations
from summarize import CAPS
from summarize import ARMS, GRID, REF, RUNS, TRAIN, PRIMARY, PAIRS, require

def read(name):
    return json.loads(Path(name).read_bytes())

def close(a,b):
    require(math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12),f"disagreement {a!r} vs {b!r}")

def checks():
    receipt=read("evidence/blind_receipt.json")
    tr=read("evidence/verify_training.json")
    ev=read("evidence/verify.json")
    exports=read("evidence/exports.json")
    restart=read("evidence/cold_restart.json")
    judges=read("evidence/lead_format.json")
    audit=read("evidence/split_audit.json")
    require((receipt["complete_arms"],receipt["verified_rows"],receipt["held_labels_opened"])==
            (28,8400,False) and set(receipt["runs"])==set(RUNS),"generation receipt")
    require(all(v["complete"] and v["rows"]==300 for v in receipt["runs"].values()),"short arm")
    require(tr["status"]=="pass" and not tr["errors"] and not tr["review"], "training audit")
    require(tr["complete_runs"]==18 and set(tr["runs"])==set(TRAIN) and
            tr["verified_updates"]==144 and tr["verified_rollouts"]==9216 and
            tr["verified_optimizer_steps"]==1152 and tr["retokenized_factual_prompts"]>0, "training totals")
    require(len(tr["initial_pairs"])==45 and all(r["different_trajectories"]==0 and
            r["episodes"]==r["exact_including_logprobs"]==64 for r in tr["initial_pairs"].values()), "initial pairs")
    require(len(exports)==126 and {r["adapter"] for r in exports}==
            {f"{m}/update_{i}" for m in TRAIN for i in range(1,8)} and
            all(r["tensor_count"]==256 for r in exports), "intermediate exports")
    require(restart["exact_training_reproduction"] and restart["final_tensors_match"] and
            restart["final_tensor_count"]==256 and len(restart["rounds"])==2,"restart")
    for row in restart["rounds"]:
        require(not row["unmatched_calls"] and not any(row["call_differences"].values())
                and not any(row["episode_differences"].values()) and row["same_alias_scores"]
                and not row["max_loss_delta"] and not row["max_gradient_norm_delta"], "restart details")
    for pair,counts in audit["checks"].items():
        require(not any(counts[k] for k in ("ids","component_ids","exact_bodies","exact_questions",
                "questions_jaccard85","bodies_jaccard90")), pair)
    totals=Counter()
    costs=read("costs.json")
    by_method={}
    require(set(costs["training"])==set(TRAIN) and len(judges)==24,"cost inventory")
    for name in ARMS:
        aggregate=Counter()
        for s in range(1,4):
            m=f"{name}-s{s}"
            updates=tr["runs"][m]["updates"]
            records=costs["training"][m]
            require(len(records)==len(updates)==8,"training steps")
            for i,(update,record) in enumerate(zip(updates,records,strict=True),1):
                require(update["step"]==i and update["rollouts"]==64 and
                        update["optimizer_steps"]==record["optimizer_steps"]==8,"update shape")
                if name=="BL-LEAD-8":
                    j=judges[f"{m}/update_{i}"]
                    require(sum(j["counts"].values())==j["calls"]==update["credit"]["judge_calls"] and
                            sum(v for k,v in j["counts"].items() if k.endswith("_valid"))==
                            j["parsed"]==update["credit"]["parsable_judges"], "judge trace")
                    totals.update(j["counts"])
                    totals.update({key:j[key] for key in ("parsed","calls","reports_without_grade")})
                for key in ("optimizer_steps","zero_gradient_steps"):
                    aggregate[key]+=record[key]
                for key in ("calls","optimized","rollouts"):
                    aggregate[key]+=update[key]
                for channel in ("credit","factual"):
                    for metric,value in record[channel].items():
                        require(value>=0 and math.isfinite(value), "training cost")
                        aggregate[channel+"_"+metric]+=value
        require(aggregate["optimizer_steps"]==192 and aggregate["rollouts"]==1536,"method totals")
        by_method[name]=dict(aggregate)
    totals["unparsed"]=totals["calls"]-totals["parsed"]
    hours={}
    end=0
    for lease in costs["leases"]:
        require(lease["start_s"]>=end and lease["seconds"]>=0,"overlapping reservation")
        end=lease["start_s"]+lease["seconds"]
    for key,flag in [("current",False),("archived",True),("reserved",None)]:
        hours[key]=sum(r["seconds"] for r in costs["leases"] if flag is None or r["historical"]==flag)/3600
        close(hours[key],costs[key+"_gpu_hours"])
    observations=read("observations.json")
    stats=read("statistics.json")
    hits={}
    verified={r["arm"]:r for r in ev["runs"]}
    require(ev["passed"] and ev["all_held_generation_mtimes_before_scoring"] and set(verified)==set(RUNS),
            "inference audit")
    for run,rows in observations["runs"].items():
        v=verified[run]
        require(receipt["runs"][run]["manifest_sha256"]==v["generated_sha256"],"generation changed")
        hits[run]=[r["em"] for r in rows]
        keys=set(GRID)|({"unclosed_reasoning"} if run in REF else
                       {"accepted_cards","reader_calls","exact_first_wave","hop_first_wave"})
        require(len(rows)==300 and all(set(r)==keys for r in rows),"row structure")
        require(stats["runs"][run]["correct"]==[sum(hits[run])]==[v["correct"]],"EM count")
        close(v["f1"],mean(r["f1"] for r in rows))
    for name in ARMS:
        hits[name]=[mean(z) for z in zip(*(hits[f"{name}-s{i}"] for i in range(1,4)),strict=True)]
    require(set(stats["contrasts"])=={m+" vs "+b for m,b in PAIRS},"contrast family")
    for m,b in PAIRS:
        v=stats["contrasts"][m+" vs "+b]
        d=[x-y for x,y in zip(hits[m],hits[b],strict=True)]
        close(mean(d),v["em"])
        require(v["primary"]==((m,b) in PRIMARY) and
                [v[k] for k in ("wins","losses","unchanged")]==
                [sum(z>0 for z in d),sum(z<0 for z in d),d.count(0)],"paired outcomes")
        if v["primary"]:
            require(set(v["subsets"])==set(observations["masks"]),"sensitivity inventory")
            for key,mask in observations["masks"].items():
                subset=[z for z,keep in zip(d,mask,strict=True) if keep]
                require(len(subset)==v["subsets"][key]["n"],"mask size")
                close(mean(subset),v["subsets"][key]["em"])
    paired={}
    for mode,labels in CAPS.items():
        pairs=read("evidence/paired_"+mode+".json")["pairs"]
        for pair,(a,b) in zip(pairs,combinations(labels,2),strict=True):
            require(pair["caps"]==[int(x.split("-")[1]) for x in (a,b)] and
                    pair["same_prompt_settings_seed"] and pair["n"]==300,"pairing")
            rows=pair["observations"]
            for row,short,long in zip(rows,observations["runs"][a],observations["runs"][b],strict=True):
                require((row["short"],row["long"],row["short_cut"],row["long_cut"])==
                        (short["completion_tokens"],long["completion_tokens"],short["cut"],long["cut"]),
                        "length or cap mismatch")
            for key in ("short_cut","long_cut","short_is_prefix"):
                require(sum(r[key] for r in rows)==pair[key],"paired count")
            require(sum(not r["identical"] and not r["short_cut"] for r in rows)==
                    pair["different_despite_not_cut"], "prefix audit")
            paired[a+" vs "+b]={k:v for k,v in pair.items() if k!="observations"}
    return dict(lease_hours=hours, training_totals_over_three_runs=by_method, judge=totals, length_pairs=paired,
                matched_initial_pairs=len(tr["initial_pairs"]), intermediate_exports=len(exports),
                export_tensor_checks=sum(r["tensor_count"] for r in exports),
                verification_warnings=ev["warnings"],question_masks={k:sum(v) for k,v in observations["masks"].items()},
                comparisons=len(PAIRS), primary=len(PRIMARY))

if __name__=="__main__":
    print(json.dumps(checks(),indent=2,sort_keys=True,allow_nan=False))
