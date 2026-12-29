"""Compare an independent cold restart to the uninterrupted first two S updates."""
from pathlib import Path
import json,gzip,hashlib
from verify_exports import sha,tensors
def read(p):
    return json.loads(p.read_bytes() if p.is_file() else gzip.decompress(Path(str(p)+".gz").read_bytes()))
def validate(condition,why):
    if not condition: raise ValueError(why)
def calls(rows):
    result={}
    for row in rows:
        for wave in row["waves"]:
            for c in [w["call"] for w in wave["readers"]]+wave.get("answerer_samples",[]):
                k=(row["episode"],c["action"])
                validate(k not in result,"duplicate call")
                result[k]=c
    return result
def main():
    here=Path("results/clean_train/S-s1")
    orig=Path("..")/here
    validate(read(here/"config.json")==read(orig/"config.json"),"changed config")
    audit={"matching_configuration":True,"protocol":"fresh process after update 1","rounds":[]}
    for step in [1,2]:
        name=f"update_{step}"
        a=here/name
        b=orig/name
        x=read(a/"summary.json")
        y=read(b/"summary.json")
        validate(x["questions"]==y["questions"] and len(x["optimizer_steps"])==8,"step schedule")
        p=read(a/"rollout.json")["rows"]
        q=read(b/"rollout.json")["rows"]
        validate([r["episode"] for r in p]==[r["episode"] for r in q],"different trial IDs")
        first,second=calls(p),calls(q)
        common=first.keys() & second.keys()
        field_diffs={k:sum(first[i][k]!=second[i][k] for i in common) for k in
                     ("prompt_ids","completion_ids","text","sample_logprobs","seed","finish")}
        diffs={key:sum(l[key]!=r[key] for l,r in zip(p,q,strict=True)) for key in ("answer","em","f1")}
        stats=dict(update=step,n=len(p),common_calls=len(common),unmatched_calls=len(first.keys()^second.keys()),
                   same_input_state=x["before"]==y["before"], same_output_state=x["after"]==y["after"],
                   same_weights=x["after"]["weights"]==y["after"]["weights"],
                   same_moments=x["after"]["moments"]==y["after"]["moments"],
                   same_advantages=x["files"]["advantages.json"]==y["files"]["advantages.json"],
                   call_differences=field_diffs,episode_differences=diffs,
                   config_hash_matches=x["config_digest"]==y["config_digest"],
                   optimizer_rows_match=all((u["tasks"],u["epoch"])==(v["tasks"],v["epoch"]) for u,v in zip(x["optimizer_steps"],y["optimizer_steps"],strict=True)),
                   max_loss_delta=max(abs(u["loss"]-v["loss"]) for u,v in zip(x["optimizer_steps"],y["optimizer_steps"],strict=True)),
                   max_gradient_norm_delta=max(abs(u["gradient_norm"]-v["gradient_norm"]) for u,v in zip(x["optimizer_steps"],y["optimizer_steps"],strict=True)),
                   checkpoint_hashes_match={k:x["checkpoint"][k]==v for k,v in y["checkpoint"].items()})
        left=read(a/"scores.json")["scoring"]
        right=read(b/"scores.json")["scoring"]
        stats["same_alias_method"]=left["score_paths"]==right["score_paths"] and left["scorer_stack"]==right["scorer_stack"]
        stats["same_alias_scores"]=left["log_scores"]==right["log_scores"]
        if not (field_diffs["prompt_ids"] or field_diffs["completion_ids"] or stats["unmatched_calls"]):
            delta=[abs(u-v) for g,h in zip(left["log_scores"],right["log_scores"],strict=True)
                   for u,v in zip(g,h,strict=True)]
            stats["matched_alias_scores"]={"n":len(delta),"different":sum(d!=0 for d in delta),
                                           "max_abs_delta":max(delta,default=0.)}
        audit["rounds"].append(stats)
    ck=Path("adapters/clean_train/S-s1/update_2")
    raw=(ck/"adapter_model.safetensors").read_bytes()
    validate(sha(raw)==x["checkpoint"]["adapter_model.safetensors"],"replica adapter hash")
    details=tensors(raw)
    reference=read(Path("../results/exports/S-s1_update_2.json"))
    audit["final_tensor_count"]=len(details)
    audit["final_tensors_match"]=sha(json.dumps(details,sort_keys=True).encode())==reference["per_tensor_digest"]
    audit["exact_training_reproduction"]=audit["final_tensors_match"] and all(
        not r["unmatched_calls"] and not any(r["call_differences"].values()) and not any(r["episode_differences"].values())
        and not r["max_loss_delta"] and not r["max_gradient_norm_delta"]
        and r["same_input_state"] and r["same_output_state"] and r["same_advantages"]
        and r["config_hash_matches"] and r["optimizer_rows_match"] and all(r["checkpoint_hashes_match"].values())
        and r["same_alias_method"] and r["same_alias_scores"] for r in audit["rounds"])
    dest=Path("../results/cold_restart.json")
    with dest.open("x") as f: json.dump(audit,f,indent=2,sort_keys=True)
    print(json.dumps(audit))
if __name__=="__main__": main()
