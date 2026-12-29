"""Diagnostic only. Never incorporated into the scientific sample."""
from pathlib import Path
import json,gzip,hashlib
import numpy as np
def read(p):
    return json.loads(p.read_bytes() if p.exists() else gzip.decompress(Path(str(p)+".gz").read_bytes()))
def keys(rows):
    out={}
    for r in rows:
        for w in r["waves"]:
            for c in [x["call"] for x in w["readers"]]+w.get("answerer_samples",[]):
                out[r["episode"],c["action"]]=c
    return out
def compare(step):
    new=Path("results/clean_train/S-s1")/("update_"+str(step))
    old=Path("archive/v2_fault")/new
    a=keys(read(new/"rollout.json")["rows"])
    b=keys(read(old/"rollout.json")["rows"])
    common=a.keys()&b.keys()
    out={"n":len(a),"unpaired":len(a.keys()^b.keys()),"step":step,
         "differences":{k:sum(a[i][k]!=b[i][k] for i in common) for k in ["seed","prompt_ids","completion_ids","text","sample_logprobs"]}}
    s1=read(new/"scores.json")["scoring"]
    s2=read(old/"scores.json")["scoring"]
    out["new_score_retries"]=s1["eager_vllm_retry_batch"]
    out["old_score_retries"]=s2["eager_vllm_retry_batch"]
    out["new_scoring"]=sorted(set(s1["score_paths"]))
    if not out["unpaired"] and not out["differences"]["completion_ids"] and not out["differences"]["prompt_ids"]:
        d=np.abs(np.array([v for board in s1["log_scores"] for v in board])-np.array([v for board in s2["log_scores"] for v in board]))
        out["alias_logprob_abs_diff"]={"n":len(d),"mean":float(np.mean(d)),"max":float(np.max(d))}
    if (old/"summary.json").exists():
        out["weights_equal"]=read(new/"summary.json")["checkpoint"]["adapter_model.safetensors"]==read(old/"summary.json")["checkpoint"]["adapter_model.safetensors"]
    return out
if __name__=="__main__":
    for i in range(1,4):
        if (Path("results/clean_train/S-s1")/f"update_{i}"/"summary.json").exists(): print(json.dumps(compare(i)))
