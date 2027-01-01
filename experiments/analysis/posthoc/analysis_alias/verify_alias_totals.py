"""Cross-check anonymized paired sensitivity counts against released training receipts.
Run python -B verify_alias_totals.py ../.. from this directory.
The two JSON inputs are outputs of check_sync.py and check_sync_sensitivity.py.
All figures refer to saved actions once, prior to PPO reuse. No retraining.
"""
from pathlib import Path
import json, sys, zipfile, math

def check(value):
    if not value:
        raise ValueError("inconsistent training aggregates")

def verify(software, root):
    observed, replay = [json.loads((root/file).read_text(encoding="utf-8-sig"))
                        for file in ("observed.json", "sensitivity.json")]
    def load(name):
        key = "followup/evidence/"+name
        if Path(software).is_dir():
            return json.loads((Path(software)/key).read_bytes())
        with zipfile.ZipFile(software) as z:
            return json.loads(z.read(key))
    audit = load("split_audit.json")
    receipt = load("verify_training.json")
    check(receipt["status"]=="pass" and receipt["split_sha256"]==audit["files_sha256"]["split.json"])
    check(audit["ids_sha256"]["train"]==audit["historic_checksums"]["train"])
    check(observed["labels_and_order_verified"] and replay["labels_and_order_verified"])
    check(observed["training_items"]==replay["training_items"]==128)
    check(replay["snapshot_directory_is_pinned_revision"] and replay["tokenizer_backend"]!="unavailable")
    out = {}
    for arm in ("S","F-CS","F-GS"):
        obs = observed["arms"][arm]
        rep = replay["arms"][arm]
        recs = [u for i in (1,2,3) for u in receipt["runs"][f"{arm}-s{i}"]["updates"]]
        check(len(recs)==obs["updates"]==rep["verified"]["updates"]==24)
        check(rep["verified"]["actions"]==sum(u["advantages"] for u in recs))
        check(rep["verified"]["max_error"]==0)
        check(sum(u["rollouts"] for u in recs)==obs["factual"]==rep["answerers"]["n"]==1536)
        check(sum(u["credit"]["boards"] for u in recs)==sum(obs.get(k,0) for k in ["factual","edits"]))
        check(sum(u["credit"]["edits"] for u in recs)==obs.get("edits",0))
        for kind in ["factual","edits"]:
            check(rep["boards"].get(kind+"_n",0)==obs.get(kind,0))
            check(rep["boards"].get(kind+"_gt1_old",0)==obs.get(kind+"_sync_gt1",0))
        for bucket,den,num in [("correct","em_correct","em_correct_negative_advantage"),
                               ("on_board_correct","reward_one","reward_one_negative_advantage"),
                               ("off_board_correct","em_correct_offboard","em_correct_offboard_negative_advantage")]:
            check(rep[bucket]["n"]==obs[den] and rep[bucket]["negative_old"]==obs[num])
        a = rep["accepted"]
        for field in ["n","changed","strict_sign_flip","nonzero_old","nonzero_new","l1_old","l1_new","l1_delta"]:
            check(math.isclose(a[field], rep["alias"][field]+rep["other"][field], abs_tol=1e-9,rel_tol=1e-12))
        check(arm=="F-GS" or a["n"]==obs["edits"])
        out[arm] = dict(
            actions_verified=rep["verified"]["actions"], factual=obs["factual"],edited=obs.get("edits",0),
            sync_gt_one_factual=obs["factual_sync_gt1"],sync_gt_one_edited=obs.get("edits_sync_gt1",0),
            accepted=a["n"],accepted_changed=a["changed"],accepted_strict_sign_flips=a["strict_sign_flip"],
            accepted_relative_L1_change=a["l1_delta"]/a["l1_old"],
            exact_correct_negative_on_board_old=rep["on_board_correct"]["negative_old"],
            exact_correct_negative_on_board_new=rep["on_board_correct"]["negative_new"],
            exact_correct_negative_off_board_old=rep["off_board_correct"]["negative_old"],
            exact_correct_negative_off_board_new=rep["off_board_correct"]["negative_new"])
    totals={k:sum(a[k] for a in out.values()) for k,v in out["S"].items() if isinstance(v,int)}
    return dict(arms=out,totals=totals,scope="offline, paired, frozen rollouts only")

if __name__=="__main__":
    print(json.dumps(verify(sys.argv[1],Path(__file__).parent),sort_keys=True,indent=2))
