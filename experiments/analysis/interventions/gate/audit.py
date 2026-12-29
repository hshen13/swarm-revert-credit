"""CPU-only inventory gate and end-of-run receipt reconciliation. Run from the isolated root."""
from collections import Counter
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
from patch import CHECK, REPLAY, BLIND, RUNS, digest, install, require

RESULTS = Path("results")
PRE = RESULTS/"blind_receipt.json"
SPLIT = "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return digest(Path(path).read_bytes())


def seal(final):
    raw = subprocess.check_output([sys.executable,"-B",BLIND,"--complete","--batch-invariant","0"],
                                  env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
    b = json.loads(raw)
    require(b["script_sha256"] == sha(BLIND) and b["held_labels_opened"] is False, "blind verifier mismatch")
    require((b["complete_arms"],b["verified_rows"]) == (3,900) and set(b["runs"]) == set(RUNS),
            "expected three completed runs")
    require(all(r["rows"]==300 and r["complete"] for r in b["runs"].values()), "incomplete condition")
    if not final:
        require(not list((RESULTS/"eval").glob("*/scores.json*")) and
                not (RESULTS/"observations.json").exists() and not (RESULTS/"verify.json").exists(),
                "outcomes already present")
    if PRE.is_file():
        require(read(PRE) == b, "blind inventory changed")
    else:
        require(not final, "no prior seal")
        with PRE.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
    return b


def validate_training(t):
    require(t["status"]=="pass" and not t["errors"] and not t["review"] and
            t["split_sha256"]==SPLIT and t["verifier_sha256"]==sha(CHECK), "training verification failed")
    require((t["complete_runs"],t["verified_updates"],t["verified_optimizer_steps"],t["verified_rollouts"])
            == (3,24,192,1536) and set(t["runs"])==set(RUNS), "training schedule changed")
    totals, per_run = Counter(), {}
    for name in RUNS:
        gate, timing=Counter(),Counter()
        updates=t["runs"][name]["updates"]
        require([u["step"] for u in updates] == list(range(1,9)), "update gaps")
        for u in updates:
            step = u["step"]
            sd = RESULTS/"clean_train"/name/f"update_{step}"/"summary.json"
            require(sha(sd)==u["summary_sha256"],"training summary drift")
            if step<8:
                x=read(RESULTS/"exports"/f"{name}_update_{step}.json")
                require(x["adapter"]==f"{name}/update_{step}" and x["tensor_count"]==256 and
                        x["checkpoint_sha256"]==read(sd)["checkpoint"]["adapter_model.safetensors"],
                        "missing or mismatched intermediate tensor check")
            c=u["credit"]
            require((u["optimizer_steps"],u["rollouts"],c["boards"],c["edits"])==(8,64,64,0), "protocol drift")
            g=c["gate"]
            n=g["posted"]+g["silent"]+g["rejected"]
            require(g["kept_nonzero"]<=g["posted"] and g["masked_nonzero"]<=n-g["posted"] and
                    n+64<=u["calls"] and 0<=u["optimized"]-g["kept_nonzero"]<=64,
                    "reader/answerer accounting mismatch")
            gate.update(g)
            timing.update({k:u[k] for k in ("calls","optimized","zero_grad_steps")})
        per_run[name]={"reader_gate":dict(gate),**timing}
        totals.update(gate)
    require(t["retokenized_factual_prompts"]==sum(x["calls"] for x in per_run.values())>0,
            "missing tokenizer replay")
    return {"by_run":per_run,"total_reader_gate":dict(totals),"gate_changed_nonzero_weights":totals["masked_nonzero"]>0}


def finish(b):
    t=read(RESULTS/"verify_training.json")
    out=validate_training(t)
    v=read(RESULTS/"verify.json")
    require(v["passed"] and v["full_held_inventory"] and v["all_held_generation_mtimes_before_scoring"]
            and v["verifier_sha256"]==sha(REPLAY) and v["split_sha256"]==SPLIT,
            "evaluation replay failed")
    require(v["n_runs"]==v["n_held_arms"]==len(v["runs"])==3 and v["n_questions"]==900 and
            {x["arm"] for x in v["runs"]}==set(RUNS),"evaluation inventory drift")
    for row in v["runs"]:
        name=row["arm"]
        adapter=read(RESULTS/"clean_train"/name/"update_8"/"summary.json")
        require(row["n"]==300 and row["role"]=="held" and row["sha256"]==adapter["checkpoint"]
                and row["training_config_digest"]==adapter["config_digest"]
                and row["generated_sha256"]==b["runs"][name]["manifest_sha256"]
                and row["scores_sha256"]==sha(RESULTS/"eval"/name/"scores.json"), "prediction provenance drift")
    return {**out,"replay_warnings":v["warnings"],"score_receipts_checked":3,
            "training_verification_sha256":sha(RESULTS/"verify_training.json"),
            "evaluation_verification_sha256":sha(RESULTS/"verify.json")}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal",action="store_true",help="create or check the blind receipt before any grading")
    mode.add_argument("--final",action="store_true",help="read-only check after both verifiers have run")
    args=parser.parse_args()
    require(__debug__,"Use Python without optimization")
    with contextlib.redirect_stdout(sys.stderr):
        install(Path.cwd().resolve(),Path(__file__).resolve().parent,False)
    require(sha("plan/clean/split.json")==SPLIT,"changed split")
    b=seal(args.final)
    result=finish(b) if args.final else {}
    print(json.dumps({"blind_receipt_sha256":sha(PRE),"verified_rows":900,**result},sort_keys=True))
