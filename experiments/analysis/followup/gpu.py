"""Portable launcher for the locked experiment. Run from a fresh copy in Linux."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

from summarize import ARMS, REF, SEEDS, RUNS, CAPS, require

ROOT = Path(__file__).resolve().parent
DATA = Path("plan/clean")
EVAL = Path("results/eval")
ADAPT = Path("adapters/clean_train")
TRAIN = Path("results/clean_train")
SPLIT = DATA / "split.json"
MODEL = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TRAINED = [f"{m}-s{i}" for i in SEEDS for m in ARMS]
ORDER = [TRAINED[0], "base", *REF[:6], *TRAINED[1:6], *REF[6:], *TRAINED[6:]]
RECEIPT = Path("results/blind_receipt.json")
PY = [sys.executable, "-Bu"]

def commands(run):
    require(run in RUNS, "unknown run")
    cmd = ["eval/run_eval.py", "--arm", run, "--out", EVAL/run, "--split", SPLIT, "--batch-size", "8"]
    if run in TRAINED:
        cmd.extend(["--checkpoint", ADAPT/run/"update_8"])
    return cmd

def environment(folder, cpu):
    cache = ROOT/"code/.cache"
    hf = Path(os.environ.get("HF_HOME", ROOT/".hf_home")).expanduser().resolve()
    env = dict(os.environ, PYTHONPATH=str(folder/"code"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_HOME=str(hf),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_XET="1",
               VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_FLASHINFER_SAMPLER="0",
               VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="1",
               VLLM_BATCH_INVARIANT="0", VLLM_TUNED_CONFIG_FOLDER=str(ROOT/"profile04"),
               XDG_CACHE_HOME=str(cache), VLLM_CACHE_ROOT=str(cache/"vllm"),
               TRITON_CACHE_DIR=str(cache/"triton"), TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),
               TMPDIR=str(cache/"tmp"))
    if cpu:
        env["CUDA_VISIBLE_DEVICES"]=""
    return env

def call(*args, folder=ROOT, cpu=True, capture=False):
    require(not (ROOT/"STOP").exists(), "STOP requested")
    proc = subprocess.run([*PY,*args], check=True, cwd=folder, env=environment(folder,cpu),
                          stdout=subprocess.PIPE if capture else None)
    return proc.stdout

def prepare():
    call("split/build.py", ".", DATA)
    call("split/sensitivity.py", ".", DATA, "results/masks.json")
    call("split/clusters.py", ".", DATA, "results/clusters.json")
    for name in ("split.json", "split_audit.json"):
        require((DATA/name).is_file(), "missing "+name)
    require(json.loads((DATA/"split_audit.json").read_bytes()) ==
            json.loads(Path("evidence/split_audit.json").read_bytes()), "different split audit")
    for path,expected in [
        (SPLIT,"e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"),
        (Path("results/masks.json"),"9e8264c3ce7824d2a1887aef71bfb9feb54d7508009cbe8e3233c0c96acda19d"),
        (Path("results/clusters.json"),"40b635b5473086c3d632dae9abd5006366bb9880f99b29e377a98b89b7d1e020")]:
        require(hashlib.sha256(path.read_bytes()).hexdigest()==expected, "different "+str(path))

def train(run):
    arm,seed=run.rsplit("-s",1)
    for _ in range(9):
        call("-m","swarm.clean_train","check",arm,seed)
        n=len(list((TRAIN/run).glob("update_*/summary.json")))
        if n==8:
            return
        call("-m","swarm.clean_train","train",arm,seed,"--seconds","6200","--split",SPLIT,cpu=False)
        require(len(list((TRAIN/run).glob("update_*/summary.json")))>n,"no training progress")
    raise RuntimeError("incomplete "+run)

def restart():
    work=ROOT/"restart"
    files=["data/raw/musique_train.jsonl","results/adapter_a42/qwen35_9b/summary.json",
           "plan/clean/split.json",*Path("plan").glob("*.json"),*Path("code/swarm").glob("*.py")]
    for item in files:
        out = work/item
        out.parent.mkdir(parents=True,exist_ok=True)
        if not out.is_file():
            shutil.copyfile(item,out)
        require(out.read_bytes()==Path(item).read_bytes(),"replica input drift")
    require(not (work/"data/raw/musique_dev.jsonl").exists() and
            not (work/"plan/clean/held.labels.jsonl").exists(),"labels in restart")
    for end in ("1","2"):
        call("-m","swarm.clean_train","check","S","1",folder=work)
        call("-m","swarm.clean_train","train","S","1","--max-updates",end,"--seconds","1500",
             folder=work,cpu=False)
        require((work/TRAIN/"S-s1"/("update_"+end)/"summary.json").is_file(),"short restart")
    call("../compare_restart.py",folder=work)

def seal():
    payload=call("blind_audit.py","--complete","--batch-invariant","0",capture=True)
    summary=json.loads(payload)
    require(summary["complete_arms"]==28 and summary["verified_rows"]==8400 and
            not summary["held_labels_opened"], "blind audit failed")
    if RECEIPT.exists():
        require(RECEIPT.read_bytes()==payload, "different generation receipt")
    else:
        require(not list(EVAL.glob("*/scores.json")), "scores precede receipt")
        with RECEIPT.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())

def generate():
    require(not list(EVAL.glob("*/scores.json")) and not RECEIPT.exists(), "generation already sealed")
    call("-m","swarm.clean_train","check","S","1")
    call("synthetic.py",cpu=False)
    marker=Path("queue/study.running")
    marker.parent.mkdir(exist_ok=True)
    marker.touch()
    worker=subprocess.Popen([*PY,"verify_exports.py","--watch"],env=environment(ROOT,True))
    try:
        for run in ORDER:
            require(worker.poll() is None,"export monitor exited")
            if run in TRAINED:
                train(run)
            call(*commands(run),cpu=False)
            if run=="S-s1" and not Path("results/cold_restart.json").exists():
                call("verify_exports.py")
                restart()
    finally:
        marker.unlink(missing_ok=True)
        status=worker.wait()
    require(status==0,"tensor verification failed")
    exports=Path("results/exports")
    for run in TRAINED:
        for step in range(1,8):
            d=json.loads((exports/f"{run}_update_{step}.json").read_bytes())
            require(d["tensor_count"]==256 and d["adapter"]==f"{run}/update_{step}", "tensor audit")
    seal()

def grade():
    require(RECEIPT.is_file(), "generate and seal first")
    seal()
    call("train/verify_train.py","--out","results/verify_training.json")
    for run in [*TRAINED,"base",*REF]:
        call(*commands(run),"--score-only")
    for mode,series in CAPS.items():
        call("eval/compare_caps.py","--runs",*[EVAL/x for x in series],
             "--out",f"results/paired_{mode}.json")
    call("eval/verify_runs.py","--runs",EVAL,"--split",SPLIT,"--out","results/verify.json")
    from analysis import audited,dump,analyze
    observations=audited()
    dump(Path("results/observations.json"),observations)
    dump(Path("results/statistics.json"),analyze(observations))

def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","generate","grade"))
    stage=p.parse_args().stage
    require(__debug__ and ROOT==Path.cwd(), "run from followup with assertions enabled")
    require(len(set(ORDER))==len(ORDER)==28 and set(ORDER)==set(RUNS),"run inventory")
    os.umask(0o077)
    (ROOT/"code/.cache/tmp").mkdir(parents=True,exist_ok=True)
    with Path(".experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=="prepare":
            prepare()
        elif stage=="generate":
            generate()
        else:
            grade()

if __name__=="__main__":
    main()
