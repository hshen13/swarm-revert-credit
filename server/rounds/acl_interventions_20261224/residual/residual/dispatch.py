"""Bounded GPU leases with integrity rechecks and post-generation sealing."""
from pathlib import Path
import fcntl,os,subprocess as sp,shutil,time,sys
root=Path.cwd()
arm="residual"
assert __debug__ and root.name==arm and root.parent.name=="acl_interventions_20261224"
py=[sys.executable,"-Bu",arm+"/audit_branches.py"]
def check():
    assert not Path("STOP").exists() and shutil.disk_usage(".").free>40400000000,"stop or disk"
    sp.run(["sha256sum","-c","--quiet","freeze.sha256"],check=True)
def cpu(phase):
    check()
    sp.run(py+[phase],check=True,env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
with open("queue/driver.lock","a") as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cpu("check")
    for lease in range(5):
        check()
        logfile=Path("logs")/("generate_"+str(time.time_ns())+".log")
        before=sum(1 for f in Path("results").rglob("*.json"))
        print(time.time(),"request",lease,logfile,before,flush=True)
        with logfile.open("x") as out:
            rc=sp.run(["bash","/workspace/arr_sd_shared/fetch_then_run.sh",
                    "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    "timeout","-k","20s","7040s",*py,"generate"],stdout=out,stderr=sp.STDOUT).returncode
        after=sum(1 for f in Path("results").rglob("*.json"))
        print(time.time(),"return",rc,after,flush=True)
        if rc==0:
            import json,collections
            z=Path("results/residual_audit")
            sample=json.loads((z/"sample.json").read_bytes())
            counts=collections.Counter(x['seed'] for x in sample["samples"])
            b=sample["batch_cards"]
            expected=sum((cnt+b-1)//b for cnt in counts.values())
            if len(list((z/"batches").glob("*.json")))==expected: break
        assert rc in (0,124,137) and after>before,"generation failed or stalled"
    else: raise RuntimeError("lease budget exhausted")
    cpu("seal")
    cpu("score")
    print("complete",time.time())
