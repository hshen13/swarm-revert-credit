"""Offline integrity, unit tests, and numerical replay. No model imports or downloads."""
from pathlib import Path
from hashlib import sha256
import json
import math
import os
import re
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
E=ROOT/"exploratory"
F=ROOT/"followup"

def require(test, reason):
    if not test:
        raise ValueError(reason)

def tree(folder):
    manifest=(folder/"SHA256SUMS").read_text("utf8").splitlines()
    seen=set()
    for line in manifest:
        expected,name=line.split("  ",1)
        f=folder/name
        require(f.resolve().is_relative_to(folder) and not f.is_symlink() and name not in seen,name)
        require(sha256(f.read_bytes()).hexdigest()==expected,"changed file "+name)
        seen.add(name)
    return len(seen)

def run(folder,*args):
    env=dict(os.environ,PYTHONPATH=str(F/"code") if folder==F else "",
             PYTHONHASHSEED="0",PYTHONUTF8="1",PYTHONIOENCODING="utf-8",
             CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    p=subprocess.run([sys.executable,"-B",*args],cwd=folder,env=env,
                     text=True,encoding="utf8",capture_output=True)
    if p.returncode:
        sys.stderr.write(p.stdout[-2000:]+p.stderr[-7000:])
        raise RuntimeError("command failed "+" ".join(args))
    return p.stdout,p.stderr

def compare(a,b,tag="root"):
    require(type(a)==type(b),"type "+tag)
    if isinstance(a,dict):
        require(set(a)==set(b),"fields "+tag)
        for k in a:
            compare(a[k],b[k],tag+"."+k)
    elif isinstance(a,list):
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            compare(x,y,tag+f"[{i}]")
    elif isinstance(a,float):
        require(math.isfinite(a) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),"number "+tag)
    else:
        require(a==b,"value "+tag)

def main():
    require(sys.version_info>=(3,10),"Python 3.10 or newer required")
    print("Python",sys.version.split()[0],"NumPy",np.__version__)
    print("Verified",tree(ROOT),"file digests and",tree(E),"nested digests")
    count=0
    for folder,where in [(E,"."),(F,"."),(F,"split"),(F,"train"),(F,"eval")]:
        _,results=run(folder,"-m","unittest","discover","-s",where)
        match=re.search(r"Ran (\d+) tests?",results)
        require(match and int(match[1])>0 and results.strip().endswith("OK"),results)
        print(folder.name,where,match[1],"tests passed")
        count+=int(match[1])
    original,_=run(E,"reproduce.py")
    require(original.strip()==(E/"expected.txt").read_text("utf8").strip(),"exploratory output")
    print("Exploratory output matches expected.txt")
    current,_=run(F,"summarize.py")
    actual=json.loads(current)
    compare(actual,json.loads((F/"statistics.json").read_bytes()))
    evidence,_=run(F,"check_evidence.py")
    totals=json.loads(evidence)
    compare(totals,json.loads((F/"audit_totals.json").read_bytes()))
    print("Follow-up statistics and audit totals match")
    print(len(actual["contrasts"]),"contrasts,",totals["primary"],"primary,",
          len(totals["question_masks"]),"sensitivity masks,",len(totals["length_pairs"]),"cap pairs")
    for warning in totals["verification_warnings"]:
        print("Recorded verification limit:",warning)
    print("PASS",count,"offline tests and both numerical replays")

if __name__=="__main__":
    main()

    if not __debug__:raise RuntimeError('Do not disable assertions')
    extra,_=run(ROOT,'interventions/verify_added.py')
    print(extra.strip())
