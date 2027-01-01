"""Stage an isolated copy of the verified QA implementation. No GPU use."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

SOURCE = Path(__file__).resolve().parents[2]/"followup"
HUB = Path(os.environ.get("HF_HOME",SOURCE/".hf_home")).resolve()/"hub/models--Qwen--Qwen3.5-9B/snapshots"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SPLIT = "plan/clean/split.json"
RAW = "data/raw/musique_train.jsonl"
QUAL = "results/adapter_a42/qwen35_9b/summary.json"
PINS = "3cd2119de3227faa088e507616f60342aa8f1d5900254201c92f483ba9c073a9"
LATER = ("plan/clean/held.inputs.jsonl","plan/clean/held.labels.jsonl","plan/clean/dev.labels.jsonl")
REQUIRED = {"blind_audit.py","verify_exports.py","train/verify_train.py",
            "eval/verify_runs.py","eval/clean_io.py","eval/run_eval.py","eval/score_eval.py",
            "plan/clean/dev.inputs.jsonl","plan/clean/train.inputs.jsonl","plan/clean/train.labels.jsonl",
            SPLIT,"plan/clean/split_audit.json",RAW, *LATER}
CONFIG = Path("provenance.json")


def require(test, message):
    if not test:
        raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def install(name, expected):
    """Only materialize the files explicitly needed at this phase."""
    dst = Path(name)
    require(not dst.is_symlink() and dst.resolve()==Path.cwd()/dst, f"unexpected path {dst}")
    if dst.exists():
        require(sha(dst)==expected,f"changed file {dst}")
        return
    data=(SOURCE/dst).read_bytes()
    require(hashlib.sha256(data).hexdigest()==expected,f"unrecognized source {dst}")
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_suffix(dst.suffix+".install")
    tmp.write_bytes(data)
    tmp.replace(dst)


def source_plan():
    where=Path(__file__).with_name('stage.json')
    require(sha(where)==PINS,"staging map changed")
    pins=read(where)
    require(REQUIRED<=pins.keys(),"stage incomplete")
    return pins


def stage():
    root=Path.cwd()
    require(root.name=="qa" and root.parent.name=="rerun" and root==Path(__file__).resolve().parent,
            "wrong experiment directory")
    require(not (root.stat().st_mode & 0o077),"QA runtime must be private (mode 700)")
    require(not Path("queue/study.running").exists() and not Path("freeze.sha256").exists(),"already launched")
    for name in ("adapters","results/clean_train","results/eval","results/exports","queue","logs"):
        p=Path(name)
        require(p.resolve()==root/p and (not p.exists() or not any(p.iterdir())),f"occupied: {name}")
        p.mkdir(parents=True,exist_ok=True)
    pins=source_plan()
    for name,digest in pins.items():
        if name not in LATER and name!=RAW:
            install(name,digest)
    for link, target in [(Path(RAW),(SOURCE/RAW).resolve())]:
        require(link.parent.resolve()==root/link.parent,"shared parent")
        link.parent.mkdir(exist_ok=True,parents=True)
        if not link.exists():
            link.symlink_to(target)
        require(link.is_symlink() and link.resolve()==target.resolve() and target.exists(),"bad link")
    require(sha(RAW)==pins[RAW],"training corpus mismatch")
    require(all(not Path(n).exists() for n in LATER),"premature evaluation files")
    require((HUB/REV/"tokenizer.json").is_file(),"missing original snapshot")
    CONFIG.write_text(json.dumps({"source":str(SOURCE),"pins":PINS,"files":pins,"deferred":LATER,
                                  "model_revision":REV},sort_keys=True,indent=2)+"\n")


def freeze():
    require(Path("PLAN.md").stat().st_size>0,"missing protocol")
    require(not Path("freeze.sha256").exists(),"already frozen")
    paths=[Path(n) for n in read(CONFIG)["files"] if n not in LATER]
    paths.extend(Path("repair").rglob("*"))
    paths.extend(p for p in Path(".").iterdir() if p.is_file())
    paths.append(Path("code/swarm/substitute.py"))
    paths=sorted(set(p for p in paths if p.is_file() and "__pycache__" not in p.parts))
    require(all(not p.is_symlink() or str(p)==RAW for p in paths),"unexpected symlink")
    require(not set(map(str,paths)).intersection(LATER),"early evaluation files")
    text="".join(f"{sha(p)}  {p}\n" for p in paths)
    with Path("freeze.sha256").open("x") as f:
        f.write(text)
    sp.run(["sha256sum","--quiet","-c","freeze.sha256"],check=True)
    print("frozen",len(paths),"files",sha("freeze.sha256"))


if __name__=="__main__":
    require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU preparation only")
    {"stage": stage, "freeze": freeze}[sys.argv[1]]()
