"""Stage an isolated copy of the verified QA implementation. No GPU use."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

SOURCE = Path("/workspace/arr_swarm/rounds/clean_qa_20261221")
HUB = Path("/workspace/.hf_home/hub/models--Qwen--Qwen3.5-9B/snapshots")
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SPLIT = "plan/clean/split.json"
RAW = "data/raw/musique_train.jsonl"
QUAL = "results/adapter_a42/qwen35_9b/summary.json"
PINS = {
    "frozen.sha256":"68673045c6fe3495a4df1a1fc872a2727878b6e028fdbfca8790bf40336ed63f",
    "analysis.sha256":"b033038ffd4b83458e74c948bcb3fb0d94a0528577d064cbaa5af83ca569104d",
}
EXTRA = {
    "plan/rubrics/derived.json":"c3f0805d6f82d2a01f8d1d9da1ae0d73597bac7fa139476d1a4699aa9e017cc8",
    "plan/rubrics/draft.json":"a5dc187cdfc31e7143d7ca92ec7f86a64cfd4284c039bf29d4bfe76369bd0d37",
    "plan/models.json":"77f03f89baa3219f8cd8ffcd25c1c1a41970b42f5cff442c3289f7cc9dd1d517",
    "plan/a27_models.json":"b2361afe4f8b0fb0993ad026697e5aa37c1fe35a4d2335cae54b80c3ffc7cbae",
    "plan/smoke_v3.json":"e3cec8ea417edbea9b71a8cb493d6472f6aeea35e7f2610318006070064c2e46",
    "plan/train_v4pp.json":"4d5de904bd7a2480cf630da3e484212625d9543da826ad67d1479fce9d802a69",
    "plan/smoke_v4pp.json":"ccc6376e02435678c1cdd2db25a905357a63f07a04d7f7a26cd76efd381a651f",
    QUAL:"c0a603992f4bd0935df39e5eeff12dc9ee2eb919733971018d81cf377884da6e",
}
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
    pins=dict(EXTRA)
    for name,digest in PINS.items():
        require(sha(SOURCE/name)==digest, "unexpected base manifest")
        for line in (SOURCE/name).read_text().splitlines():
            sig, filename=line.split("  ",1)
            if filename in REQUIRED or filename.startswith(("code/swarm/","code/fcg_runner/","profile04/")):
                pins[filename]=sig
    require(REQUIRED <= pins.keys(), "missing base files")
    require(sum(n.startswith("code/swarm/") for n in pins)==147,"missing original modules")
    return pins


def stage():
    root=Path.cwd()
    require(root.name=="qa" and root.parent.name=="coop_20261226" and root==Path(__file__).resolve().parent,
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
    for link, target in [(Path(RAW),(SOURCE/RAW).resolve()), (Path("code/.venv"),SOURCE/"code/.venv")]:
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
