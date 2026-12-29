"""Verify local cached HF snapshot, never fetch anything."""
import argparse,hashlib,sys,json,os,platform
from pathlib import Path
from importlib import metadata
REV="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
def manifest(path):
    blobs=path.parent.parent/"blobs"
    rows={}
    if path.name!=REV: raise ValueError("unexpected revision")
    for p in sorted(path.rglob("*")):
        if p.is_dir(): continue
        blob=p.resolve(strict=True)
        if blob.parent!=blobs.resolve(): raise ValueError("not a cached HF object")
        n=blob.stat().st_size
        git_hash=hashlib.sha1(f"blob {n}\0".encode()) if len(blob.name)==40 else None
        digest=hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda:f.read(4194304),b""):
                digest.update(chunk)
                if git_hash: git_hash.update(chunk)
        if (git_hash or digest).hexdigest()!=blob.name: raise ValueError("cached blob failed verification: "+p.name)
        rows[p.relative_to(path).as_posix()]=dict(size=n,sha256=digest.hexdigest(),blob=blob.name)
    index=json.loads((path/"model.safetensors.index.json").read_bytes())
    shards=set(index["weight_map"].values())
    if len(shards)!=4 or not shards<=rows.keys() or len(rows)!=16: raise ValueError("incomplete cached snapshot")
    names="torch transformers vllm peft numpy safetensors triton flash-linear-attention fla-core accelerate huggingface-hub scipy tokenizers".split()
    return dict(model="Qwen/Qwen3.5-9B",revision=REV,files=rows,python=platform.python_version(),
                dependencies={k:metadata.version(k) for k in names})
if __name__=="__main__":
    p=Path(os.environ["HF_HOME"])/"hub/models--Qwen--Qwen3.5-9B/snapshots"/REV
    result=manifest(p)
    dest=Path("results/model_manifest.json")
    data=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    if dest.exists() and dest.read_bytes()!=data:raise ValueError("environment changed")
    if not dest.exists():dest.write_bytes(data)
    print("verified",len(result["files"]),"files",sum(x["size"] for x in result["files"].values()),"bytes")
    print(result["dependencies"])
