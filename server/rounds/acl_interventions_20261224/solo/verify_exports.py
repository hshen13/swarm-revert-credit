"""CPU-only: compare training tensors with live, short-lived serving exports."""
import time, json, hashlib, sys, struct, os
from pathlib import Path

def check(x,msg):
    if not x: raise ValueError(msg)
def sha(data):return hashlib.sha256(data).hexdigest()
def tensors(raw):
    size=struct.unpack("<Q",raw[:8])[0]
    header=json.loads(raw[8:8+size])
    body=memoryview(raw)[8+size:]
    return {name:(m["dtype"],m["shape"],sha(body[slice(*m["data_offsets"])]))
            for name,m in header.items() if name!="__metadata__"}
def verify(root,p):
    k=p.relative_to(root/"adapters/clean_train")
    chk=json.loads((root/"results/clean_train"/k/"summary.json").read_bytes())["checkpoint"]
    raw=(p/"adapter_model.safetensors").read_bytes()
    v=(p/"vllm/adapter_model.safetensors").read_bytes()
    check(sha(raw)==chk["adapter_model.safetensors"],"adapter hash mismatch")
    check(sha((p/"vllm/adapter_config.json").read_bytes())==chk["adapter_config.json"],"config hash mismatch")
    a=tensors(raw)
    b=tensors(v)
    mapped={name.replace("model.model.layers.","model.model.language_model.layers."):val for name,val in a.items()}
    check(mapped==b and len(a)==256,"serving tensor drift")
    return dict(adapter=str(k),tensor_count=len(a),export_sha256=sha(v),checkpoint_sha256=sha(raw),
                per_tensor_digest=sha(json.dumps(a,sort_keys=True).encode()))
def main():
    root=Path(".")
    dst=root/"results/exports"
    dst.mkdir(parents=True,exist_ok=True)
    while True:
        for f in sorted((root/"adapters/clean_train").glob("*/update_*/vllm/adapter_model.safetensors")):
            p=f.parent.parent
            out=dst/(p.parent.name+"_"+p.name+".json")
            if out.exists(): continue
            try:
                data=verify(root,p)
                tmp=out.with_suffix(".tmp")
                tmp.write_text(json.dumps(data,sort_keys=True)+"\n")
                tmp.replace(out)
                print(data,flush=True)
            except FileNotFoundError:
                if f.is_file(): raise
        if "--watch" not in sys.argv or not Path("queue/study.running").exists() or Path("STOP").exists(): break
        time.sleep(20)
if __name__=="__main__":main()
