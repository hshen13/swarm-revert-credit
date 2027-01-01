"""Choose development-only nonsense names. Never use a label, condition or rollout to select.
All 96 positions including filler records get the same joint profile.
"""
from pathlib import Path
import json,os,hashlib
from token_profile import profile
from fixture import _layout
D=Path(__file__).resolve().parent
OFFSET=50000
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    from swarm.runtime import snapshot
    from swarm.ours_a13 import QWEN
    from transformers import AutoTokenizer
    roots=[Path(snapshot(QWEN)),Path("/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots/42433e90dad95123ab87729fd7011e7110629556")]
    info=D/"token_profile.json"
    assert digest(info)=="38e5416c7d59c75d99e39d7f0cabc0540fe37151dbade3dd378ca4860a68461a"
    orig=json.loads(info.read_bytes())
    for k,h in orig["sources"].items():assert digest(D/k)==h
    for p,rec in zip(roots,orig["tokenizers"],strict=True):
        assert p.name==rec["revision"] and digest(p/"tokenizer.json")==rec["sha256"]
    toks=[AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False) for p in roots]
    target=orig["families"][0]["matched"]
    used=set(x for f in range(12) for x in _layout(f)[0])
    bank=[]
    for block in range(50):
        for i,word in enumerate(_layout(OFFSET+block)[0]):
            if word in used or [list(profile(t,word)) for t in toks]!=target:continue
            used.add(word)
            bank.append([OFFSET+block,i])
            if len(bank)==384:break
        if len(bank)==384:break
    assert len(bank)==384
    rec=dict(scope="Four synthetic development families, all 96 names each. No held inputs or inference.",
             sources={k:digest(D/k) for k in ("fixture.py","balanced_bank.py","token_profile.py","token_profile.json")},
             encoding=target, positions=bank)
    out=D/"bank.json"
    raw=(json.dumps(rec,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    if out.exists():assert out.read_bytes()==raw
    else:
        with out.open("xb") as f:f.write(raw)
    print(digest(out),len(bank),block+1)

if __name__=="__main__":main()
