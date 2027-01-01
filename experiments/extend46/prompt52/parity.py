"""CPU parity for scripted A13 on each actual development runtime. No grading inputs or model."""
from dataclasses import asdict
from hashlib import sha256
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json,os,re,sys,zlib

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"relay52"))
from execute import execute
from policy import Scripted
from branches import digest

def h(p):return sha256(p.read_bytes()).hexdigest()
CODEBOOK=dict(qwen=("c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                     "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
              mini=("42433e90dad95123ab87729fd7011e7110629556",
                     "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81"))
COMMIT="aa4ea281680d3e5be587384f3ddec9302f3838e0b0423bf717a7815b163a9ed8"

class Measure(Scripted):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.lengths=defaultdict(Counter)
        self.text={}
        self.submissions=[]
        self.need=Counter()
        self.total=0

    def generate(self,requests):
        normalized=[]
        for r in requests:
            assert r.problem not in r.text and r.input_ids is None and r.system and not r.thinking
            assert not re.search(r"\b(primary|backup|mediator|terminal|exclusive|misleading|"
                                 r"drop_both|drop_primary|same_title|distinct_titles)\b",r.text,re.I)
            word=r.action.split(":")
            role=word[2]
            cap={"answerer":16,"reader":32}[role]
            assert r.cap==cap*(2 if self.mode=="mini" else 1)
            assert r.adapter==(role=="reader")
            normalized.append({**asdict(r),"cap":cap})
            key=(r.system,r.text)
            self.need[("wave"+word[1]+"_"+role,key)]+=1
        self.submissions.append(digest(normalized))
        return super().generate(requests)

    def profile(self,tokenizer):
        from swarm.runtime import prompt_ids
        inputs=[]
        for (role,key),count in self.need.items():
            if key not in self.text:
                ids=list(prompt_ids(tokenizer,key[1],False,system=key[0]))
                assert 0<len(ids) and len(ids)+64<=40960
                self.text[key]=len(ids)
                inputs.append(digest([key,ids]))
            length=self.text[key]
            self.lengths[role][length]+=count
            self.total+=count*length
        return dict(distinct=len(inputs),prompt_ids_digest=digest(sorted(inputs)),total_tokens=self.total,
                    lengths={k:dict(sorted(v.items())) for k,v in self.lengths.items()})

def main(mode,dest):
    if not __debug__:raise RuntimeError("normal Python required")
    if mode=="reference":
        sys.path.insert(0,str(D.parent/"relay51"))
        from test_fixture import frozen,ROOT
        api=frozen(ROOT)
    else:
        assert mode in CODEBOOK and os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["HF_HUB_OFFLINE"]=="1"
        from swarm.tasks import TaskInput
        from swarm.ours_a13_relay import run_batch
        from swarm.runtime import snapshot
        from swarm.ours_a13 import QWEN
        from transformers import AutoTokenizer
        api=SimpleNamespace(TaskInput=TaskInput,run_batch=run_batch)
        rev,expected=CODEBOOK[mode]
        p=(Path(snapshot(QWEN)) if mode=="qwen" else
           Path("/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots")/rev)
        assert p.name==rev and h(p/"tokenizer.json")==expected
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
    assert h(D/"visible.z")=="34d22593fc9d94a7d92978418d4167a647bae02b27f4964102e2d262559c73cd"
    assert h(D/"policy.py")=="b4dcf9c63802819d540cd28aaa4b1210ae410dba70adaa6c63876747c4bc24fe"
    assert h(D.parent/"relay52/execute.py")=="2afe9b8b257f47783028d51a2fc975c9eddea9df3107ff19686a8b783b3b63f7"
    assert h(D.parent/"relay52/branches.py")=="73279f77b94ab9f6f2c61ee934f4b2300e9ae657ac4c9962970c0fe8d1487093"
    monitor=Measure(mode)
    with TemporaryDirectory(prefix="prompt52-") as t:
        public=Path(t)/"views"
        public.mkdir()
        files=json.loads(zlib.decompress((D/"visible.z").read_bytes()))
        assert set(files)=={"input.json","views.json","routing.json"}
        for k,v in files.items():(public/k).write_bytes(v.encode())
        seal=execute(api,monitor,public,Path(t)/"outputs",COMMIT)
    rec=dict(scope="scripted development, CPU only",mode=mode,source=h(Path(__file__)),seal=seal,
             calls=sum(monitor.need.values()),submissions=len(monitor.submissions),
             requests_normalizing_cap=digest(monitor.submissions))
    if mode=="reference":
        assert seal=="c3aaf64b7dfe8e0df5d87a4284898a36cda4c079503068ccd62c26e9a9b91156"
    else:
        ref=json.loads((D/"reference.json").read_bytes())
        rec["matched"]={k:rec[k]==ref[k] for k in ("source","calls","submissions","requests_normalizing_cap")}
        rec["revision"]=p.name
        rec.update(monitor.profile(tok))
    buf=(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if dest.exists():assert dest.read_bytes()==buf
    else:
        with dest.open("xb") as f:f.write(buf)
    print(mode,h(dest),{k:v for k,v in rec.items() if k not in ("lengths","scope","source","revision")})
    if mode!="reference":
        assert all(rec["matched"].values())
        if mode=="qwen":assert seal==ref["seal"]

if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]))
