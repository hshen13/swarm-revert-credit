"""Adapt a fresh learning/install.py musique --full-arms tree to native MiniCPM5-2B."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from preflight import KEY, REV, SPECS, read, sha

HERE = Path(__file__).resolve().parent
ORIG_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
ORIG_INIT = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
GATE = f'results/adapter_a42/{KEY}/summary.json'
SWARM = "code/swarm/"
MODEL = dict(repo=SPECS["mini"][0],revision=REV,max_num_seqs=64,training_attention="sdpa")
DEFAULT_ARMS = ("S","F-CS","F-GS","F-GP","R0","RD","MATCH","SHUFFLE")


def once(s,old,new):
    if s.count(old)!=1: raise ValueError(f"Expected one occurrence, got {s.count(old)} of {old!r}")
    return s.replace(old,new)


def pin(s):
    assert "qwen35_9b" in s
    return once(s.replace("qwen35_9b",KEY),ORIG_REV,REV)


def train(s):
    s = pin(s)
    s = once(s,"len(named) == 256","len(named) == 588")
    s = once(s,'"'+ORIG_INIT+'"','read(ADAPTER_TEST)["initial"]["weights"]')
    s = once(s,'a19.qwen_serving_adapter(previous_path) if previous else None','previous_path')
    old = 'require(read(ADAPTER_TEST)["passed"], "Check adapter qualification")'
    new = '''gate = read(ADAPTER_TEST)
    proof = ROOT/"plan/mini46.json"
    require(gate["passed"] and gate["base"] == BASE == a24.QWEN and
            gate["revision"] == REVISION and gate["initial"]["parameters"] == 588 and
            gate["manifest_sha256"] == digest(proof) and
            gate["scores_sha256"] == digest(ADAPTER_TEST.with_name("scores.json")) and
            gate["on_vs_torch"]["mean"] <= .02 and gate["off_vs_on"]["mean"] > 0 and
            gate["slots"]["nonzero_modules"] >= 168, "Missing adapter qualification")
    for rel, expected in read(proof)["after"].items():
        require(digest(ROOT/rel)==expected, "Code or preflight drift: "+rel)'''
    return once(s,old,new)


def verifier(s):
    s = pin(s)
    s = once(s,'parameters=256,steps=8','parameters=588,steps=8')
    s = once(s,'"'+ORIG_INIT+'"',f'read(Path("{GATE}"))["initial"]["weights"]')
    s = once(s,"models--Qwen--Qwen3.5-9B","models--openbmb--MiniCPM5-2B")
    s = s.replace('local Qwen3.5-9B','local MiniCPM5-2B')
    s = once(s,'run_audit(report, PromptCheck(tokenizer))',f'''check(tokenizer is not None,"MiniCPM requires full tokenizer replay")
        gate = read(Path("{GATE}"))
        check(gate["base"]==BASE and gate["revision"]==REV and gate["passed"] and
              gate["on_vs_torch"]["mean"]<=.02 and gate["off_vs_on"]["mean"]>0 and
              gate["slots"]["nonzero_modules"]>=168 and gate["initial"]["parameters"]==588 and
              gate["manifest_sha256"]==file_sha(Path("plan/mini46.json")) and
              gate["scores_sha256"]==file_sha(Path("{GATE}").with_name("scores.json")), "MiniCPM adapter gate")
        for rel, expected in read(Path("plan/mini46.json"))["after"].items():
            check(file_sha(Path(rel))==expected, "MiniCPM file drift "+rel)
        run_audit(report, PromptCheck(tokenizer))''')
    for prefix in ('fields(stack, model_revision=REV,','fields(data["scorer_stack"], model_revision=REV,'):
        name = 'stack' if prefix.startswith('fields(stack,') else 'data["scorer_stack"]'
        s = once(s,prefix,f'check(not {name}.get("enforce_eager",False),"eager serving")\n    '+
                 prefix+' stop_token_ids=[1,130073], max_num_seqs=64, max_num_batched_tokens=16384,')
    return s.replace("eager_vllm","compiled_vllm")


def evaluation(s):
    s = pin(s)
    s = once(s,'    from swarm.ours_a42 import qwen_serving_adapter\n','')
    s = once(s,'export=qwen_serving_adapter(Path(temp))','export=Path(temp)')
    s = once(s,'type=int,default=8)','type=int,default=64)')
    return s.replace('Qwen3.5-9B','MiniCPM5-2B').replace('Qwen','MiniCPM')


def eval_audit(s,arms,seeds):
    s = pin(s)
    a = s.index("def exported(checkpoint):")
    b = s.index("@lru_cache",a)
    s = s[:a]+'''def exported(checkpoint):
    # A native Llama PEFT adapter needs no composite-model namespace change.
    from safetensors import safe_open
    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        check(len(f.keys())==588 and all(k.startswith("base_model.model.model.layers.")
              and ".language_model." not in k for k in f.keys()), "non-native PEFT tensors")
    return checkpoint_digest(checkpoint)


'''+s[b:]
    # Preserve default, direct and thinking reference prompts on the new model.
    s = once(s,'self.template = {}','''self.legacy["reference_settings"][BASE] = {"no_thinking_cap":512,"default_cap":1024}
        self.template = {}''')
    s = once(s,'reqs = Requests(*tokenizer_setup())',
             'reqs = Requests(*tokenizer_setup())\n    check(reqs.stops == [1,130073],"unexpected stops")')
    s = once(s,'expected 28 held runs','expected all registered held runs')
    s = once(s,'for i in (1, 2, 3)}',f'for i in {seeds!r}}}')
    s = once(s,'size = 8 if arm in SINGLE','size = 64 if arm in SINGLE')
    s = once(s,'dtype="bfloat16", stop_token_ids=reqs.stops,','dtype="bfloat16", max_num_seqs=64, max_num_batched_tokens=16384, stop_token_ids=reqs.stops,')
    s = once(s,'check(required.items() <= v.items()', 'check(not v.get("enforce_eager",False) and required.items() <= v.items()')
    return set_arms(s,arms)


def set_arms(s,arms):
    m = re.findall(r'^ARMS\s*=\s*.+$',s,re.M)
    assert len(m)==1
    return once(s,m[0],'ARMS = '+repr(arms))


def encode(value):
    return (json.dumps(value,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


def write_all(root,staged,before):
    # No edits through a hard link or source symlink. Write the manifest last.
    for rel,h in before.items():
        dest = root/rel
        assert dest.resolve()==dest and root in dest.parents
        if h is None:
            assert not dest.exists() and not dest.is_symlink(),dest
        else:
            assert dest.is_file() and sha(dest)==h, dest
    for rel,blob in staged.items():
        dest = root/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent,delete=False) as f:
            f.write(blob)
        os.replace(f.name,dest)
        assert dest.read_bytes()==blob


def build(root,source,cpu):
    assert root.resolve()==root and source.resolve()==source and root!=source
    assert (root/SWARM/"learning46.py").is_file()
    assert not (root/"plan/mini46.json").exists()
    assert not (root/"results/clean_train").exists() and not (root/"adapters/clean_train").exists()
    assert not (root/GATE).exists()
    inventory = {}
    for row in (root/"runtime.sha256").read_text().splitlines():
        h,rel = row.split("  ",1)
        path = root/rel
        assert rel not in inventory and path.resolve()==path and root in path.parents
        assert sha(path)==h,rel
        inventory[rel] = h
    assert "code/swarm/learning46.py" in inventory and "plan/clean/split_audit.json" in inventory
    report = read(cpu)
    assert report["passed"] and report["repo"]==MODEL["repo"] and report["revision"]==REV
    assert report["prompt_check"]["stops"]==[1,130073] and report["script"]==sha(HERE/"preflight.py")
    assert report["tests"][0]["tensors"]==28 and report["tests"][0]["grad_norm"]>0
    staged,before,parents = {},{},{}
    def add(rel,blob):
        path = root/rel
        before[rel] = sha(path) if path.is_file() else None
        staged[rel] = blob
        if rel.endswith(".py"):
            compile(blob,rel,"exec")
    def transform(rel,fn):
        p = root/rel
        if rel.startswith("eval/") and not p.is_file():
            p = source/rel
            parents[rel] = sha(p)
        add(rel,fn(p.read_text(encoding="utf8")).encode())
    models = read(root/"plan/models.json")
    assert KEY not in models and KEY not in read(root/"plan/a27_models.json")
    models[KEY] = MODEL
    add("plan/models.json",encode(models))
    add("plan/preflight46.json",cpu.read_bytes())
    transform(SWARM+"ours_a13.py",lambda s:once(s,'QWEN, GEMMA = stage_c.BASES',
              f'QWEN, GEMMA = "{KEY}", stage_c.BASES[1]  # Legacy alias used by A19, A22, A24 and A25.'))
    transform(SWARM+"clean_train.py",train)
    training = staged[SWARM+"clean_train.py"].decode()
    arms = tuple(ast.literal_eval(re.search(r'^ARMS\s*=\s*(.+)$',training,re.M)[1]))
    assert set(arms)==set(DEFAULT_ARMS) and len(arms)==len(DEFAULT_ARMS),arms
    seeds = tuple(ast.literal_eval(re.search(r'add_argument\("seed", type=int, choices=(\(.*?\))\)',training)[1]))
    assert seeds in ((1,2,3),(1,2,3,4,5))
    transform("train/verify_train.py",verifier)
    transform(SWARM+"alias_scoring.py",lambda s:s.replace("enforce_eager=True","enforce_eager=False")
               .replace("eager_vllm","compiled_vllm").replace("eager vLLM","compiled vLLM"))
    assert b"enforce_eager=True" not in staged[SWARM+"alias_scoring.py"]
    transform("eval/run_eval.py",evaluation)
    transform("eval/verify_runs.py",lambda s:eval_audit(s,arms,seeds))
    for name in ("clean_io.py","score_eval.py"):
        transform("eval/"+name,lambda s:s)
    # swarm.scoring imports the shared checker module even on QA-only runs.
    for f in (source/"code/fcg_runner").glob("*.py"):
        rel = "code/fcg_runner/"+f.name
        if (root/rel).is_file():
            assert sha(root/rel)==sha(f)
        parents[rel] = sha(f)
        add(rel,f.read_bytes())
    assert "code/fcg_runner/runner.py" in staged
    hashes = {p.relative_to(root).as_posix(): sha(p) for p in sorted((root/SWARM).glob("*.py"))}
    hashes.update({name:hashlib.sha256(raw).hexdigest() for name,raw in staged.items()})
    record = dict(schema=1,model=MODEL,arms=arms,seeds=seeds,before=before,after=hashes,eval_source=parents,
                  previous_receipt=sha(root/"runtime.sha256"),
                  scripts={n:sha(HERE/n) for n in ("adapt.py","preflight.py","qualify.py")})
    add("plan/mini46.json",encode(record))
    inventory.update(hashes)
    inventory["plan/mini46.json"] = hashlib.sha256(staged["plan/mini46.json"]).hexdigest()
    add("runtime.sha256","".join(f"{h}  {rel}\n" for rel,h in sorted(inventory.items())).encode())
    return before,staged


def main():
    if not __debug__: raise RuntimeError("Use standard unoptimized Python")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target",type=Path)
    parser.add_argument("--source",type=Path,default=Path("/workspace/arr_swarm/rounds/clean_qa_20261221"))
    parser.add_argument("--preflight",required=True,type=Path)
    args = parser.parse_args()
    root = args.target.absolute()
    before,staged = build(root,args.source.absolute(),args.preflight)
    write_all(root,staged,before)
    print(json.dumps(dict(root=str(root),model=MODEL,manifest=sha(root/"plan/mini46.json")),sort_keys=True))


if __name__=="__main__":
    main()
