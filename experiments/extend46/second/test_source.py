"""Local source tests. No real model, CUDA, labels, or experiment data."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
if sys.platform=="win32":
    import types
    sys.modules["resource"] = types.ModuleType("resource")
    sys.modules["fcntl"] = types.SimpleNamespace(LOCK_EX=0,flock=None)
    # Only imported by legacy non-QA analysis tools. No numerical operations in this test.
    import importlib.util
    if not importlib.util.find_spec("torch"):
        sys.modules["swarm.ours_v4_replay"] = types.SimpleNamespace(VALUE_OUT=Path("unused"))
    if not importlib.util.find_spec("sklearn"):
        for module,names in {"metrics":["roc_auc_score"], "linear_model":["LogisticRegression","Ridge"],
                "model_selection":["GroupKFold"], "pipeline":["make_pipeline"], "preprocessing":["StandardScaler"]}.items():
            sys.modules["sklearn."+module] = types.SimpleNamespace(**dict.fromkeys(names))
import adapt
import preflight as pf
import qualify

sys.path.insert(0,str(adapt.HERE.parent/"learning"))
import install


def make_case(src,manifest,base,n):
    original = {p.name:p.read_bytes() for p in (src/"code/swarm").glob("*.py")}
    original["verify_train.py"] = (src/"train/verify_train.py").read_bytes()
    mods = install.modify("musique",install.FULL,original,manifest.read_bytes(),n)
    files = {"code/swarm/"+k:v for k,v in original.items() if k!="verify_train.py"}
    files.update(mods)
    for name in ["plan/models.json","plan/a27_models.json","plan/train_v4pp.json","plan/smoke_v4pp.json"]:
        files[name] = (src/name).read_bytes()
    files["plan/clean/split_audit.json"] = manifest.read_bytes()
    for rubric in (src/"plan/rubrics").glob("*.json"):
        files[rubric.relative_to(src).as_posix()] = rubric.read_bytes()
    files["runtime.sha256"] = "".join(f"{install.digest(v)}  {k}\n" for k,v in sorted(files.items())).encode()
    for k,v in files.items():
        p = base/k
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(v)
    stub = base/"synthetic_cpu.json"
    stub.write_bytes(adapt.encode(dict(passed=True,repo=adapt.MODEL["repo"],revision=pf.REV,
                        prompt_check=dict(stops=[1,130073]),script=pf.sha(adapt.HERE/"preflight.py"),
                        tests=[dict(tensors=28,grad_norm=1)])))
    before,staged = adapt.build(base,src,stub)
    adapt.write_all(base,staged,before)
    for line in (base/"runtime.sha256").read_text().splitlines():
        h,rel = line.split("  ",1)
        assert pf.sha(base/rel)==h
    m = pf.read(base/"plan/mini46.json")
    assert len(m["seeds"])==n and tuple(m["arms"])==install.FULL
    for k in ("train/verify_train.py","code/swarm/clean_train.py","eval/verify_runs.py","eval/run_eval.py"):
        b = staged[k]
        assert b"qwen35_9b" not in b and pf.REV.encode() in b, k
        assert b"enforce_eager=True" not in b and b"qwen_serving_adapter" not in b
    assert b"compiled_vllm" in staged["train/verify_train.py"]
    assert b"compiled_vllm" in staged["code/swarm/alias_scoring.py"]
    assert b"results/adapter_a42/minicpm5_2b/summary.json" in staged["train/verify_train.py"]
    print("Transformed training + audits + evaluation",n,"seeds",len(m["arms"]),"arms")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("split_audit",type=Path)
    args=p.parse_args()
    with TemporaryDirectory(dir=adapt.HERE) as tmp:
        for n in (5,3):
            base = Path(tmp)/str(n)
            make_case(args.source.resolve(),args.split_audit,base,n)
        pf.load_runtime(base)
        from swarm import runtime, clean_train as ct, ours_a25_train
        assert ct.BASE==ct.a19.QWEN==ct.a24.QWEN==ours_a25_train.QWEN==pf.KEY
        assert runtime.MODEL_CATALOG[pf.KEY]==adapt.MODEL
        assert runtime.snapshot(pf.KEY)==pf.DEFAULT
        assert ct.a25.__name__=="swarm.learning46" and ct.ARMS==install.FULL
        assert len(qualify.slate())==64
        assert len(set(q.text for q in qualify.slate()))==64
        print("Runtime import, key routing and 64 synthetic requests passed")


if __name__=="__main__":
    main()
