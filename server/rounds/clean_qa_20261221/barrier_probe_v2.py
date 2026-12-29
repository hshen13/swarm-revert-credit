"""Training-only A/A test of rollout stability, reusing a verified replica adapter.

Runs two passes under the same engine for each step and compares two fresh
processes. No held records, eval files, model selection or reward comparisons.
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path
import compare_restart as audit
from swarm import clean_train as c

HERE = Path("results/diag_03")
TRAIN = Path("results/clean_train/S-s1")
STEP1_HASH = "8d7669847e76f0cd132ab78cd894ba9f4e2f412e7e24748448f20ca8ec7999e1"
FIELDS = ("prompt_ids","completion_ids","sample_logprobs","text","finish","seed",
          "cached_prompt_tokens","preemptions")
N = 4


def compare(left, right):
    a, b = audit.calls(left), audit.calls(right)
    common = a.keys() & b.keys()
    same = [k for k in common if a[k]["prompt_ids"] == b[k]["prompt_ids"] and
            a[k]["seed"] == b[k]["seed"]]
    def changed(keys):
        return {f:sum(a[k][f] != b[k][f] for k in keys) for f in FIELDS}
    return dict(common=len(common), unmatched=len(a.keys() ^ b.keys()),
                differences=changed(common), matched_inputs=len(same),
                differences_given_input=changed(same))


def compact(rows):
    out = {}
    for k, m in audit.calls(rows).items():
        out[json.dumps(k)] = {f:c.fingerprint(m[f]) for f in FIELDS}
    return out


def summary(saved, current):
    keys = saved.keys() & current.keys()
    c.require(keys, "No shared calls")
    return dict(common=len(keys), unmatched=len(saved.keys() ^ current.keys()),
                differences={f:sum(saved[k][f]!=current[k][f] for k in keys) for f in FIELDS})


def source():
    p = TRAIN/"update_1/summary.json"
    c.require(c.digest(p)==STEP1_HASH, "Wrong reference update")
    _, items = c.inputs("S",1,Path("plan/clean/split.json"))
    checkpoint = audit.read(p)["checkpoint"]
    originals = {}
    for step in [1,2]:
        path = Path("results/clean_train/S-s1") / f"update_{step}/rollout.json"
        left = audit.read(path)
        right = audit.read(Path("restart")/path)
        c.require(left["inference_stack"]==right["inference_stack"],"original stack drift")
        rows = left["rows"]
        part = {key:items[key] for key in c.stepslice(list(items),step)[:N]}
        subset = rows[:N*c.GROUP]
        c.verify_rows(subset,part,step,0)
        originals[step] = (part, subset, dict(
            paired=compare(rows,right["rows"]),
            subset=compare(subset,right["rows"][:N*c.GROUP]),
            original_batch_invariant=left["inference_stack"]["batch_invariant"]))
    return checkpoint, originals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inspect","barrier"])
    ap.add_argument("rep", type=int, choices=[1,2],nargs="?",default=1)
    args = ap.parse_args()
    checkpoint, originals = source()
    if args.mode == "inspect":
        print(json.dumps({s:v[2] for s,v in originals.items()}))
        return
    flag = False
    import torch
    gpu = torch.cuda.get_device_name(0).replace(" ","_").replace("-","_")
    path = Path(os.environ["VLLM_TUNED_CONFIG_FOLDER"]) / f"{gpu}_SHRINK.json"
    c.require(path.is_file(), f"Cannot locate shrink profile for {gpu}")
    from vllm.lora.ops.triton_ops.utils import get_lora_op_configs
    for slices in [1,2,3,4]:
        for batch in [1,64,127,128,2048]:
            cfg = get_lora_op_configs("shrink",1,batch,4096,16,slices)
            c.require(cfg["split_k"] == 1 and cfg["block_k"] == (256 if batch<128 else 32), "Bad tuning profile")
    c.require(os.environ.get("VLLM_BATCH_INVARIANT")==str(int(flag)),"Wrong vLLM diagnostic mode")
    target = HERE / f"{args.mode}_{args.rep}.json"
    c.require(not target.exists(),"Refusing to overwrite test")
    evidence = dict(mode=args.mode,rep=args.rep,questions_per_step=N,steps={},profile_sha256=c.digest(path),
                    engine_mp=os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING"),gdn=os.getenv("VLLM_GDN_DECODE_KERNEL"))
    with tempfile.TemporaryDirectory(prefix="aa03_") as tmp:
        root = Path(tmp)
        for name in ["adapter_config.json","adapter_model.safetensors"]:
            src = HERE/"update_1"/name
            c.require(c.digest(src)==checkpoint[name],"Replica differs from original step 1")
            shutil.copyfile(src, root/name)
        evidence["adapter_sha256"] = c.digest(root/"adapter_model.safetensors")
        export = c.a19.qwen_serving_adapter(root)
        opts = {}
        engine = c.a19.resident_engine(c.BASE,training=True,async_scheduling=False,
                                       logits_processors=[c.a19.PROCESSOR], **opts)
        try:
            from ordered_batch_v2 import submit
            from functools import partial
            engine.llm.generate = partial(submit, engine.llm)
            evidence["barrier_sha256"] = c.digest(Path("ordered_batch_v2.py"))
            evidence["stack"] = engine.stack
            c.require(engine.stack["batch_invariant"]==flag,"Stack disagrees with request")
            for step,(items,origin,old) in originals.items():
                if step==2:
                    c.a19.select_adapter(engine,export,1)
                passes=[]
                for i in [1,2]:
                    c.require(engine.reset_cache(),"Cache reset failed")
                    rollout=c.collect(engine,items,root/f"s{step}p{i}",step,0)
                    passes.append(rollout["rows"])
                traces = compact(passes[0])
                result = dict(original_drift=old, warm_repeat=compare(*passes),
                              against_original=compare(origin,passes[0]))
                if args.rep==2:
                    first = audit.read(HERE/f"{args.mode}_1.json")
                    c.require(first["stack"]==engine.stack and first["adapter_sha256"]==evidence["adapter_sha256"],
                              "Cannot compare different inference stacks")
                    result["cold_repeat"] = summary(first["steps"][str(step)]["trace"],traces)
                print("STEP",step,json.dumps(result),flush=True)
                evidence["steps"][str(step)] = {**result,"trace":traces}
        finally:
            engine.close()
    c.write_json(target,evidence)


if __name__=="__main__":
    c.guarded(main)
