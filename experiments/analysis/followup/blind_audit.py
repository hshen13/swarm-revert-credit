"""Read-only pre-score audit. Emit counts and file fingerprints, never answers.

Run in the clean experiment root. Does not open held labels, compare outcomes
or recompute scores. A concurrent in-progress arm may add batches after the
snapshot. Require --complete as a final gate immediately before scoring.
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
from clean_io import check, digest, read, sha, batch_path, verify_batch, checkpoint_digest

SPLIT = "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODES = {f"{m}-{cap}":(m,cap) for m in ("direct","default","thinking")
         for cap in (512 if m=="direct" else 1024,4096,8192)}
TRAINED = {f"{a}-s{n}" for a in ("S","F-CS","F-GS","BL-SHARP","BL-CCPO","BL-LEAD-8") for n in (1,2,3)}
ALL = TRAINED | set(MODES) | {"base"}
MODULES = ("engine","ours_a13_relay","ours_v3","ours_v4","episodes","tasks","scoring","runtime",
           "ours_a12","ours_a42")
FORBIDDEN = {"gold","answers","aliases","answer_aliases","supporting","supporting_facts",
             "is_supporting","reference","gold_answer","em","f1"}


def label_free(x):
    if isinstance(x,dict):
        check(not FORBIDDEN.intersection(x),"label field in unscored data")
        for child in x.values():
            label_free(child)
    elif isinstance(x,list):
        for child in x:
            label_free(child)


def validate_arm(folder, ids, inputs_sha, code, invariant):
    arm = folder.name
    p = read(folder/"plan.json")
    mode,cap = MODES.get(arm,("swarm",None))
    size = 1 if mode=="swarm" else 8
    adapter = None
    if arm in TRAINED:
        adapter = checkpoint_digest(Path("adapters/clean_train")/arm/"update_8")
        s = read(Path("results/clean_train")/arm/"update_8/summary.json")
        check(s["step"]==8 and s["after"]["steps"]==64 and s["checkpoint"]==adapter,
              "uncommitted or wrong adapter")
    expect = dict(version=1,role="held",model="qwen35_9b",revision=REV,arm=arm,ids=ids,
                  split_sha256=SPLIT,inputs_sha256=inputs_sha,adapter=adapter,mode=mode,
                  cap=cap,batch_size=size,thinking=mode=="thinking",source_sha256=code,
                  driver_sha256=sha("eval/run_eval.py"),io_sha256=sha("eval/clean_io.py"))
    check(expect.items()<=p.items(),"plan, checkpoint or code mismatch "+arm)
    label_free(p)
    end = folder/"generated.json"
    complete = end.is_file()
    paths = sorted((folder/"batches").glob("*.json"))
    expected = [batch_path(folder,i+1) for i in range((len(ids)+size-1)//size)]
    check(paths==(expected if complete else expected[:len(paths)]),"unexpected batch order "+arm)
    st = folder/"stack.json"
    stack_hash = None
    if st.is_file():
        stack_hash = sha(st)
        cfg = read(st)["stack"]
        expected_cfg = dict(framework="vllm",model_revision=REV,tokenizer_revision=REV,
                            dtype="bfloat16",seed=20261126,batch_invariant=invariant,
                  shrink_split_k=1, submission="pause_enqueue_resume",
           shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
           batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876",
                            async_scheduling=False,enable_prefix_caching=True,enable_lora=True,
                            max_model_len=40960,logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
        check(expected_cfg.items()<=cfg.items(),"inference settings mismatch "+arm)
    check(not paths or stack_hash,"predictions without stack")
    plan_id = digest(p)
    fingerprints = []
    n = 0
    for i,path in enumerate(paths):
        block = read(path)
        label_free(block)
        rows = verify_batch(block,plan_id,ids[i*size:(i+1)*size])
        n += len(rows)
        fingerprints.append(sha(path))
    if complete:
        manifest = read(end)
        label_free(manifest)
        check(dict(plan_id=plan_id,n=len(ids),arm=arm,stack_sha256=stack_hash,
                   batch_sha256=fingerprints).items()<=manifest.items(),"bad final manifest "+arm)
    return dict(complete=complete,rows=n,stack=stack_hash,batches_sha256=digest(fingerprints),
                plan_sha256=sha(folder/"plan.json"),manifest_sha256=sha(end) if complete else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--complete",action="store_true")
    ap.add_argument("--batch-invariant",type=int,choices=[0,1],required=True)
    args = ap.parse_args()
    p = Path("plan/clean/split.json")
    check(sha(p)==SPLIT,"split changed")
    split = read(p)
    ids = split["held"]
    check(len(ids)==len(set(ids))==300 and not set(ids)&set(split["train"]+split["dev"]),"invalid held IDs")
    src = p.with_name("held.inputs.jsonl")
    inputs_sha = sha(src)
    check(inputs_sha==read(p.with_name("split_audit.json"))["files_sha256"][src.name],"visible input changed")
    visible = [json.loads(l) for l in src.read_bytes().splitlines()]
    check([r["id"] for r in visible]==ids and all(set(r)=={"id","question","evidence"} for r in visible),
          "unexpected visible fields or order")
    code = {name:sha(Path("code/swarm")/(name+".py")) for name in MODULES}
    root = Path("results/eval")
    if any(root.glob("*/scores.json")) or Path("results/observations.json").exists():
        check(args.complete and Path("results/blind_receipt.json").exists(),"missing pre-score receipt")
    runs = {}
    for folder in sorted(root.iterdir()):
        check(folder.name in ALL and folder.is_dir() and not folder.is_symlink(),"unexpected arm")
        if (folder/"plan.json").is_file():
            runs[folder.name] = validate_arm(folder, ids, inputs_sha, code, bool(args.batch_invariant))
        else:
            check(not (folder/"generated.json").exists() and not any((folder/"batches").glob("*.json")),
                  "missing plan")
    stacks = {d["stack"] for d in runs.values() if d["stack"]}
    check(len(stacks)<=1,"mixed inference settings or tokenizer templates")
    if args.complete:
        check(set(runs)==ALL and all(d["complete"] for d in runs.values()),"incomplete predictions")
    print(json.dumps(dict(verified_rows=sum(x["rows"] for x in runs.values()),
                          complete_arms=sum(x["complete"] for x in runs.values()),
                          held_labels_opened=False,script_sha256=sha(__file__),runs=runs),sort_keys=True))


if __name__=="__main__":
    main()
