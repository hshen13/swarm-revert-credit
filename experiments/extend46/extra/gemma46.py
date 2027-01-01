"""Offline, frozen Gemma answerer for the four-team MuSiQue replay.

Run under the historical relay's environment, from its directory. Only "gpu"
touches a GPU. Only "score" opens evaluation labels. Never export batches.
"""
from dataclasses import asdict
from pathlib import Path
from importlib.metadata import version
import argparse
import os
import shutil
import sys

D = Path(__file__).resolve().parent
SIB = D.parent / "replay"
OUT = D / "out"
PLAN, STACK, GEN, SEAL, MET, RECEIPT = (
    OUT / (name+".json") for name in ("plan","stack","generated","sealed","metrics","receipt")
)
WEIGHTS = OUT / "weights.json"
KEY = "gemma4_31b"
REPO = "google/gemma-4-31B-it"
REV = "842da3794eaa0b77d5f08bae87a17459d91ff475"
CLUSTER_SHA = "10c075662e200426e36036a3090c397b5484aa7bb2361d712096ed7146c7fc53"
N, B, CAP, CONTEXT, SEED = 300, 32, 16, 8192, 20261126
EOS = [1,106,50]
ARMS = ("F-GS","F-CS","S","Posted")
SETTINGS = (("full",0),("empty",0)) + tuple(
    (rule,k) for rule in ("first","recent","random","bm25") for k in (1,2,4,8)
)
OPTIONS = dict(prefix_cache=True, max_context=CONTEXT, max_num_seqs=32, memory=.92,
               enable_lora=False, text_stops=True, async_scheduling=False, enforce_eager=False)
PROMPT = ("<bos><|turn>system\nUse evidence.<turn|>\n<|turn>user\nSynthetic question."
          "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
META = ("config.json","generation_config.json","model.safetensors.index.json",
        "chat_template.jinja","tokenizer.json","tokenizer_config.json","processor_config.json")

sys.path[:0] = [str(SIB), str(Path.cwd())]
from relay import readout as r
from clean_io import commit, digest, lines, read, sha
from swarm.runtime import MODEL_CATALOG, SEED as BASE_SEED, snapshot, prompt_ids
from inventory46 import base_inventory


def guard():
    for folder in (D.parent, D, SIB):
        assert not (folder/"STOP").exists(), "stop requested"
    assert shutil.disk_usage(D).free > 40400000000, "persistent disk reserve exhausted"
    assert OUT.is_dir() and shutil.disk_usage(OUT).free > 2**30, "output reserve exhausted"


def model_receipt(phase):
    folder = snapshot(KEY)
    assert MODEL_CATALOG[KEY]["repo"] == REPO and MODEL_CATALOG[KEY]["revision"] == REV
    assert folder.name == REV and BASE_SEED == SEED
    config_eos = read(folder/"generation_config.json")["eos_token_id"]
    if not isinstance(config_eos,list): config_eos = [config_eos]
    assert set(config_eos).issubset(EOS)
    names = sorted(set(read(folder/"model.safetensors.index.json")["weight_map"].values()))
    assert names == sorted(p.name for p in folder.glob("*.safetensors"))
    assert sorted((folder/name).stat().st_size for name in names) == [12761549884,49784788364]
    previous = read(WEIGHTS) if WEIGHTS.is_file() else {}
    if phase != "check":
        assert previous, "run CPU check before generation"
    receipts = {}
    for name in list(META) + names:
        path = folder/name
        s = path.stat()
        key = dict(bytes=s.st_size, last_write_ns=s.st_mtime_ns)
        if name not in names or phase == "check":
            checksum = sha(path)
            if name in names:
                blob = path.resolve().name
                if len(blob) == 64 and all(c in "0123456789abcdef" for c in blob):
                    assert blob == checksum, "mismatched cached weight blob"
                print("verified shard",name,checksum,flush=True)
        else:
            checksum = previous[name]["sha256"]
        assert path.stat().st_size == s.st_size and path.stat().st_mtime_ns == s.st_mtime_ns
        receipts[name] = dict(**key,sha256=checksum)
    assert {receipts[name]["sha256"] for name in names} == {
        "eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa",
        "018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10"}
    if previous:
        assert previous == receipts, "snapshot changed after preflight"
    else:
        commit(WEIGHTS,receipts)
    return {name:v["sha256"] for name,v in receipts.items()}


def tokenizer():
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(snapshot(KEY),local_files_only=True,trust_remote_code=False)
    assert t.pad_token_id == 0 and t.bos_token_id == 2
    cfg = read(snapshot(KEY)/"generation_config.json")["eos_token_id"]
    ids = cfg if isinstance(cfg,list) else [cfg]
    assert list(dict.fromkeys(ids+[t.eos_token_id])) == EOS
    return t


def probe(t):
    ids = list(prompt_ids(t,"Synthetic question.",False,system="Use evidence."))
    assert t.decode(ids,skip_special_tokens=False) == PROMPT
    return digest(ids)


def validate_inventory(items, slots, bank):
    assert len(items) == len({q.id for q in items}) == N and len(slots) == 64800
    assert len(bank) == len({key for m,key,idx in slots}) and set(bank) == {key for m,key,idx in slots}
    teams, sizes, empties, seeds = {}, {}, {}, {}
    for meta,key,idx in slots:
        assert set(meta) == {"item","seed","arm","rule","k","cards","available"}
        i,s,a,rule,k,vis,n = (meta[t] for t in ("item","seed","arm","rule","k","cards","available"))
        assert 0 <= i < N and s in (1,2,3) and a in ARMS and (rule,k) in SETTINGS
        assert bank[key].problem == items[i].id and seeds.setdefault(i,bank[key].seed) == bank[key].seed
        assert len(idx) == vis <= n and list(idx) == sorted(set(idx))
        assert all(0 <= j < n for j in idx)
        assert sizes.setdefault((i,s,a),n) == n
        cell = teams.setdefault((i,s,rule,k),{})
        assert a not in cell
        cell[a] = vis
        if rule == "empty":
            assert empties.setdefault(i,key) == key
    assert len(teams) == 3*N*len(SETTINGS) and len(empties) == N
    for (i,s,rule,k),counts in teams.items():
        assert set(counts) == set(ARMS)
        match = min([k]+[sizes[i,s,a] for a in ARMS])
        for a, count in counts.items():
            assert count == (sizes[i,s,a] if rule == "full" else match)
    for key, req in bank.items():
        assert digest(asdict(req)) == key
        assert req.temperature == .7 and not req.adapter and not req.thinking and req.cap == CAP
        assert req.action == "wave:2:answerer" and req.min_tokens == 0 and req.stop_text is None
        assert req.input_ids is None and req.force_first_token is None and req.card_token_limit is None
        assert req.thinking_token_limit is None and req.visible_token_limit is None


def prepare(phase):
    guard()
    weights = model_receipt(phase)
    items, _, _, _, _, slots, bank = base_inventory()
    validate_inventory(items,slots,bank)
    keys = sorted(bank)
    clusters = read(SIB/"clusters.json")
    assert sha(SIB/"clusters.json") == CLUSTER_SHA and len(clusters) == N and len(set(clusters)) == 164
    modules = [Path(__file__),SIB/"inventory46.py",SIB/"select46.py",Path.cwd()/"relay/readout.py",
               Path.cwd()/"eval/clean_io.py",Path.cwd()/"eval/run_eval.py",Path.cwd()/"eval/verify_runs.py"]
    modules += [Path.cwd()/"code/swarm"/(n+".py") for n in ("runtime","engine","ordered_batch_v2","smoke")]
    plan = dict(repo=REPO, revision=REV, snapshot=weights, options=OPTIONS, batch=B, seed=SEED,
                stops=EOS, temperature=.7, cap=CAP, thinking=False, arms=list(ARMS),
                versions={x:version(x) for x in ("torch","transformers","vllm")},
                clusters=CLUSTER_SHA, input_sha=r.INPUT_SHA,
                scripts={f.name:sha(f) for f in modules}, n_items=N, rows=len(slots), distinct=len(keys),
                base_slots=digest(slots),base_schedule=digest(keys))
    if (SIB/"out/plan.json").is_file():
        other = read(SIB/"out/plan.json")
        assert all(other[k] == plan[k] for k in ("base_slots","base_schedule"))
    if phase == "check":
        t = tokenizer()
        lengths, hashes = [], []
        for key in keys:
            req = bank[key]
            ids = list(prompt_ids(t,req.text,False,system=req.system))
            lengths.append(len(ids))
            hashes.append(digest(ids))
        assert min(lengths) > 0 and max(lengths)+CAP <= CONTEXT, "context check failed"
        plan.update(template=probe(t),longest=max(lengths),prompt_tokens=sum(lengths),prompts=digest(hashes))
        commit(PLAN,plan)
        print("checked",len(slots),len(keys),plan["base_slots"],plan["base_schedule"],
              plan["longest"],plan["prompt_tokens"],flush=True)
    else:
        old = read(PLAN)
        assert {k:v for k,v in old.items() if k not in ("template","longest","prompt_tokens","prompts")} == plan
        plan = old
    return plan,slots,bank,keys


def blocks(plan,bank,keys):
    pid = digest(plan)
    for start in range(0,len(keys),B):
        index = start//B+1
        part = keys[start:start+B]
        block = index,"mixed","base",start,[bank[k] for k in part]
        yield OUT/"batches"/f"{index:05d}.json",pid,block,part


def audit(plan,bank,keys,tok=None):
    hashes,by_key = [],{}
    for path,pid,block,part in blocks(plan,bank,keys):
        entries = r.validate(read(path),pid,block,tok,EOS)
        by_key.update(zip(part,entries,strict=True))
        hashes.append(sha(path))
    assert len(list((OUT/"batches").glob("*.json"))) == len(hashes) and len(by_key) == len(keys)
    assert digest([by_key[h]["prompt_sha256"] for h in keys]) == plan["prompts"]
    assert sum(row["prompt_tokens"] for row in by_key.values()) == plan["prompt_tokens"]
    return dict(plan=digest(plan),stack=sha(STACK),batches=digest(hashes),count=len(keys)),by_key


def check_stack(stack,plan):
    expected = dict(model_revision=REV,tokenizer_revision=REV,stop_token_ids=EOS,seed=SEED,
                    dtype="bfloat16",enable_lora=False,enable_prefix_caching=True,
                    max_model_len=CONTEXT,batch_invariant=False,async_scheduling=False,
                    max_num_seqs=32,max_num_batched_tokens=16384,
                    trust_remote_code=False,generation_config="vllm",gpu_memory_utilization=OPTIONS["memory"],
                    **plan["versions"])
    assert not stack["stack"].get("enforce_eager", False)
    assert {k:stack["stack"][k] for k in expected} == expected and stack["template"] == plan["template"]


def generate(plan,bank,keys):
    from swarm.smoke import qualified_engine
    assert not (SEAL.exists() or MET.exists() or RECEIPT.exists())
    if GEN.exists():
        assert read(GEN) == audit(plan,bank,keys)[0]
        return
    engine = qualified_engine(KEY,**OPTIONS)
    try:
        assert engine.lora is None and list(engine.stops) == EOS
        assert not engine.llm.llm_engine.vllm_config.model_config.enforce_eager
        info = dict(stack=engine.stack,template=probe(engine.tokenizer))
        check_stack(info,plan)
        commit(STACK,info)
        for path,pid,block,part in blocks(plan,bank,keys):
            guard()
            assert engine.lora is None and not SEAL.exists()
            n,name,head,start,reqs = block
            if not path.exists():
                calls = engine.generate(reqs)
                rows = [r.record(q,c) for q,c in zip(reqs,calls,strict=True)]
                blob = dict(plan_id=pid,index=n,cell=name,head=head,start=start,rows=rows,
                            sha256=digest(rows),adapter_id=0,export_sha256=None)
                r.validate(blob,pid,block)
                commit(path,blob)
            else:
                r.validate(read(path),pid,block)
            if n == 1 or n%50 == 0 or start+len(part) == len(keys):
                print("saved",start+len(part),"/",len(keys),flush=True)
    finally:
        engine.close()
    commit(GEN,audit(plan,bank,keys)[0])


def sealed(plan):
    return dict(generated=sha(GEN),verified=plan["distinct"],slots=plan["rows"],
                base_slots=plan["base_slots"],base_schedule=plan["base_schedule"],
                labels_opened=False)


def seal(plan,bank,keys):
    assert SEAL.exists() or not (MET.exists() or RECEIPT.exists())
    t = tokenizer()
    assert probe(t) == plan["template"]
    check_stack(read(STACK),plan)
    assert read(GEN) == audit(plan,bank,keys,t)[0]
    commit(SEAL,sealed(plan))
    print("sealed",sha(SEAL),flush=True)


def score(plan,slots,bank,keys):
    assert read(SEAL) == sealed(plan)
    check_stack(read(STACK),plan)
    manifest,lookup = audit(plan,bank,keys)
    assert read(GEN) == manifest
    labels = r.OLD/"plan/clean/held.labels.jsonl"
    assert sha(labels) == r.LABEL_SHA
    gs = list(lines(labels))
    assert len(gs) == N and [g["id"] for g in gs] == read(r.SPLIT)["held"]
    rows,grades = [],{}
    for m,key,_ in slots:
        g = gs[m["item"]]
        assert lookup[key]["problem"] == g["id"]
        if key not in grades:
            grades[key] = r.grade(lookup[key],g)
        rows.append(dict(m,**grades[key]))
    assert len(grades) == len(keys) and sha(labels) == r.LABEL_SHA
    assert read(SEAL) == sealed(plan) and audit(plan,bank,keys)[0] == manifest
    commit(MET,dict(rows=rows,clusters=read(SIB/"clusters.json")))
    commit(RECEIPT,dict(seal=sha(SEAL),metrics=sha(MET),plan=sha(PLAN),n=len(rows),
                        distinct=len(keys),prompt_total=plan["prompt_tokens"],
                        completion_total=sum(v["completion_tokens"] for v in lookup.values()),
                        distinct_cut=sum(v["finish"]=="length" for v in lookup.values()),
                        distinct_parsed=sum(v["parsable"] for v in grades.values())))
    print("scored",len(rows),sha(MET),flush=True)


def main():
    import fcntl
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("phase",choices=["check","gpu","seal","score"])
    phase = args.parse_args().phase
    if not __debug__:
        raise RuntimeError("requires enabled assertions")
    assert os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    if phase != "gpu":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    guard()
    with (OUT/"owner.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan,slots,bank,keys = prepare(phase)
        if phase == "gpu": generate(plan,bank,keys)
        if phase == "seal": seal(plan,bank,keys)
        if phase == "score": score(plan,slots,bank,keys)


if __name__ == "__main__":
    main()
