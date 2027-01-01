"""Offline binding for relay53's base policy or a fit50 reader with a frozen answerer.

Only model files, Python sources, software manifests and accepted receipts are read.
Check before and after the live run. Pin the resulting record with the archive.
These checks identify files and routing. They do not prove numerical activation.
"""
import ast
from functools import lru_cache
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import struct

HUB = Path("/workspace/.hf_home/hub")
MODELS = {
    "qwen": ("qwen35_9b","Qwen/Qwen3.5-9B","c202236235762e1c871ad0ccb60c8ee5ba337b9a",[248044,248046]),
    "mini": ("minicpm5_2b","openbmb/MiniCPM5-2B","42433e90dad95123ab87729fd7011e7110629556",[1,130073]),
}
# fit50/locked.sha256 and the successful MiniCPM native tokenizer precheck.
RUNTIMES = {
    ("qwen","wiki"): "b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6",
    ("qwen","musique"): "8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9",
    ("qwen","hotpot"): "667b2179f8e089cc95d503b9d7f22a6528eb5efbe632a8545f2223460fa2e0c7",
    ("mini","musique"): "287aa29bb8dcfa84b2295c7e4a521a3e3b66d4f5e1d8e08ac7b1972a9fa04c6b",
}
RECEIPTS = {
    ("wiki","F-CS-s1"): "2e23c73c567f268dc3c7875e3ed0d0ca79488c6a26005a1e167ec68cde365460",
    ("wiki","S-s1"): "992249e8675595a5d9e9abee31f5fbd62fe48c846dea3d6b6a5bee0f224ce11d",
    ("wiki","R0-s1"): "9dcac64723329f0972f96292b9ee484a58ababfc7fdd8977131061a3727b5282",
    ("wiki","RD-s1"): "8019f3d7ce467add676a5c6cf15feebacfa8caaa1ed7300ca017effe5ce5b7d1",
}
INIT = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
A42 = "165c1eecc75426b387af8cf2e194fa8012e21150d8aed10ec4309bea3a53fac4"
CONFIG, WEIGHT = "adapter_config.json","adapter_model.safetensors"
# Derived from the archived Qwen model manifest and MiniCPM CPU preflight.
FILES = {
    "qwen": {
        "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
        "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
        "model.safetensors-00001-of-00004.safetensors": "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
        "model.safetensors-00002-of-00004.safetensors": "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
        "model.safetensors-00003-of-00004.safetensors": "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
        "model.safetensors-00004-of-00004.safetensors": "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
        "model.safetensors.index.json": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
        "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
        "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
        "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"
    },
    "mini": {
        "chat_template.jinja": "bc1f78ef8a86b6bdf64a056cf89dd0ac506db4f198ab363d85168e2500ab44dd",
        "config.json": "59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180",
        "generation_config.json": "9ac4f32e5f32358697a9f438a3ea89ef80e6ba786c72c49e932f9f21c122fdb1",
        "model-00000-of-00001.safetensors": "14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c",
        "model.safetensors.index.json": "6d839cd76e8395de548a0e6cc310386f66d1ecbb2c75d198a8dfd3d70892b756",
        "special_tokens_map.json": "82d96d7a9e6ced037f12394b7ea6a5b02e6ca87e0d11edaa8d60d9be857ce7db",
        "tokenizer.json": "3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81",
        "tokenizer_config.json": "e9b1064649e771d7a8e15637c68b2d2749724877ba3648bd74a4ece31c26303b"
    }
}


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def digest(x):
    return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode())


def distinct(pairs):
    d = dict(pairs)
    check(len(d)==len(pairs),"duplicate JSON key")
    return d


def read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=distinct)


def regular(path):
    p = Path(path).absolute()
    check(p.resolve(strict=True)==p and p.is_file(),"noncanonical file")
    return p


def directory(path):
    p = Path(path).absolute()
    check(p.resolve(strict=True)==p and p.is_dir(),"noncanonical directory")
    return p


def stamp(p):
    s = p.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


@lru_cache(maxsize=512)
def hashed(p,identity):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    check(stamp(p)==identity,"file changed during hashing")
    return h.hexdigest()


def file_sha(p):
    p = regular(p)
    return hashed(p,stamp(p))


def snapshot(model):
    _,repo,revision,_ = MODELS[model]
    return HUB/("models--"+repo.replace("/","--"))/"snapshots"/revision


def caps(model,dataset):
    return [32,16] if (model,dataset)==("qwen","wiki") else [64,32]


def runtime(root,model,dataset,expected):
    h = RUNTIMES.get((model,dataset))
    check(h and expected in (None,h),"unsupported worktree or conflicting runtime pin")
    lock = regular(root/"runtime.sha256")
    raw = lock.read_bytes()
    check(sha(raw)==h,"training runtime manifest drift")
    code = {}
    for row in raw.decode().splitlines():
        key,name = row.split("  ",1)
        # Never open data, raw training logs or scoring files referenced in the lock.
        if re.fullmatch(r"code/swarm/[\w]+\.py",name) or name in (
                "plan/models.json","plan/a27_models.json","plan/smoke_v4pp.json"):
            check(name not in code and file_sha(root/name)==key,"worktree drift at "+name)
            code[name] = key
    for name in ("engine","runtime","ours_v4","ours_a13_relay","ours_a12","ours_a42","ordered_batch_v2"):
        check("code/swarm/"+name+".py" in code,"missing engine component")
    check(code["code/swarm/ours_a42.py"]==A42,"unverified serving adapter implementation")
    check({"plan/models.json","plan/a27_models.json","plan/smoke_v4pp.json"}<=code.keys(),"missing model plans")
    cfg = {**read(root/"plan/models.json"),**read(root/"plan/a27_models.json")}
    k,repo,rev,_ = MODELS[model]
    check(cfg[k]["repo"]==repo and cfg[k]["revision"]==rev and cfg[k]["max_num_seqs"]==64,
          "unexpected base policy entry")
    check(read(root/"plan/smoke_v4pp.json")["requested_cache_block_size"]==16,"wrong block size")
    return h


def receipt(receipts,run,dataset,runtime_hash,expected=None):
    check(re.fullmatch(r"(?:F-CS|F-GS|F-GP|S|R0|RD|MATCH|SHUFFLE)-s[1-5]",run),"unregistered arm")
    check(dataset=="musique" or (not run.startswith(("MATCH","SHUFFLE")) and int(run[-1])<=3),
          "arm or replicate not in this dataset")
    h = RECEIPTS.get((dataset,run),expected)
    check(isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h) and expected in (None,h),
          "missing or conflicting independently approved receipt pin")
    raw = regular(directory(receipts)/(run+".json")).read_bytes()
    check(sha(raw)==h,"receipt belongs to another run or changed")
    r = json.loads(raw,object_pairs_hook=distinct)
    attrs = dict(run=run,dataset=dataset,runtime=runtime_hash,initial=INIT,
                 backend="trainer_union50",optimizer_steps=64,rollouts=512,caps=caps("qwen",dataset),review=[])
    check(all(r[k]==v for k,v in attrs.items()),"invalid fit50 qualification")
    prefix = f"adapters/clean_train/{run}/update_8/"
    ck = r["checkpoint"]
    check(set(ck)=={CONFIG,WEIGHT} and all(ck[name]==r["files"][prefix+name] for name in ck),
          "not the final committed checkpoint")
    return h,ck


def checkpoint(root,receipts,run,model,dataset,rt,pin):
    check(model=="qwen","no approved trained MiniCPM")
    h,ck = receipt(receipts,run,dataset,rt,pin)
    folder = directory(root/"adapters/clean_train"/run/"update_8")
    check(all(file_sha(folder/name)==key for name,key in ck.items()),"trained adapter SHA mismatch")
    cfg = read(folder/CONFIG)
    check(cfg["r"]==16 and cfg["lora_alpha"]==32 and cfg["lora_dropout"]==0 and
          cfg["peft_type"]=="LORA" and cfg["task_type"]=="CAUSAL_LM","adapter settings changed")
    check(cfg["base_model_name_or_path"] in (str(snapshot(model)),MODELS[model][1]),
          "unexpected adapter base model")
    return folder,h,ck


def source(root,receipts,run,*,model="qwen",dataset="wiki",runtime_sha256=None,receipt_sha256=None):
    """Trusted final PEFT checkpoint. Stage copies elsewhere before invoking qwen_serving_adapter."""
    root = directory(root)
    rt = runtime(root,model,dataset,runtime_sha256)
    return checkpoint(root,receipts,run,model,dataset,rt,receipt_sha256)[0]


def prefixes(root):
    # Read both constants from the pinned exporter itself, never infer keys by shape.
    path = regular(root/"code/swarm/ours_a42.py")
    code = path.read_bytes()
    check(sha(code)==A42,"serving exporter changed")
    fn, = [x for x in ast.parse(code).body if isinstance(x,ast.FunctionDef) and
           x.name=="qwen_serving_adapter"]
    names = {line.targets[0].id:line.value.value for line in fn.body if isinstance(line,ast.Assign)
             and len(line.targets)==1 and isinstance(line.targets[0],ast.Name)
             and isinstance(line.value,ast.Constant) and isinstance(line.value.value,str)}
    check(names["prefix"] and names["serving_prefix"] and
          names["prefix"]!=names["serving_prefix"],"missing name transform")
    return names["prefix"],names["serving_prefix"]


def tensors(path):
    """Map the exact dtype, shape and SHA of each tensor. No pickle, torch or CUDA."""
    out = {}
    with regular(path).open("rb") as stream:
        header_size, = struct.unpack("<Q",stream.read(8))
        check(2<=header_size<=8<<20,"safetensors header length")
        header = json.loads(stream.read(header_size),object_pairs_hook=distinct)
        meta = header.pop("__metadata__",None)
        cursor = 0
        for name,data in sorted(header.items(),key=lambda x:x[1]["data_offsets"][0]):
            lo,hi = data["data_offsets"]
            dim = data["shape"]
            dtype = data["dtype"]
            width = {"F32":4,"BF16":2,"F16":2}.get(dtype)
            check(name and width and len(dim)==2 and all(type(i) is int and i>0 for i in dim) and
                  type(lo) is type(hi) is int and lo==cursor and hi-lo==math.prod(dim)*width and
                  0<hi-lo<=128<<20,"invalid adapter tensor extent")
            payload = stream.read(hi-lo)
            check(len(payload)==hi-lo,"truncated tensor payload")
            out[name] = [dtype,dim,sha(payload)]
            cursor = hi
        check(out and not stream.read(1),"empty adapter or trailing data")
    return meta,out


def mapping(root,src,export):
    before,after = prefixes(root)
    m,raw = tensors(src/WEIGHT)
    n,served = tensors(export/WEIGHT)
    check(m==n and len(raw)==len(served)==256,"unexpected adapter metadata or count")
    check(all(name.startswith(before) for name in raw),"invalid source prefix")
    renamed = {after+name[len(before):]:v for name,v in raw.items()}
    check(renamed==served,"serving tensors differ from the verified PEFT adapter")
    return dict(tensors=len(served),tensor_map_sha256=digest(served),prefix=before,serving_prefix=after)


def model_files(model):
    path = directory(snapshot(model))
    expected = FILES[model]
    relevant = {p.name for p in path.iterdir() if p.suffix in
                (".json",".txt",".jinja",".safetensors",".bin",".pt",".model",".py")}
    check(relevant==set(expected),"missing or unexpected model files")
    for name,h in expected.items():
        p = (path/name).resolve(strict=True)
        check(p.parent in (path,path.parent.parent/"blobs"),"unexpected model blob directory")
        check(file_sha(p)==h,"wrong snapshot artifact "+name)
    index = read(path/"model.safetensors.index.json")
    check({k for k in expected if k.endswith(".safetensors")}==set(index["weight_map"].values()),
          "inconsistent shard inventory")
    return path


def native_stops(path,tok):
    gen = path/"generation_config.json"
    ids = read(gen).get("eos_token_id") if gen.exists() else None
    if ids is None:
        cfg = read(path/"config.json")
        ids = cfg.get("text_config",{}).get("eos_token_id",cfg.get("eos_token_id"))
    ids = (ids if isinstance(ids,list) else [ids])+[tok.eos_token_id]
    return list(dict.fromkeys(x for x in ids if x is not None))


def tokenizer_identity(tok,path):
    check(Path(tok.name_or_path)==path,"tokenizer was loaded from another snapshot")
    check(tok.chat_template and hasattr(tok,"backend_tokenizer"),"missing native tokenizer or template")
    probe = [{"role":"system","content":"Use the evidence."},{"role":"user","content":"Synthetic question."}]
    ids = list(tok.apply_chat_template(probe,tokenize=True,add_generation_prompt=True,return_dict=False,
                                       enable_thinking=False))
    check(ids,"missing prompt tokens")
    return dict(tokenizer_class=type(tok).__name__,backend_sha256=sha(tok.backend_tokenizer.to_str().encode()),
                chat_template_sha256=digest(tok.chat_template),probe_sha256=digest(ids),
                bos=tok.bos_token_id,eos=tok.eos_token_id,pad=tok.pad_token_id,stops=native_stops(path,tok))


@lru_cache(maxsize=2)
def reference_identity(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    return tokenizer_identity(tok,path)


def stack_expected(model):
    _,_,revision,stops = MODELS[model]
    return dict(model_revision=revision,tokenizer_revision=revision,stop_token_ids=stops,
        framework="vllm",vllm="0.30.0+cu129",torch="2.13.0+cu129",transformers="5.17.0",
        dtype="bfloat16",seed=20261126,enable_prefix_caching=True,max_model_len=40960,
        max_num_seqs=64,max_num_batched_tokens=16384,generation_config="vllm",trust_remote_code=False,
        disable_log_stats=False,skip_tokenizer_init=False,language_model_only=True,
        enable_lora=True,max_lora_rank=16,logprobs_mode="processed_logprobs",
        logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"],block_size=16,
        async_scheduling=False,enforce_eager=False,scheduler_verified=True,
        batch_invariant=False,shrink_split_k=1,submission="pause_enqueue_resume",
        shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
        batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876")


def stack_check(stack,model):
    fixed = stack_expected(model)
    check(set(stack)==set(fixed)|{"cache_block_size","gpu_memory_utilization"},
          "unexpected serving stack fields")
    check(digest({k:stack[k] for k in fixed})==digest(fixed),"different serving parameters")
    block = stack["cache_block_size"]
    check(type(block) is int and block>=16 and block%16==0,"bad effective cache block")
    check(stack["gpu_memory_utilization"]==.45,"unexpected resident engine memory setting")


def live_stack(engine,root,model):
    stack = dict(engine.stack)
    stack_check(stack,model)
    check(engine.key==MODELS[model][0] and list(engine.stops)==MODELS[model][3],
          "engine key or native stops differ")
    check(engine.max_context==40960 and engine.record_token_timing and
          not engine.prime_shared_prefixes and not engine.prefix_warmups,"different rollout engine")
    check(Path(inspect.getfile(type(engine))).resolve()==root/"code/swarm/engine.py",
          "engine implementation outside the accepted worktree")
    cfg = engine.llm.llm_engine.vllm_config
    actual = cfg.model_config
    check(Path(actual.model)==snapshot(model) and Path(actual.tokenizer)==snapshot(model),
          "effective model or tokenizer directory differs")
    check(actual.max_model_len==40960 and str(actual.dtype) in ("torch.bfloat16","bfloat16") and
          actual.enforce_eager is False and actual.seed==20261126,"effective model config differs")
    s = cfg.scheduler_config
    check(s.max_num_seqs==64 and s.max_num_batched_tokens==16384 and
          getattr(s,"async_scheduling",False) is False,"effective scheduler differs")
    block = cfg.cache_config
    check(block.enable_prefix_caching and block.block_size==stack["cache_block_size"] and
          block.gpu_memory_utilization==stack["gpu_memory_utilization"],"effective cache differs")
    check(cfg.lora_config is not None and cfg.lora_config.max_lora_rank==16,"wrong LoRA rank")
    return stack


def check_lora(engine,mode,export,adapter_id):
    lora = engine.lora
    if mode=="base":
        check(lora is None and adapter_id is export is None,"adapter on base policy")
        return
    check(mode=="reader" and lora is not None and type(adapter_id) is int and adapter_id>0 and
          lora.lora_int_id==adapter_id and lora.lora_name==f"update-{adapter_id}","LoRA role or handle differs")
    check(directory(lora.lora_path)==directory(export),"active LoRA path differs")


def preflight(*,root,tokenizer,receipts=None,run="base",mode="base",export=None,adapter_id=None,
              model="qwen",dataset="wiki",runtime_sha256=None,receipt_sha256=None):
    """CPU checks only. Use the returned identity as an independent pin before constructing the engine."""
    root = directory(root)
    rt = runtime(root,model,dataset,runtime_sha256)
    key,repo,revision,stops = MODELS[model]
    if mode=="base":
        check(run=="base" and adapter_id is export is receipt_sha256 is None,
              "unexpected checkpoint reference for base policy")
        adapter = None
    else:
        check(mode=="reader" and model=="qwen" and export is not None and
              type(adapter_id) is int and adapter_id>0,"only verified reader-only training is supported")
        src,approved,ck = checkpoint(root,receipts,run,model,dataset,rt,receipt_sha256)
        dest = directory(export)
        check(dest!=src and {p.name for p in dest.iterdir()}=={CONFIG,WEIGHT},
              "expected an isolated serving directory")
        check(file_sha(dest/CONFIG)==ck[CONFIG],"serving LoRA config drift")
        sh = file_sha(dest/WEIGHT)
        proof = mapping(root,src,dest)
        check(file_sha(dest/WEIGHT)==sh and file_sha(src/WEIGHT)==ck[WEIGHT],"adapter changed during comparison")
        adapter = dict(receipt_sha256=approved,source=ck,export={CONFIG:ck[CONFIG],WEIGHT:sh},
                       adapter_id=adapter_id,proof=proof)
    path = model_files(model)
    live = tokenizer_identity(tokenizer,path)
    check(live==reference_identity(path) and live["stops"]==stops,"native tokenizer identity mismatch")
    return dict(schema=1,model=model,base=key,repo=repo,model_revision=revision,dataset=dataset,run=run,mode=mode,
                adapter_sha256=adapter["export"][WEIGHT] if adapter else None,
                source_adapter_sha256=adapter["source"][WEIGHT] if adapter else None,
                runtime_sha256=rt,model_files_sha256=digest(FILES[model]),tokenizer=live,
                tokenizer_sha256=FILES[model]["tokenizer.json"],caps=caps(model,dataset),
                adapter=adapter,train_answerer=False,identity_sha256=file_sha(Path(__file__)))


def record_of(stack,tok,root,receipts,run,mode,export,adapter_id,model,dataset,runtime_sha256,receipt_sha256):
    stack_check(stack,model)
    base = preflight(root=root,tokenizer=tok,receipts=receipts,run=run,mode=mode,export=export,
                     adapter_id=adapter_id,model=model,dataset=dataset,runtime_sha256=runtime_sha256,
                     receipt_sha256=receipt_sha256)
    return dict(base,scripted=False,inference_stack=stack)


def bind(engine,*,root,receipts=None,run="base",mode="base",export=None,adapter_id=None,model="qwen",
         dataset="wiki",runtime_sha256=None,receipt_sha256=None):
    """Return the anonymous identity to pass as execute53.run(stack=...). Use the same args after the run."""
    check_lora(engine,mode,export,adapter_id)
    stack = live_stack(engine,directory(root),model)
    record = record_of(stack,engine.tokenizer,root,receipts,run,mode,export,adapter_id,model,dataset,
                       runtime_sha256,receipt_sha256)
    check_lora(engine,mode,export,adapter_id)
    return record


def verify(record,*,root,tokenizer,receipts=None,run="base",mode="base",export=None,adapter_id=None,
           model="qwen",dataset="wiki",runtime_sha256=None,receipt_sha256=None):
    """Offline correspondence check. Pass the result to execute53.replay(stack=...)."""
    expected = record_of(record["inference_stack"],tokenizer,root,receipts,run,mode,export,adapter_id,model,
                         dataset,runtime_sha256,receipt_sha256)
    check(digest(expected)==digest(record),"identity mismatch")
    return expected


def check_archive(record,archive,*,pairs=None,partner_mode=None):
    """Require the declared mode to match effective routing on every actual call."""
    check(archive["sha256"]==digest({k:v for k,v in archive.items() if k!="sha256"}),"damaged archive")
    mode = record["mode"]
    check(mode in ("base","reader") and archive["mode"]==mode and
          (record["adapter"] is not None)==(mode=="reader") and record["train_answerer"] is False and
          archive["stops"]==record["tokenizer"]["stops"] and archive["caps"]==record["caps"],
          "different archive profile")
    route = archive.get("partners")
    if route is None:
        check(pairs is partner_mode is None,"expected a partner routing proof")
    else:
        check(mode=="reader" and partner_mode in ("sources","others","all") and
              route["mode"]==partner_mode and isinstance(pairs,dict) and
              route["pairs_sha256"]==digest(list(pairs.items())),"wrong partner assignments")
        check(route["grouped_sha256"]==digest({k:v for k,v in archive.items()
              if k not in ("sha256","partners")}),"wrong underlying archive")
    counts,adapted = dict(reader=0,answerer=0),0
    for group in archive["groups"]:
        for row in group:
            role = row["action"].split(":")[2]
            enabled = mode=="reader" and role=="reader"
            if enabled and route is not None:
                source_slot = int(row["action"].rsplit(":",1)[1]) in pairs[row["problem"]]
                enabled = partner_mode=="all" or source_slot==(partner_mode=="sources")
            check(role in counts and row["adapter"] is enabled,"wrong actual adapter routing")
            counts[role]+=1
            adapted+=int(enabled)
    check(min(counts.values())>0 and archive["stats"]["calls"]==sum(counts.values()) and
          archive["stats"]["adapted_calls"]==adapted,
          "missing readers, missing answerer, or incorrect total")
    return counts
