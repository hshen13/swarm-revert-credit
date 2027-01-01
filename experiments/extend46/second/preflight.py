"""Offline second-family preflight. No training/evaluation datasets, no CUDA, no downloads."""
import argparse
import copy
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
SPECS = {
 "mini": ("openbmb/MiniCPM5-2B","llama","LlamaForCausalLM",42,2048,130560),
 "mistral": ("mistralai/Mistral-7B-Instruct-v0.3","mistral","MistralForCausalLM",32,4096,32768),
}
TARGET = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")
SEED = 20261126
KEY = "minicpm5_2b"
REV = "42433e90dad95123ab87729fd7011e7110629556"
DEFAULT = Path("/workspace/.hf_home/hub/models--openbmb--MiniCPM5-2B/snapshots")/REV


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,
                                     separators=(",",":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def snapshot_manifest(folder,spec,rev):
    repo,typ,cls,layers,width,vocab = SPECS[spec]
    assert re.fullmatch("[0-9a-f]{40}",rev) and folder.name==rev
    if folder.parent.name == "snapshots":
        assert folder.parent.parent.name == "models--"+repo.replace("/","--")
    raw = read(folder/"config.json")
    assert (raw["model_type"],raw["architectures"],raw["num_hidden_layers"],raw["hidden_size"],
            raw["vocab_size"]) == (typ,[cls],layers,width,vocab)
    idx = folder/"model.safetensors.index.json"
    wanted = sorted(set(read(idx)["weight_map"].values())) if idx.is_file() else ["model.safetensors"]
    assert all(Path(n).name == n and n.endswith(".safetensors") for n in wanted)
    assert sorted(p.name for p in folder.glob("*.safetensors")) == wanted
    assert not list(folder.glob("*.bin")), "use a safetensors-only model directory"
    files = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file() or not (p.name in wanted or p.suffix in (".json",".model",".jinja",".txt",".v3")):
            continue
        h = sha(p)
        if p.is_symlink() and re.fullmatch("[0-9a-f]{64}",p.resolve().name):
            assert h == p.resolve().name, "cached blob hash mismatch"
        files[p.name] = dict(bytes=p.stat().st_size,sha256=h)
    assert all(n in files for n in wanted)
    assert {"config.json","tokenizer_config.json"} <= set(files)
    assert "tokenizer.json" in files or "tokenizer.model" in files
    if spec=="mini":
        assert rev == REV
        assert wanted == ["model-00000-of-00001.safetensors"]
        assert files[wanted[0]]["sha256"] == "14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c"
        assert files[idx.name]["sha256"] == "6d839cd76e8395de548a0e6cc310386f66d1ecbb2c75d198a8dfd3d70892b756"
        assert files["config.json"]["sha256"] == "59613157e5357d62bcb121e04cb90f2170b43d789b142380c12c3d4277d95180"
    return files


def load_runtime(project):
    root = project.resolve(strict=True)
    code = root/"code"
    assert (code/"swarm/runtime.py").is_file()
    sys.path.insert(0,str(code))
    from swarm import runtime
    assert Path(runtime.__file__).resolve().parent == (code/"swarm").resolve()
    assert runtime.SEED == SEED
    return {f.name:sha(f) for f in sorted((code/"swarm").glob("*.py"))}


def requests():
    from swarm.ours_a13_relay import reader_request
    from swarm.ours_v4 import answer_request, VALUE_PROMPTS
    from swarm.tasks import TaskInput
    from dataclasses import replace
    item = TaskInput("test-0","T1","Where was the founder of Pathway born?",
                     ("Pathway\nDora founded Pathway.","Dora\nDora was born in Linz."),())
    e = "I8:A1:16:test-0:0"
    clue = dict(key="Pathway",value="Dora",sentence="Dora founded Pathway.")
    reply = dict(key="Dora",value="Linz",sentence="Dora was born in Linz.")
    return [
        reader_request(item,e,1,0,item.evidence[0],[]),
        reader_request(item,e,2,1,item.evidence[1],[clue],values=("Dora",)),
        replace(answer_request(item,e,3,[clue],False,VALUE_PROMPTS,prime=True),adapter=True),
        replace(answer_request(item,e,4,[clue,reply],True,VALUE_PROMPTS,prime=True),adapter=True)
    ]


def prompts(folder,tok,spec):
    from swarm.engine import Engine
    from swarm.ours_a21 import candidate, request_ids
    from swarm.ours_v3 import check_answer
    from swarm.runtime import prompt_ids
    gc = folder/"generation_config.json"
    stops = read(gc).get("eos_token_id") if gc.exists() else None
    if stops is None: stops = read(folder/"config.json")["eos_token_id"]
    if isinstance(stops,int): stops=[stops]
    stops = list(dict.fromkeys(v for v in [*stops,tok.eos_token_id] if v is not None))
    assert stops and all(type(i) is int and 0<=i<SPECS[spec][-1] for i in stops)
    if spec=="mistral": assert 2 in stops
    if spec=="mini": assert stops == [1,130073] and (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id) == (0,1,1)
    runtime = Engine.__new__(Engine)
    runtime.tokenizer = tok
    samples, metadata = [], []
    for j,(q,reply) in enumerate(zip(requests(),("VALUE: Dora","VALUE: Linz","MORE","ANSWER: Linz"),strict=True)):
        assert not q.thinking and q.adapter and q.cap == (32 if j<2 else 16)
        assert q.input_ids is None and q.stop_text is None and q.force_first_token is None
        prefix = list(prompt_ids(tok,q.text,False,system=q.system))
        assert prefix == list(runtime.input_ids(q)) == list(request_ids(tok,q))
        txt = tok.decode(prefix,skip_special_tokens=False)
        assert q.system in txt and "Where was the founder of Pathway born?" in txt
        assert ("Dora was born in Linz." in txt) == (j in [1,3])
        assert "ANSWER: Linz" not in txt
        assert "<think>" not in txt or txt.rfind("<think>") < txt.rfind("</think>")
        if spec == "mini":
            assert "<think>" in txt and "</think>" in txt
            enabled = tok.decode(prompt_ids(tok,q.text,True,system=q.system),skip_special_tokens=False)
            assert enabled.rfind("<think>") > enabled.rfind("</think>") and enabled != txt
        answer = candidate(tok,prefix,reply)
        ids = list(answer["completion_ids"])
        assert ids and len(ids)+1 <= q.cap and set(ids).isdisjoint(stops)
        assert tok.decode(ids,skip_special_tokens=False).strip() == reply
        if j == 3: assert check_answer(tok.decode(ids,skip_special_tokens=False)) == "Linz"
        assert answer["temperature"] == 1.
        samples.append(dict(prompt_ids=prefix,completion_ids=ids,temperature=1.))
        metadata.append(dict(role=q.action,prompt_sha256=digest(prefix),tokens=len(prefix),
                             action_tokens=len(ids),cap=q.cap,alias_ids=ids))
    return samples, dict(probes=metadata,stops=stops,bos=tok.bos_token_id,pad=tok.pad_token_id,
                         tokenizer=type(tok).__name__)


def adapter_layout(policy,layers):
    params = {(i,m,w) for i in range(layers) for m in TARGET for w in "AB"}
    named = [(k,p) for k,p in policy.named_parameters() if p.requires_grad]
    assert len(named) == len(params)
    for name,p in named:
        match = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])\.default\.weight",name)
        assert match, name
        layer,group,module,part = match.groups()
        assert group == ("self_attn" if module in TARGET[:4] else "mlp")
        assert len(p.shape)==2 and p.shape[0 if part=="A" else 1]==16
        params.remove((int(layer),module,part))
    assert not params
    return named


def param_hash(named):
    import torch
    h = hashlib.sha256()
    for name,p in named:
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_probe(folder,cfg,samples,meta,real):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM
    from swarm.policy import TARGET_MODULES, completion_logprobs
    from swarm.ours_a12 import right_padded_replay
    assert TARGET_MODULES == TARGET
    cfg = copy.deepcopy(cfg)
    torch.manual_seed(SEED+1)
    if real:
        policy = AutoModelForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,local_files_only=True,
                trust_remote_code=False,use_safetensors=True,attn_implementation="sdpa")
    else:
        cfg.hidden_size, cfg.intermediate_size = 64,128
        cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 2,4,2
        cfg.head_dim = 16
        if getattr(cfg,"layer_types",None): cfg.layer_types=cfg.layer_types[:2]
        policy = AutoModelForCausalLM.from_config(cfg,dtype=torch.float32,attn_implementation="sdpa")
    policy.config.use_cache=False
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    policy = get_peft_model(policy,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,bias="none",
                            target_modules=list(TARGET),task_type=TaskType.CAUSAL_LM)).train()
    named = adapter_layout(policy,cfg.num_hidden_layers)
    opt = torch.optim.AdamW([p for _,p in named],lr=2e-5)
    initial = param_hash(named)
    pad = meta["pad"] if meta["pad"] is not None else meta["stops"][0]
    a = samples[-1]
    b = dict(samples[0],completion_ids=samples[0]["completion_ids"]+[meta["stops"][0]],temperature=.7)
    raw,mask = right_padded_replay(policy,[(a,None),(b,None)],pad)
    assert mask.sum(1).tolist()==[len(t["completion_ids"]) for t in [a,b]] and torch.isfinite(raw[mask]).all()

    with torch.no_grad():
        direct = completion_logprobs(policy,a["prompt_ids"],a["completion_ids"])
        diff = (direct-raw[0,mask[0]]).abs().max().item()
        assert diff < (.5 if real else .0001), diff
    loss = -raw[mask].mean()
    loss.backward()
    assert all(p.grad is None for p in policy.parameters() if not p.requires_grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _,p in named)
    norm = sum(p.grad.float().square().sum().item() for _,p in named)**.5
    assert norm > 0
    opt.step()
    assert param_hash(named) != initial and all(torch.isfinite(p).all() for _,p in named)
    return dict(real_weights=real,layers=cfg.num_hidden_layers,tensors=len(named),
                trainable=sum(p.numel() for _,p in named),initial_cpu=initial,loss=loss.item(),
                grad_norm=norm,direct_vs_replay_max_abs_logp=diff)


def main():
    assert __debug__
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",type=Path,default=DEFAULT)
    parser.add_argument("--revision",default=REV)
    parser.add_argument("--model",choices=list(SPECS),default="mini")
    parser.add_argument("--project",type=Path,default=Path("/workspace/arr_swarm/rounds/clean_qa_20261221"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--real",action="store_true",help="also run the backward probe on full BF16 CPU weights")
    args = parser.parse_args()
    src = load_runtime(args.project)
    files = snapshot_manifest(args.snapshot,args.model,args.revision)
    from transformers import AutoTokenizer, AutoConfig
    import torch
    assert not torch.cuda.is_available()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    tok = AutoTokenizer.from_pretrained(args.snapshot,trust_remote_code=False,local_files_only=True)
    cfg = AutoConfig.from_pretrained(args.snapshot,trust_remote_code=False,local_files_only=True)
    samples,meta = prompts(args.snapshot,tok,args.model)
    runs = [run_probe(args.snapshot,cfg,samples,meta,real) for real in ([False,True] if args.real else [False])]
    report = dict(passed=True,repo=SPECS[args.model][0],revision=args.revision,files=files,
                  script=sha(Path(__file__)),sources=src,prompt_check=meta,tests=runs,
                  versions={name:version(name) for name in ("torch","transformers","peft","safetensors","tokenizers")})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report,f,allow_nan=False,sort_keys=True,indent=2)
    print(json.dumps(dict(passed=True,report_sha256=sha(args.output),tests=runs,prompt_check=meta)),flush=True)


if __name__ == "__main__":
    if not __debug__: raise RuntimeError("Disable -O before running preflight")
    main()
