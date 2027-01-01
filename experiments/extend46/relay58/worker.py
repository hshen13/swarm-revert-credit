"""Synthetic qualification stages only. No CLI, data, devices or models at import.

Call hf() in a dedicated process and wait for its successful exit before
starting serve() in another fresh process. A stage is single-use even on
error. The launcher owns the GPU ticket, offline environment, exclusive
journal, policy pins, process lifetime and final joint numerical audit.
"""
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import os
import re
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"relay55"))
import collect55 as c

ident, check = c.ident, c.check
KEY, _, REVISION, STOPS = ident.MODELS["qwen"]
CAPS = ident.caps("qwen","wiki")
RUNTIME = ident.RUNTIMES["qwen","wiki"]
_used = False


def _claim(pin,record):
    global _used
    check(not _used, "start a new process for every qualification stage")
    _used = True
    check(__debug__ and os.environ.get("HF_HUB_OFFLINE")=="1", "offline unoptimized process required")
    check(callable(record) and type(pin) is str and re.fullmatch("[0-9a-f]{64}",pin), "missing receipt pin")
    for mod,folder in ((c,"relay55"),(c.activation,"relay55"),(c.synth,"relay55"),(ident,"relay54")):
        check(Path(mod.__file__).resolve()==BASE/folder/(mod.__name__+".py"),"unexpected helper location")


def _modules(root):
    sys.path.insert(0,str(root/"code"))
    from swarm import runtime, tasks, ours_a13_relay as a13, engine, policy
    check(runtime.ROOT==root and runtime.snapshot(KEY)==ident.snapshot("qwen") and
          runtime.SEED==20261126, "wrong runtime or model root")
    for mod in (runtime,tasks,a13,engine,policy):
        check(Path(mod.__file__).resolve()==root/"code/swarm"/(mod.__name__.split(".")[-1]+".py"),
              "unverified worker import")
    api = SimpleNamespace(**{**vars(a13),"TaskInput":tasks.TaskInput})
    return api, engine.Request, policy


def _prepare(root,receipts,run,pin):
    root = ident.directory(root)
    source = ident.source(root,receipts,run,receipt_sha256=pin)
    path = ident.model_files("qwen")
    api, request, policy = _modules(root)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    check(ident.tokenizer_identity(tok,path)==ident.reference_identity(path) and
          ident.native_stops(path,tok)==STOPS, "tokenizer or stops mismatch")
    rows = c.synth.build(api,tok,STOPS,CAPS)
    m = c.prepared(rows,c.MANIFEST)
    return SimpleNamespace(root=root, source=source, api=api, request=request, policy=policy,
                           tokenizer=tok, rows=rows, manifest=m)


def _check_hf(policy,source,attention,bf16,version):
    base = policy.get_base_model()
    cfg = base.config.get_text_config()
    ref = ident.read(source/ident.CONFIG)
    check(base.dtype==bf16 and base.device.type=="cuda" and
          Path(base.config.name_or_path)==ident.snapshot("qwen") and
          cfg._attn_implementation==attention and not base.config.use_cache,
          "HF base model, precision, cache, placement or attention drift")
    check(ref.get("peft_version") in (None,version) and not policy.training and
          set(policy.peft_config)=={"default"} and list(policy.active_adapters)==["default"],
          "wrong PEFT version, mode or adapter")
    loaded = policy.peft_config["default"]
    check(loaded.r==ref["r"]==16 and loaded.lora_alpha==ref["lora_alpha"]==32 and
          loaded.lora_dropout==ref["lora_dropout"]==0 and loaded.bias==ref["bias"]=="none" and
          set(loaded.target_modules)==set(ref["target_modules"]), "HF LoRA settings changed")
    layers = [m for m in policy.modules() if hasattr(m,"lora_A") and hasattr(m,"lora_B")]
    check(len(layers)==128 and all(not m.training and not m.merged and not m.disable_adapters
          and list(m.active_adapters)==["default"] and set(m.lora_A)==set(m.lora_B)=={"default"}
          and m.scaling["default"]==2 for m in layers), "wrong or merged LoRA layers")


def _load_hf(ctx):
    # Same loader and TF32 settings as A12. No optimizer or training state.
    import torch
    import transformers
    import peft
    from importlib.metadata import version
    from peft import set_peft_model_state_dict, get_peft_model_state_dict
    from safetensors.torch import load_file
    stack = ident.stack_expected("qwen")
    check(torch.__version__==stack["torch"] and transformers.__version__==stack["transformers"]
          and peft.__version__==version("peft"),
          "unverified HF stack")
    torch.manual_seed(20261127)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policy = ctx.policy.load_policy(KEY,"cuda")
    reference = load_file(ctx.source/ident.WEIGHT,device="cpu")
    set_peft_model_state_dict(policy,dict(reference))
    policy.eval()
    _check_hf(policy,ctx.source,ctx.policy.MODEL_CATALOG[KEY]["training_attention"],
              torch.bfloat16,peft.__version__)
    actual = get_peft_model_state_dict(policy)
    check(len(actual)==256 and actual.keys()==reference.keys() and all(
          x.dtype==reference[k].dtype and torch.equal(x.detach().cpu(),reference[k])
          for k,x in actual.items()), "HF state value or dtype differs")
    return policy


def hf(root,receipts,run,pin,record):
    """HF-only child. pin is the independently accepted wiki receipt SHA256."""
    _claim(pin,record)
    ctx = _prepare(root,receipts,run,pin)
    before = ident.file_sha(ctx.source/ident.WEIGHT)
    policy = _load_hf(ctx)
    start = monotonic()
    runs = c.hf_reference(policy,ctx.source,ctx.rows,ctx.manifest)
    elapsed = monotonic()-start
    check(ctx.source==ident.source(ctx.root,receipts,run,receipt_sha256=pin)
          and ident.file_sha(ctx.source/ident.WEIGHT)==before and
          ident.model_files("qwen")==ident.snapshot("qwen") and
          c.prepared(ctx.rows,c.MANIFEST)==ctx.manifest, "HF identity or probes changed")
    record("hf",dict(runs=runs, wall_seconds=elapsed, run=run, receipt_sha256=pin,
                     source_adapter_sha256=before, runtime_sha256=RUNTIME,
                     model_revision=REVISION, manifest_sha256=c.MANIFEST, policy_sha256=c.POLICY))


def _serving(ctx):
    from swarm import ours_a12, ours_a42
    for mod in (ours_a12,ours_a42):
        check(Path(mod.__file__).resolve()==ctx.root/"code/swarm"/(mod.__name__.split(".")[-1]+".py"),
              "unverified serving code")
    engine = ours_a12.resident_engine(KEY, worker_extension_cls="swarm.ours_a42.AdapterProbeWorker",
                                     async_scheduling=False,max_num_seqs=64,
                                     logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
    return engine, ours_a12.select_adapter


class _SlotProbe:
    """Observe one RPC immediately after the first active batch, never a later idle tail."""
    def __init__(self,engine,adapter_id):
        self.engine, self.adapter_id, self.slots = engine, adapter_id, None

    @property
    def lora(self):
        return self.engine.lora

    def reset_cache(self):
        return self.engine.reset_cache()

    def generate(self,requests,temperature):
        check(self.lora.lora_int_id==self.adapter_id, "wrong serving handle")
        observe = self.slots is None and any(q.adapter for q in requests)
        result = self.engine.generate(requests,temperature=temperature)
        if observe:
            self.slots, = self.engine.llm.collective_rpc("a42_adapter_slots",args=(self.adapter_id,))
            check(type(self.slots) is dict,"missing active-batch slot record")
        return result


def serve(root,receipts,run,pin,export,adapter_id,record):
    """Serving-only child. export is a separately staged A42 serving directory."""
    _claim(pin,record)
    ctx = _prepare(root,receipts,run,pin)
    binding = dict(root=ctx.root,receipts=receipts,run=run,mode="reader",export=export,
                   adapter_id=adapter_id,model="qwen",dataset="wiki",receipt_sha256=pin)
    expected = ident.preflight(tokenizer=ctx.tokenizer,**binding)
    engine, select_adapter = _serving(ctx)
    try:
        select_adapter(engine,export,adapter_id)
        identity = ident.bind(engine,**binding)
        check(all(identity[k]==v for k,v in expected.items()) and
              c.synth.build(ctx.api,engine.tokenizer,engine.stops,identity["caps"])==ctx.rows,
              "wrong serving identity or tokenization")
        record("identity",identity)
        for label in c.activation.RUNS[2:]:
            probe = _SlotProbe(engine,adapter_id)
            rows,budget = c.stream(probe,ctx.request,ctx.rows,ctx.manifest,label)
            slots = probe.slots
            check((slots is not None)==any(x["adapter"] for x in rows),"wrong slot probe count")
            record(label,dict(rows=rows,budget=budget,slots=slots))
            if slots is not None:
                check(slots["adapter_in_slot"] and slots["nonzero_modules"]>0,
                      "adapter absent from serving worker")
        check(ident.bind(engine,**binding)==identity and
              c.prepared(ctx.rows,c.MANIFEST)==ctx.manifest, "serving identity or probes changed")
    finally:
        engine.close()
