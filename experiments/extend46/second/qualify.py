"""Synthetic MiniCPM adapter loading and serving parity gate. Use the shared GPU lock."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from preflight import (KEY, REV, SPECS, SEED, adapter_layout, digest, load_runtime, prompts,
                       read, requests, sha, snapshot_manifest)


def slate():
    # Distinct synthetic prompts. No held-out, development or training data.
    return [replace(q,problem=f"test-{i}",episode=f"test-{i}",
                    text=q.text.replace("Pathway",f"Pathway {i}"),seed=SEED+i*4+j)
            for i in range(16) for j,q in enumerate(requests())]


def score(engine,qs,calls,expect):
    scoring = [replace(q,cap=1,input_ids=c["prompt_ids"]+c["completion_ids"],temperature=0.,
                       prompt_score_tokens=len(c["completion_ids"]),prompt_score_tokenwise=True)
               for q,c in zip(qs,calls,strict=True)]
    scored = engine.generate(scoring)
    for req,row in zip(scoring,scored,strict=True):
        assert row["prompt_ids"]==req.input_ids and row["adapter"] is expect
        assert len(row["prompt_suffix_logprobs"])==req.prompt_score_tokens
    return [r["prompt_suffix_logprobs"] for r in scored]


def qualify():
    import torch
    from transformers import AutoTokenizer
    from swarm.runtime import MODEL_CATALOG, ROOT, snapshot, write_json
    from swarm import clean_train as clean, ours_a12 as a12, ours_a42 as a42, ours_a25_train
    from swarm.policy import completion_logprobs
    from swarm.smoke import qualified_engine
    root = ROOT
    assert root == Path.cwd().resolve() and root == Path(clean.__file__).resolve().parents[2]
    assert clean.BASE == clean.a19.QWEN == ours_a25_train.QWEN == clean.a24.QWEN == KEY
    assert MODEL_CATALOG[KEY]["revision"] == REV and MODEL_CATALOG[KEY]["repo"] == SPECS["mini"][0]
    assert os.environ["PYTHONHASHSEED"]=="0" and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    output = clean.ADAPTER_TEST
    assert output == root / f"results/adapter_a42/{KEY}/summary.json" and output.resolve() == output
    manifest = root/"plan/mini46.json"
    provenance = read(manifest)
    assert provenance["scripts"]["qualify.py"]==sha(Path(__file__))
    for name,h in provenance["after"].items():
        assert sha(root/name)==h, name
    assert not (root/"results/clean_train").exists() and not output.exists()
    folder = snapshot(KEY)
    files = snapshot_manifest(folder,"mini",REV)
    tok = AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False)
    _,meta = prompts(folder,tok,"mini")
    cpu = read(root/"plan/preflight46.json")
    assert cpu["passed"] and cpu["files"]==files and cpu["prompt_check"]==meta
    assert cpu["script"]==sha(Path(__file__).with_name("preflight.py"))
    trainer = a12.load_trainer(KEY)
    policy,_,_,pad = trainer
    assert pad == meta["pad"] == 1
    named = adapter_layout(policy,42)
    initial = clean.trainer_signature(trainer,0)
    fixture = torch.Generator(device="cpu").manual_seed(SEED)
    with torch.no_grad():
        for name,p in named:
            if ".lora_B." in name:
                assert not p.count_nonzero().item()
                p.copy_(torch.randn(p.shape,generator=fixture)*.001)
    policy.eval()
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        checkpoint = Path(tmp)
        policy.save_pretrained(checkpoint,safe_serialization=True)
        engine = qualified_engine(KEY,prefix_cache=False,max_context=40960,enable_lora=True,
                                  memory=.45,async_scheduling=False,logprobs_mode="raw_logprobs",
                                  worker_extension_cls="swarm.ours_a42.AdapterProbeWorker")
        try:
            assert engine.stops==meta["stops"] and engine.stack["max_num_seqs"]==64
            qs = slate()
            calls = engine.generate(qs,temperature=.7)
            assert len(calls)==64
            for q,c in zip(qs,calls,strict=True):
                ids = c["completion_ids"]
                assert c["prompt_ids"] == engine.input_ids(q)
                assert 0<len(ids)<=q.cap and not c["adapter"] and c["finish"] in ("stop","length")
                assert c["finish"]!="stop" or ids[-1] in engine.stops
            off = score(engine,qs,calls,False)
            # Prefix caching is off. Installing a fresh ID is sufficient here.
            from vllm.lora.request import LoRARequest
            engine.lora = LoRARequest("fixture",1,str(checkpoint))
            on = score(engine,qs,calls,True)
            slot, = engine.llm.collective_rpc("a42_adapter_slots",args=(1,))
            with torch.no_grad():
                direct = [completion_logprobs(policy,c["prompt_ids"],c["completion_ids"]).tolist()
                          for c in calls]
            delta = a42.compare(off,on)
            err = a42.compare(on,direct)
            passed = bool(slot["adapter_in_slot"] and slot["nonzero_modules"]>=42*4 and
                          delta["mean"]>0 and err["mean"]<=a12.PAD_LIMIT)
            result = dict(passed=passed,base=KEY,revision=REV,synthetic_adapter=True,
                    fixture_sha256=sha(checkpoint/"adapter_model.safetensors"),initial=initial,
                    manifest_sha256=sha(manifest),script_sha256=sha(Path(__file__)),
                    cpu_sha256=sha(root/"plan/preflight46.json"),inference_stack=engine.stack,
                    slots=slot,requests=len(calls),off_vs_on=delta,on_vs_torch=err,limit=a12.PAD_LIMIT)
            raw = dict(off=off,on=on,torch=direct,ids=[(c["prompt_ids"],c["completion_ids"]) for c in calls])
            scores = output.with_name("scores.json" if passed else "failed_scores.json")
            write_json(scores,raw)
            result["scores_sha256"] = sha(scores)
            write_json(output if passed else output.with_name("failed.json"),result)
            print(json.dumps({k:v for k,v in result.items() if k not in ("inference_stack","slots")}),flush=True)
            assert passed, "LoRA serving gate failed. Training is blocked."
        finally:
            engine.close()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Use standard unoptimized Python")
    load_runtime(Path.cwd())
    from swarm.runtime import guarded
    guarded(qualify)
