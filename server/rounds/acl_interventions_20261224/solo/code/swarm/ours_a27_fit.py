"""One Stage D S update on the first eight registered tasks for each larger base."""

import argparse
from contextlib import contextmanager
from gc import collect as collect_garbage
from itertools import islice
from threading import Event, Thread
from time import monotonic

from . import ours_a22 as sync
from . import ours_v4_train as stage_d
from .ours_a12 import PAD_LIMIT, load_trainer, resident_engine, select_adapter
from .ours_a16 import PROCESSOR
from .ours_a19_train import collect
from .ours_a27_data import AMENDMENT
from .ours_a42 import compare, engine_scores, qwen_serving_adapter
from .ours_v3 import read, source
from .policy import completion_logprobs
from .runtime import MODEL_CATALOG, ROOT, guarded, snapshot, write_json

BASES = ("qwen38", "nemotron35")
OUT = ROOT / "results/a27/fit"
ADAPTERS = ROOT / "adapters/train_a27/fit"
TASKS = 8
ENGINE_MEMORY = 0.90


@contextmanager
def gpu_peak():
    from vllm.third_party import pynvml as nvml

    nvml.nvmlInit()
    device = nvml.nvmlDeviceGetHandleByIndex(0)
    stopped = Event()
    peak = {"sample_seconds": 0.05, "used_bytes": 0}

    def sample():
        while True:
            peak["used_bytes"] = max(peak["used_bytes"], nvml.nvmlDeviceGetMemoryInfo(device).used)
            if stopped.wait(peak["sample_seconds"]):
                return

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield peak
    finally:
        stopped.set()
        monitor.join()
        nvml.nvmlShutdown()


def serving_adapter(base, checkpoint):
    return qwen_serving_adapter(checkpoint) if base == "qwen38" else checkpoint


def adapter_probe(base, checkpoint, calls, trainer_scores):
    engine = resident_engine(base, memory=ENGINE_MEMORY, async_scheduling=False,
                             worker_extension_cls="swarm.ours_a42.AdapterProbeWorker")
    try:
        base_scores = engine_scores(engine, calls)
        select_adapter(engine, serving_adapter(base, checkpoint), 1)
        adapter_scores = engine_scores(engine, calls)
        slots = adapter_scores["slots"]
        ab = compare(base_scores["scores"], adapter_scores["scores"])
        bc = compare(adapter_scores["scores"], trainer_scores)
        ac = compare(base_scores["scores"], trainer_scores)
        changes = slots["nonzero_modules"] > 0 and ab["max"] > 0
        return {"reader_requests": len(calls), "temperature": 1., "adapter_changes_logprobs": changes,
                "passed": changes and bc["mean"] <= PAD_LIMIT, "agreement_limit_nats": PAD_LIMIT,
                "without_vs_with": ab, "with_vs_trainer": bc, "without_vs_trainer": ac, "slots": slots,
                "base_requests": base_scores["requests"], "adapter_requests": adapter_scores["requests"],
                "engine_load_seconds": engine.load_seconds, "inference_stack": engine.stack}
    finally:
        engine.close()


def fit(base):
    import torch
    from transformers import AutoTokenizer

    out = OUT / base
    summary_path = out / "summary.json"
    if summary_path.is_file() and read(summary_path)["status"] == "passed":
        return
    preflight = ROOT / "results/preflight" / f"{base}.json"
    model = MODEL_CATALOG[base]
    assert read(preflight)["model"]["revision"] == model["revision"]
    initial = ADAPTERS / base / "update_0"
    trained = ADAPTERS / base / "update_1"
    folder = out / "S/update_1"
    result = {"base": base, "model": model, "arm": "S", "benchmark": stage_d.MUSIQUE,
              "settings": {"vllm_memory_fraction": ENGINE_MEMORY, "training_memory_limit_bytes": 76_000_000_000,
                           "replay_microbatch_actions": 1, "gradient_checkpointing": True,
                           "staged_model_loading": True, "loss_divisor": 64},
              "inputs": [source(AMENDMENT), source(sync.AMENDMENT), source(preflight),
                         source(ROOT / "code/swarm/ours_a27_fit.py"), source(ROOT / "code/swarm/policy.py")]}
    started = monotonic()
    with gpu_peak() as peak:
        try:
            result["phase"] = "initial_adapter"
            initial_started = monotonic()
            if not (initial / "adapter_model.safetensors").is_file():
                trainer = load_trainer(base)
                trainer[0].save_pretrained(initial, safe_serialization=True)
                del trainer
                collect_garbage()
                torch.cuda.empty_cache()
            result["initial_adapter_seconds"] = monotonic() - initial_started

            result["phase"] = "rollout"
            if (folder / "rollout.json").is_file():
                rollout = read(folder / "rollout.json")
                tokenizer = AutoTokenizer.from_pretrained(snapshot(base), local_files_only=True)
            else:
                engine = resident_engine(base, training=True, memory=ENGINE_MEMORY, async_scheduling=False,
                                         logits_processors=[PROCESSOR])
                try:
                    select_adapter(engine, serving_adapter(base, initial), 1)
                    rollout = collect(engine, "S", 1, out=out, answerer_samples=1, task_limit=TASKS)
                    tokenizer = engine.tokenizer
                    result["rollout_engine_load_seconds"] = engine.load_seconds
                finally:
                    engine.close()
                    del engine
            rows = rollout["rows"]
            items = {item.id: item for item in stage_d.train_items(dict.fromkeys(row["problem"] for row in rows))}
            result.update(tasks=list(items), rollout=source(folder / "rollout.json"),
                          rollouts=len(rows), rollout_gpu_seconds=rollout["gpu_seconds"],
                          initial_adapter=source(initial / "adapter_model.safetensors"),
                          rollout_inference_stack=rollout["inference_stack"])

            result["phase"] = "credit"
            # Update zero's saved adapter has a zero B matrix, so the fresh
            # A60 fallback trainer represents the same policy as that adapter.
            scores = sync.sync_scores(tokenizer, None, rows, items, serving_adapter(base, initial),
                                      folder, base=base, memory=ENGINE_MEMORY)
            weights = sync.sync_weights(rows, items, scores)
            result.update(credit=source(folder / "removals.json"), credit_gpu_seconds=scores["scoring"]["gpu_seconds"])

            result["phase"] = "training"
            trainer_started = monotonic()
            trainer = load_trainer(base, initial, resume_optimizer=False)
            result["trainer_load_seconds"] = monotonic() - trainer_started
            steps, old_cost = sync.learn(trainer, rows, weights, base=base, tasks=TASKS)
            policy = trainer[0]
            policy.save_pretrained(trained, safe_serialization=True)
            result.update(optimizer_steps=steps, old_policy_scoring=old_cost,
                          adapter=source(trained / "adapter_model.safetensors"),
                          update_gpu_seconds=(rollout["gpu_seconds"] + scores["scoring"]["gpu_seconds"]
                                              + old_cost["gpu_seconds"] + sum(step["gpu_seconds"] for step in steps)),
                          peak_trainer_reserved_bytes=torch.cuda.max_memory_reserved())

            result["phase"] = "adapter_check"
            calls = list(islice((dict(write["call"], problem=row["problem"], episode=row["episode"])
                                 for row in rows for _, write in stage_d.reader_writes(row)
                                 if write["call"]["completion_ids"]), 64))
            assert len(calls) == 64
            policy.eval()
            probe_started = monotonic()
            with torch.no_grad():
                trainer_scores = [completion_logprobs(policy, call["prompt_ids"], call["completion_ids"]).tolist()
                                  for call in calls]
            result["adapter_check_trainer"] = {
                "prompt_tokens": sum(len(call["prompt_ids"]) for call in calls), "cached_prompt_tokens": 0,
                "completion_tokens": sum(len(call["completion_ids"]) for call in calls),
                "gpu_seconds": monotonic() - probe_started,
            }
            result["adapter_check_trainer"]["wall_seconds"] = result["adapter_check_trainer"]["gpu_seconds"]
            del policy, trainer
            collect_garbage()
            torch.cuda.empty_cache()
            result["adapter_check"] = adapter_probe(base, trained, calls, trainer_scores)
            result["status"] = "passed" if result["adapter_check"]["passed"] else "adapter_check_failed"
        except Exception as error:
            result.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            result.setdefault("status", "interrupted")
            result.update(peak_gpu_memory=dict(peak), wall_seconds=monotonic() - started)
            write_json(summary_path, result)
    if result["status"] != "passed":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=BASES)
    fit(parser.parse_args().base)


if __name__ == "__main__":
    guarded(main)
