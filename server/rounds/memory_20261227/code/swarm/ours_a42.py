"""A42 teacher-forced adapter check on saved I8″ reader tokens."""

import argparse
from itertools import islice
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic, time

import numpy as np

from . import ours_v4_train as stage_c
from .ours_a12 import PAD_LIMIT, distribution, load_trainer, resident_engine, sampled_calls, select_adapter
from .ours_v3 import read, source
from .policy import completion_logprobs
from .runtime import ROOT, guarded, write_json

OUT = ROOT / "results/adapter_a42"


def qwen_serving_adapter(checkpoint):
    """Export the text-only PEFT weights for vLLM's conditional model."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    target = checkpoint / "vllm"
    if (target / "adapter_model.safetensors").is_file():
        return target
    weights = checkpoint / "adapter_model.safetensors"
    prefix = "base_model.model.model.layers."
    serving_prefix = "base_model.model.model.language_model.layers."
    tensors = load_file(weights)
    if not tensors or any(not name.startswith(prefix) for name in tensors):
        raise ValueError(f"Unexpected Qwen PEFT tensor names in {weights}")
    with safe_open(weights, framework="pt") as handle:
        metadata = handle.metadata()
    with TemporaryDirectory(dir=checkpoint) as temporary:
        staging = Path(temporary) / "vllm"
        staging.mkdir()
        copyfile(checkpoint / "adapter_config.json", staging / "adapter_config.json")
        save_file({serving_prefix + name.removeprefix(prefix): tensor
                   for name, tensor in tensors.items()},
                  staging / "adapter_model.safetensors", metadata=metadata)
        staging.rename(target)
    return target


class AdapterProbeWorker:
    def a42_adapter_slots(self, adapter_id):
        import torch

        manager = self.model_runner.lora_manager._adapter_manager
        modules = []
        if adapter_id in manager.lora_index_to_id:
            slot = manager.lora_index_to_id.index(adapter_id)
            for name, module in manager.modules.items():
                left, right = module.lora_a_stacked, module.lora_b_stacked
                if isinstance(left, torch.Tensor):
                    left, right = (left,), (right,)
                if any(a[slot].count_nonzero().item() and b[slot].count_nonzero().item()
                       for a, b in zip(left, right, strict=True)):
                    modules.append(name)
        return {"architecture": type(manager.model).__name__, "nonzero_modules": len(modules),
                "modules": sorted(modules), "available_modules": len(manager.modules),
                "adapter_in_slot": adapter_id in manager.lora_index_to_id}


def engine_scores(engine, calls):
    from vllm import SamplingParams

    # Prompt logprobs are untempered in the installed vLLM. Score at
    # temperature 1 in both backends and include the original stop token.
    ids = [call["prompt_ids"] + call["completion_ids"] for call in calls]
    started = monotonic()
    wall_started = time()
    outputs = engine.llm.generate(
        [{"prompt_token_ids": row} for row in ids],
        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0, detokenize=False),
        lora_request=engine.lora, use_tqdm=False,
    )
    scores, requests = [], []
    for call, row, output in zip(calls, ids, outputs, strict=True):
        assert list(output.prompt_token_ids) == row
        start = len(call["prompt_ids"])
        scores.append([values[token].logprob for token, values in zip(
            row[start:], output.prompt_logprobs[start:], strict=True)])
        metrics = output.metrics
        requests.append({"problem": call["problem"], "episode": call["episode"], "action": call["action"],
                         "prompt_tokens": len(row), "cached_prompt_tokens": output.num_cached_tokens or 0,
                         "completion_tokens": len(output.outputs[0].token_ids),
                         "wall_seconds": max(0.0, metrics.last_token_ts - started -
                                             (metrics.arrival_time - wall_started)),
                         "gpu_seconds": max(0.0, metrics.last_token_ts - metrics.scheduled_ts)})
    elapsed = monotonic() - started
    slots = engine.llm.collective_rpc("a42_adapter_slots", args=(engine.lora.lora_int_id,))[0] if engine.lora else None
    return {"scores": scores, "slots": slots, "requests": requests,
            "wall_seconds": elapsed, "gpu_seconds": elapsed}


def compare(left, right):
    for a, b in zip(left, right, strict=True):
        assert len(a) == len(b)
    return distribution(np.abs(np.concatenate(left) - np.concatenate(right)))


def check(base, checkpoint, rollout):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    destination = OUT / base / "summary.json"
    used_inputs = []

    def saved_calls():
        for path in [rollout] if rollout else stage_c.stage_a5(base):
            used_inputs.append(path)
            rows = read(path)["rows"] if rollout else [read(path)]
            for row in rows:
                for call in sampled_calls([row], "O"):
                    yield {**call, "problem": row["problem"], "episode": row["episode"]}

    calls = list(islice(saved_calls(), 64))
    assert len(calls) == 64 and all(call["prompt_ids"] for call in calls)
    policy, _, _, _ = load_trainer(base)
    synthetic = checkpoint is None
    if synthetic:
        # Gemma has no trained checkpoint. Use a seeded, nonzero LoRA B
        # fixture to test request loading before any optimizer update.
        checkpoint = ROOT / "adapters/adapter_a42" / base
        if not (checkpoint / "adapter_model.safetensors").is_file():
            generator = torch.Generator(device="cpu").manual_seed(20261126)
            with torch.no_grad():
                for name, parameter in policy.named_parameters():
                    if ".lora_B." in name:
                        values = torch.randn(parameter.shape, generator=generator) * 0.001
                        parameter.copy_(values)
            policy.save_pretrained(checkpoint, safe_serialization=True)
    set_peft_model_state_dict(policy, load_file(checkpoint / "adapter_model.safetensors"))
    policy.eval()
    started = monotonic()
    with torch.no_grad():
        trainer = [completion_logprobs(policy, call["prompt_ids"], call["completion_ids"]).tolist()
                   for call in calls]
    trainer_seconds = monotonic() - started
    engine = resident_engine(base, worker_extension_cls="swarm.ours_a42.AdapterProbeWorker")
    try:
        a = engine_scores(engine, calls)
        select_adapter(engine, checkpoint, 1)
        b = engine_scores(engine, calls)
        ab, bc, ac = compare(a["scores"], b["scores"]), compare(b["scores"], trainer), compare(a["scores"], trainer)
        no_op = b["slots"]["nonzero_modules"] == 0
        result = {"base": base, "rollouts": [source(path) for path in used_inputs],
                  "checkpoint": source(checkpoint / "adapter_model.safetensors"),
                  "synthetic_adapter": synthetic,
                  "reader_requests": len(calls), "temperature": 1.0, "inference_stack": engine.stack,
                  "engine_load_seconds": engine.load_seconds, "trainer_gpu_seconds": trainer_seconds,
                  "a_vs_b": ab, "b_vs_c": bc, "a_vs_c": ac, "as_passed_no_op": no_op,
                  "gate_limit": PAD_LIMIT, "as_passed_slots": b["slots"], "passed": False}
        raw = {"a": a, "b": b, "c": trainer}
        if no_op and base == "qwen35_9b":
            # Keep the original-path result even if loading the export fails.
            write_json(destination, result)
            write_json(destination.with_name("scores.json"), raw)
            fixed = qwen_serving_adapter(checkpoint)
            select_adapter(engine, fixed, 2)
            fixed_scores = engine_scores(engine, calls)
            raw["fixed_b"] = fixed_scores
            result.update(fixed_adapter=source(fixed / "adapter_model.safetensors"),
                          a_vs_fixed_b=compare(a["scores"], fixed_scores["scores"]),
                          fixed_b_vs_c=compare(fixed_scores["scores"], trainer),
                          fixed_slots=fixed_scores["slots"])
        delta = result.get("fixed_b_vs_c", bc)
        slots = result.get("fixed_slots", b["slots"])
        result["passed"] = slots["nonzero_modules"] > 0 and delta["mean"] <= PAD_LIMIT
        write_json(destination.with_name("scores.json"), raw)
        write_json(destination, result)
        print({k: v for k, v in result.items() if "slots" not in k and k != "inference_stack"}, flush=True)
        print("Nonzero vLLM LoRA modules:", b["slots"]["nonzero_modules"], "as passed,",
              slots["nonzero_modules"], "at gate", flush=True)
        if not result["passed"]:
            raise SystemExit(1)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=("qwen35_9b", "gemma4_12b"))
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("rollout", type=Path, nargs="?")
    args = parser.parse_args()
    if args.base == "qwen35_9b" and not (args.checkpoint and args.rollout):
        parser.error("Qwen needs the saved O checkpoint and rollout")
    check(args.base, args.checkpoint.resolve() if args.checkpoint else None,
          args.rollout.resolve() if args.rollout else None)


if __name__ == "__main__":
    guarded(main)
