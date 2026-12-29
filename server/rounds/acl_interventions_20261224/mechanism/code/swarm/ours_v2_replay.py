"""Run A28's forward-only replay of the saved I6 training batches."""
import argparse
from collections import defaultdict
from importlib.metadata import version
from subprocess import run as subprocess_run
import sys
from time import monotonic

from .derived_setup import read
from .ours_v2 import OUT, Part, part_prompt, request
from .ours_v2_train import BASE, TRAIN, adapter, forced_card_tokens
from .policy import completion_logprobs, load_policy, use_pytorch_delta_rule
from .runtime import MODELS, ROOT, guarded, write_json
from .smoke import qualified_engine
from .tasks import load_problems

REPLAY = OUT / "training" / "replay"


def saved_calls(saved, task):
    for row in saved["rows"]:
        by_action = {c["action"]: c for calls in row["phases"].values() for c in calls}
        actions = [action for a in row["attempts"] for action in a.get("actions", [a["action"]])]
        if task != "T1":
            actions.extend(c["action"] for c in row["phases"].get("plan", ()))
        for action in (*actions, "merge"):
            call = by_action[action]
            if call["completion_ids"]:
                yield call


def source(task, step):
    return TRAIN / task / f"update_{step}" / "rollout.json"


def t1_contexts(step):
    saved = read(source("T1", step))
    calls = {(c["problem"], c["action"]): c for c in saved_calls(saved, "T1")}
    replay = read(REPLAY / f"T1_update_{step}.json")
    return saved, [(entry, calls[entry["problem"], entry["action"]]) for entry in replay["worst_contexts"]]


def policy(step, task, dtype=None, model=None):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    if model is None:
        model = load_policy(BASE, "cuda", dtype).eval()
    if previous := adapter(task, step - 1):
        set_peft_model_state_dict(model, load_file(previous / "adapter_model.safetensors"))
    return model


def difference(call, value):
    import torch

    return (value - torch.as_tensor(call["sample_logprobs"], device=value.device)).abs()


def full_replay():
    import torch

    model = None
    for step in (1, 2):
        for task in ("T1", "T2", "T4"):
            output = REPLAY / f"{task}_update_{step}.json"
            if output.is_file():
                continue
            started = monotonic()
            model = policy(step, task, model=model)
            load_seconds = monotonic() - started
            started = monotonic()
            saved = read(source(task, step))
            error_sum = tokens = prompts = forced_count = 0
            worst = []
            for call in saved_calls(saved, task):
                new = completion_logprobs(model, call["prompt_ids"], call["completion_ids"], call["temperature"])
                if forced := forced_card_tokens(call, task, saved["attempt_cap"]):
                    new[forced.start:forced.stop] = 0.0
                    forced_count += len(forced)
                errors = difference(call, new)
                delta, index = errors.max(dim=0)
                i = index.item()
                worst.append({"problem": call["problem"], "action": call["action"], "token_index": i,
                              "abs_delta": delta.item(), "saved_logprob": call["sample_logprobs"][i],
                              "hf_bfloat16_logprob": new[i].item()})
                error_sum += errors.sum().item()
                tokens += len(new)
                prompts += len(call["prompt_ids"])
            worst.sort(key=lambda row: -row["abs_delta"])
            if task == "T1":
                # T1's discrepancy was at the start of a sampled part, so compare distinct part contexts.
                worst_parts = [row for row in worst if row["action"].startswith("part:")]
            seconds = monotonic() - started
            write_json(output, {"task": task, "update": step, "actions": len(worst), "completion_tokens": tokens,
                                "prompt_tokens": prompts, "cached_prompt_tokens": 0, "forced_tokens": forced_count,
                                "mean_abs_delta": error_sum / tokens, "max_abs_delta": worst[0]["abs_delta"],
                                "worst_contexts": (worst_parts if task == "T1" else worst)[:2],
                                "load_seconds": load_seconds, "wall_seconds": seconds, "gpu_seconds": seconds,
                                "inference_stack": {"framework": "transformers", "transformers": version("transformers"),
                                                    "torch": version("torch"), "dtype": "bfloat16",
                                                    "attention": MODELS[BASE]["training_attention"],
                                                    "model_revision": MODELS[BASE]["revision"]}})
            print(output.relative_to(ROOT), flush=True)


def reference_dtype(dtype):
    import torch

    output = REPLAY / f"T1_dtype_{dtype}.json"
    if output.is_file():
        return
    use_pytorch_delta_rule()
    results = defaultdict(list)
    model = None
    for step in (1, 2):
        model = policy(step, "T1", getattr(torch, dtype), model)
        _, entries = t1_contexts(step)
        for entry, call in entries:
            values = completion_logprobs(model, call["prompt_ids"], call["completion_ids"], call["temperature"])
            results[step].append({"problem": call["problem"], "action": call["action"],
                                  "logprob": values[entry["token_index"]].item()})
    write_json(output, {"dtype": dtype, "delta_rule": "PyTorch reference", "updates": results})


def cache_check(step):
    output = REPLAY / f"T1_cache_update_{step}.json"
    if output.is_file():
        return
    saved, entries = t1_contexts(step)
    rows = {row["problem"]: row for row in saved["rows"]}
    problems = {item.id: item.policy_input() for item in load_problems("musique", "train") if item.id in rows}
    engine = qualified_engine(BASE, prefix_cache=True, max_context=40960, text_stops=True,
                              adapter_path=adapter("T1", step - 1), logprobs_mode="processed_logprobs")
    try:
        assert engine.stack == saved["inference_stack"]
        results = []
        for entry, call in entries:
            key, action, i = entry["problem"], entry["action"], entry["token_index"]
            row, item = rows[key], problems[key]
            position = next(a["position"] for a in row["attempts"] if a["action"] == action)
            part = Part(**row["parts"][position])
            evidence = tuple(share for share in item.policy_evidence(4) if share)[position]
            text = part_prompt(item, row["plan_text"], part, evidence)
            formatted = engine.input_ids(request(key, "A28", action, text, 1))
            target = call["completion_ids"][i]
            q = request(key, "A28", action, "", 1, input_ids=call["prompt_ids"] + call["completion_ids"][:i],
                        logprob_token_ids=(target,), temperature=call["temperature"])
            assert engine.reset_cache()
            cold = engine.generate([q])[0]
            warm = engine.generate([q])[0]
            measurements = []
            for measured in (cold, warm):
                counts = {k: measured[k] for k in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens",
                                                  "wall_seconds", "gpu_seconds")}
                measurements.append({**counts, "logprob": measured["token_logprobs"][0][target]})
            results.append({**entry, "chat_template_ids_match": formatted == call["prompt_ids"],
                            "chat_suffix_special_ids": [t for t in formatted[-16:]
                                                         if t in engine.tokenizer.all_special_ids],
                            "saved_cached_prompt_tokens": call["cached_prompt_tokens"],
                            "cache_cold": measurements[0], "cache_warm": measurements[1]})
        write_json(output, {"update": step, "contexts": results, "inference_stack": engine.stack,
                            "logits_processors": engine.stack.get("logits_processors", []),
                            "load_seconds": engine.load_seconds})
    finally:
        engine.close()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("base", choices=(BASE,))
    args.add_argument("phase", choices=("all", "full", "bfloat16", "float32", "cache1", "cache2"))
    phase = args.parse_args().phase
    if phase == "all":
        for part in ("full", "cache1", "cache2", "bfloat16", "float32"):
            subprocess_run([sys.executable, "-u", "-m", "swarm.ours_v2_replay", BASE, part], cwd=ROOT, check=True)
        return
    if phase.startswith("cache"):
        cache_check(int(phase[-1]))
        return
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 76_000_000_000 / total))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        if phase == "full":
            full_replay()
        else:
            reference_dtype(phase)


if __name__ == "__main__":
    guarded(main)
