"""Collect two I6 rollout batches and update the shared LoRA and outcome head."""
import argparse
from functools import lru_cache, partial
from itertools import islice
from subprocess import run as subprocess_run
import sys
from time import monotonic

from .derived_setup import read
from .ours_v2 import CARD_CAPS, CARD_CLOSE, OUT, WIDTH, CardStop, read_caps, rollout, score_rows
from .ours_v2_metrics import advantage_rows, fits_data
from .policy import completion_logprobs, load_policy
from .runtime import MODELS, ROOT, SEED, guarded, snapshot, write_json
from .smoke import qualified_engine
from .tasks import ARXIVMATH_TRAINING, load_problems
from .training import ppo_loss

BASE = "qwen35_9b"
TRAIN = OUT / "training"
ADAPTERS = ROOT / "adapters/smoke_v2" / BASE
TRAIN_TASKS = {"T1": ("musique", 32, 50), "T2": (ARXIVMATH_TRAINING, 16, 30), "T4": ("apps", 16, 0)}


def adapter(task, step):
    return ADAPTERS / task / f"update_{step}" if step > 0 else None


def generate(path, problems, checkpoint, run, dataset):
    if path.exists():
        return
    per_turn, merge, cap_source = read_caps(BASE, dataset)
    processors = ["swarm.ours_v2_card_stop:CardLimitProcessor"] if per_turn > CARD_CAPS[problems[0].task] else None
    engine = qualified_engine(BASE, prefix_cache=True, max_context=40960, text_stops=True,
                              adapter_path=checkpoint, logprobs_mode="processed_logprobs", logits_processors=processors)
    try:
        rows, seconds, labels = rollout(engine, problems, per_turn, merge, run, compare=False, judge_limit=0)
        score_rows(rows, problems, BASE, path)
        write_json(path, {
            "rows": rows, "width": WIDTH, "phase_seconds": seconds, "load_seconds": engine.load_seconds,
            "attempt_cap": per_turn, "merge_cap": merge, "cap_source": cap_source, "labels": labels,
            "adapter": str(checkpoint.relative_to(ROOT)) if checkpoint else None, "inference_stack": engine.stack,
        })
    finally:
        engine.close()


def collect(task, step):
    dataset, count, _ = TRAIN_TASKS[task]
    path = TRAIN / task / f"update_{step}" / "rollout.json"
    if not path.is_file():
        start = count * (step - 1)
        problems = list(islice(load_problems(dataset, "train"), start, start + count))
        assert len(problems) == count
        generate(path, problems, adapter(task, step - 1), f"S5:{task}:train:{step}", dataset)


def learning_rate():
    selected = ROOT / "plan/pilot/learning_rate.json"
    source = selected if selected.is_file() else ROOT / "adapters/smoke" / BASE / "musique/R2/update_1/step.json"
    return read(source)["learning_rate"], str(source.relative_to(ROOT))


@lru_cache(maxsize=1)
def card_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot(BASE), local_files_only=True)
    decode_piece = lru_cache(maxsize=8192)(lambda token: tokenizer.decode(token, skip_special_tokens=False))
    return decode_piece, tokenizer.encode(CARD_CLOSE, add_special_tokens=False)


def forced_card_tokens(call, task, attempt_cap):
    limit = CARD_CAPS[task]
    if attempt_cap <= limit or not call["action"].startswith("part:"):
        return range(0)
    decode_piece, closing = card_tokenizer()
    ids = call["completion_ids"]
    start = CardStop(decode_piece, closing, limit).first_forced_position(ids)
    if start is None or start >= len(ids):
        return range(0)
    end = min(len(ids), start + len(closing))
    if ids[start:end] != closing[:end - start]:
        raise ValueError("Saved attempt disagrees with the card-closing processor")
    return range(start, end)


def train(task, step, rollout_path=None):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    case = TRAIN / task / f"update_{step}"
    destination = adapter(task, step)
    if (case / "summary.json").is_file():
        return
    started = monotonic()
    torch.manual_seed(SEED + step)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 76_000_000_000 / total))
    saved = read(rollout_path or case / "rollout.json")
    rows = saved["rows"]
    forced_tokens = partial(forced_card_tokens, task=task, attempt_cap=saved["attempt_cap"])
    # Transformers only checkpoints decoder activations in training mode.
    # The pinned Qwen attention and shared LoRA both use zero dropout.
    policy = load_policy(BASE, "cuda").train()
    previous = adapter(task, step - 1)
    if previous:
        set_peft_model_state_dict(policy, load_file(previous / "adapter_model.safetensors"))
        critic = read(previous / "head.json")
    else:
        critic = read(OUT / "offline" / f"{BASE}_{task}.json")["fit"]
    rate, rate_source = learning_rate() if not previous else (critic["learning_rate"], critic["learning_rate_source"])
    parameters = [p for p in policy.parameters() if p.requires_grad]
    head = torch.nn.Parameter(torch.tensor([*critic["weights"], critic["merge_logit"]], device=policy.device,
                                           dtype=torch.float64))
    optimizer = torch.optim.AdamW([*parameters, head], lr=rate)
    if previous:
        optimizer.load_state_dict(torch.load(previous / "optimizer.pt", weights_only=True))
    load_seconds = monotonic() - started

    data, centers = advantage_rows(rows, critic)
    actions = []
    outcome_total = sum(row["merge"]["em"] for row in rows)
    for row, advantages in zip(rows, data, strict=True):
        calls = {call["action"]: call for phase in row["phases"].values() for call in phase}
        residual = advantages["residual"]
        for index, attempt in enumerate(row["attempts"]):
            value = residual + advantages["own"].get(index, 0.0)
            actions.extend((calls[action], value) for action in attempt.get("actions", [attempt["action"]]))
        if task != "T1":
            y = row["merge"]["em"]
            plan_advantage = y - (outcome_total - y) / (len(rows) - 1)
            actions.extend((call, plan_advantage) for call in row["phases"].get("plan", ()))
        actions.append((calls["merge"], residual))

    torch.cuda.reset_peak_memory_stats()
    training_started = monotonic()
    optimizer.zero_grad(set_to_none=True)
    policy_loss = 0.0
    max_error = 0.0
    token_error = 0.0
    tokens = 0
    forced_count = 0
    worst = None
    for call, advantage in actions:
        if not call["completion_ids"]:
            continue
        old = torch.tensor(call["sample_logprobs"], dtype=torch.float32, device=policy.device)
        new = completion_logprobs(policy, call["prompt_ids"], call["completion_ids"], call["temperature"])
        if forced := forced_tokens(call):
            # Each forced token has probability one under the served policy.
            new = torch.cat((new[:forced.start], new.new_zeros(len(forced)), new[forced.stop:]))
            forced_count += len(forced)
        differences = (new.detach() - old).abs()
        max_call_error = differences.max().item()
        if max_call_error > max_error:
            max_error = max_call_error
            worst = {"problem": call["problem"], "action": call["action"], "token_index": differences.argmax().item()}
        token_error += differences.sum().item()
        tokens += len(call["completion_ids"])
        contribution = ppo_loss(new, old, advantage).sum()
        if not torch.isfinite(contribution).item():
            raise ValueError("Non-finite token-summed PPO loss")
        contribution.backward()
        policy_loss += contribution.item()
        del old, new, differences, contribution
    features, mask, outcomes = (torch.from_numpy(x).to(policy.device) for x in fits_data(rows))
    log_success = (torch.nn.functional.logsigmoid(head[-1])
                   + (torch.nn.functional.logsigmoid(features @ head[:-1]) * mask).sum(dim=1))
    head_loss = -torch.where(outcomes.bool(), log_success, torch.log(-torch.expm1(log_success))).mean()
    if not torch.isfinite(head_loss).item():
        raise ValueError("Non-finite outcome head loss")
    head_loss.backward()
    policy_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if not torch.isfinite(head.grad).all().item():
        raise ValueError("Non-finite outcome head gradient")
    optimizer.step()
    torch.cuda.synchronize()
    update_seconds = monotonic() - training_started

    destination.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(destination, safe_serialization=True)
    torch.save(optimizer.state_dict(), destination / "optimizer.pt")
    fitted = head.detach().cpu()
    write_json(destination / "head.json", {
        "weights": fitted[:-1].tolist(), "merge_logit": fitted[-1].item(), "m": fitted[-1].sigmoid().item(),
        "learning_rate": rate, "learning_rate_source": rate_source,
    })
    write_json(case / "summary.json", {
        "task": task, "width": WIDTH, "update": step, "items": len(rows), "actions": len(actions), "trained_tokens": tokens,
        "prompt_tokens": sum(call["prompt_tokens"] for call, _ in actions), "cached_prompt_tokens": 0,
        "completion_tokens": tokens, "policy_loss_sum": policy_loss, "head_nll": head_loss.item(),
        "clip_range": 0.2, "advantage_coefficient": 1.0, "family_position_means": centers,
        "policy_grad_norm": policy_norm.item(), "max_abs_sampling_logprob_delta": max_error,
        "mean_abs_sampling_logprob_delta": token_error / tokens, "worst_logprob_delta": worst,
        "forced_card_tokens_replayed": forced_count,
        "loading_seconds": load_seconds, "wall_seconds": update_seconds, "gpu_seconds": update_seconds,
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(), "model_revision": MODELS[BASE]["revision"],
        "model_attention": MODELS[BASE]["training_attention"], "dtype": "bfloat16",
        "gradient_checkpointing": policy.is_gradient_checkpointing and policy.training,
        "learning_rate": rate, "learning_rate_source": rate_source,
        "adapter": str(destination.relative_to(ROOT)), "head": read(destination / "head.json"),
    })


def evaluate(task):
    dataset, _, skip = TRAIN_TASKS[task]
    path = TRAIN / task / "evaluation_16.json"
    if path.is_file():
        return
    problems = list(islice(load_problems(dataset, "dev"), skip, skip + 16))
    assert len(problems) == 16
    generate(path, problems, adapter(task, 2), f"S5:{task}:evaluation", dataset)


def link(task, step):
    for phase in ("collect", "update"):
        subprocess_run([sys.executable, "-u", "-m", "swarm.ours_v2_train", BASE, task, phase, str(step)],
                       cwd=ROOT, check=True)
    if step == 2:
        subprocess_run([sys.executable, "-u", "-m", "swarm.ours_v2_train", BASE, task, "evaluate", str(step)],
                       cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=(BASE,))
    parser.add_argument("task", choices=(*TRAIN_TASKS, "T5"))
    parser.add_argument("phase", choices=("link", "collect", "update", "evaluate"))
    parser.add_argument("step", type=int, choices=(1, 2))
    parser.add_argument("--rollout-path", type=type(TRAIN))
    args = parser.parse_args()
    if args.phase == "collect":
        collect(args.task, args.step)
    elif args.phase == "update":
        train(args.task, args.step, args.rollout_path)
    elif args.phase == "link":
        link(args.task, args.step)
    else:
        evaluate(args.task)


if __name__ == "__main__":
    guarded(main)
