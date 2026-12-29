"""Run one training update in an isolated process inside the GPU lock."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from time import monotonic

from .policy import load_policy
from .runtime import MODELS, ROOT, SEED, guarded, write_json
from .training import Action, update


def train(model, actions, destination, previous, lr, seed, judge_targets, save_optimizer=True):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    start = monotonic()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 76_000_000_000 / total), 0)
    policy = load_policy(model, "cuda")
    if previous:
        set_peft_model_state_dict(policy, load_file(previous / "adapter_model.safetensors"))
    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=lr)
    running_stats = {}
    if previous:
        optimizer.load_state_dict(torch.load(previous / "optimizer.pt", weights_only=True))
        stats = json.loads((previous / "step.json").read_text()).get("running_advantage_stats", [])
        running_stats = {(turn, agent): (n, center, m2) for turn, agent, n, center, m2 in stats}
    load_seconds = monotonic() - start
    result = update(policy, optimizer, actions, judge_targets=judge_targets, running_stats=running_stats)
    destination.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(destination, safe_serialization=True)
    if save_optimizer:
        torch.save(optimizer.state_dict(), destination / "optimizer.pt")
    write_json(destination / "step.json", {
        **result, "model": model, "model_revision": MODELS[model]["revision"],
        "attention": MODELS[model]["training_attention"], "dtype": "bfloat16", "seed": seed,
        "learning_rate": lr, "seconds_in_step_process": monotonic() - start, "load_seconds": load_seconds,
        "versions": {package: importlib.metadata.version(package)
                     for package in ("torch", "transformers", "peft", "flash-linear-attention")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("actions", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--judge-targets", type=Path)
    parser.add_argument("--skip-optimizer-state", action="store_true")
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    assert (ROOT / "results/preflight" / f"{args.model}.json").is_file()
    rows = json.loads(args.actions.read_text())
    actions = [Action(row["call"], row["reward"],
                      tuple(tuple(key) if isinstance(key, list) else key for key in row["group"]),
                      tuple(row["fallback"]) if row.get("fallback") is not None else None,
                      row.get("direct_advantage", False), row.get("outcome_offset", 0.0)) for row in rows]
    judge_targets = json.loads(args.judge_targets.read_text()) if args.judge_targets else []
    train(args.model, actions, args.destination, args.previous, args.learning_rate, args.seed, judge_targets,
          save_optimizer=not args.skip_optimizer_state)


if __name__ == "__main__":
    guarded(main)
