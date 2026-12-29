"""Run the two registered Qwen3.8 training arms with separate serving and replay phases."""

from gc import collect as collect_garbage
from time import monotonic

from . import ours_a19_train as a19, ours_a22 as a22, ours_a24 as a24, ours_a27_fit as fit
from .ours_a12 import load_trainer, resident_engine, select_adapter
from .ours_a16 import PROCESSOR
from .ours_a33 import X4, X4_ADAPTERS, X4_BASE, X4_ENGINE_MEMORY, grid_update
from .ours_v3 import read, source
from .runtime import ROOT, snapshot, write_json


def prepare_ccpo_update(engine, step, folder, rollout):
    batch, credit = a19.prepare_policy_batch(engine, "BL-CCPO", step, folder.parent, rollout)
    outputs, shards = a24.partition(rollout["rows"], batch.actions)
    advantages = folder / "advantages.json"
    write_json(advantages, {"outputs": outputs})
    credit["advantages"] = source(advantages)
    return rollout, (batch, shards), credit


def collect_update(arm, step, checkpoint, fitted):
    from transformers import AutoTokenizer

    folder = X4 / "training" / arm / f"update_{step}"
    path = folder / "rollout.json"
    if arm == "BL-CCPO" and path.is_file() and (folder / "advantages.json").is_file():
        # The advantages are saved only after all counterfactual batches are on disk.
        return prepare_ccpo_update(None, step, folder, read(path))
    export = fit.serving_adapter(X4_BASE, checkpoint)
    if arm == "S" and path.is_file():
        rollout = read(path)
        tokenizer = AutoTokenizer.from_pretrained(snapshot(X4_BASE), local_files_only=True)
    else:
        engine = resident_engine(X4_BASE, training=True, memory=X4_ENGINE_MEMORY, async_scheduling=False,
                                 logits_processors=[PROCESSOR])
        try:
            select_adapter(engine, export, max(1, step - 1))
            rollout = a19.collect(engine, arm, step, out=X4 / "training")
            if arm == "BL-CCPO":
                return prepare_ccpo_update(engine, step, folder, rollout)
            tokenizer = engine.tokenizer
        finally:
            engine.close()
            del engine
    rows = rollout["rows"]
    items = {item.id: item for item in a19.stage_d.train_items(dict.fromkeys(row["problem"] for row in rows))}
    scores = a22.sync_scores(tokenizer, None, rows, items, export, folder, base=X4_BASE,
                             memory=fitted["settings"]["vllm_memory_fraction"], checkpoint=checkpoint)
    return rollout, a22.sync_weights(rows, items, scores), {
        "gpu_seconds": scores["scoring"]["gpu_seconds"], "removals": source(folder / "removals.json")}


def train(arm, seconds, fitted):
    import torch

    started = monotonic()
    finished = grid_update(X4, arm)
    initial = fit.ADAPTERS / X4_BASE / "update_0"
    output = X4 / "training" / arm
    checkpoints = X4_ADAPTERS / arm
    padding = read(ROOT / "results/train_a13" / a19.QWEN / "padding.json")
    assert padding["passed"]
    for step in range(finished + 1, a19.UPDATES + 1):
        checkpoint = checkpoints / f"update_{step - 1}" if step > 1 else initial
        if step > finished + 1:
            last = read(output / f"update_{step - 1}/summary.json")["training_gpu_seconds"]
            if monotonic() - started + last + 120 > seconds:
                return
        rollout, prepared, credit = collect_update(arm, step, checkpoint, fitted)
        collect_garbage()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        trainer = load_trainer(X4_BASE, checkpoint, resume_optimizer=step > 1)
        if arm == "S":
            steps, old = a22.learn(trainer, rollout["rows"], prepared, base=X4_BASE)
            update = {"optimizer_steps": steps, "old_policy_scoring": old,
                      "gpu_seconds": old["gpu_seconds"] + sum(row["gpu_seconds"] for row in steps)}
        else:
            batch, shards = prepared
            update = a24.train_policy(trainer, padding["selected"], batch, shards, base=X4_BASE)
        target = checkpoints / f"update_{step}"
        trainer[0].save_pretrained(target, safe_serialization=True)
        if step < a19.UPDATES:
            torch.save(trainer[1].state_dict(), target / "optimizer.pt")
        elapsed = rollout["gpu_seconds"] + credit["gpu_seconds"] + update["gpu_seconds"]
        folder = output / f"update_{step}"
        write_json(folder / "summary.json", {"arm": arm, "base": X4_BASE, "update": step, "credit": credit,
                   "optimizer_step": update, "rollout": source(folder / "rollout.json"),
                   "training_gpu_seconds": elapsed, "settings": fitted["settings"],
                   "peak_trainer_reserved_bytes": torch.cuda.max_memory_reserved()})
        print(f"Amendment 33 X4 {arm} update {step}: {len(update['optimizer_steps'])} optimizer steps, "
              f"{elapsed:.1f} training GPU s.", flush=True)
        if step > 1:
            (checkpoint / "optimizer.pt").unlink(missing_ok=True)
        del trainer
        collect_garbage()
        torch.cuda.empty_cache()
