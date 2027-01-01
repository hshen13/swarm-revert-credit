"""Clean MuSiQue experiment isolated from earlier training and evaluation.

Run as python -m swarm.clean_train {check,smoke,train} ARM SEED --split ... .
Only training records are opened. Smoke generates one *training* group.
Evaluation is a separate job and never informs checkpoint selection.
"""
import argparse
import hashlib
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from time import monotonic

from .runtime import ROOT, MODEL_CATALOG, SEED, guarded, write_json
from .tasks import Problem, stable_seed
from .scoring import qa_normalize, score_problem
from . import ours_a12 as a12
from . import ours_a19_train as a19
from . import ours_a22 as a22
from . import ours_a24 as a24
from . import ours_a25_train as a25
from .ours_v3 import read

NAME = "clean_train"
ARMS = ("S", "F-CS", "F-GS", "BL-SHARP", "BL-CCPO", "BL-LEAD-8")
BASE = "qwen35_9b"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
N_UPDATES, N_STEPS, GROUP, WIDTH = 8, 8, 4, 16
RAW = ROOT / "data/raw/musique_train.jsonl"
ADAPTER_TEST = ROOT / "results/adapter_a42" / BASE / "summary.json"


def require(test, error):
    if not test:
        raise ValueError(error)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def stepslice(train, step):
    require(1 <= step <= N_UPDATES, "Unknown update")
    return train[(step - 1) * 16:step * 16]


def split_keys(split):
    groups = []
    for name, n in (("train", 128), ("dev", 50), ("held", 300)):
        ids = split[name]
        require(isinstance(ids, list) and len(ids) == n and
                all(isinstance(k, str) and k.startswith("musique:") for k in ids), "Invalid split " + name)
        groups.extend(ids)
    require(len(groups) == len(set(groups)), "Overlapping IDs")
    return split["train"]


def training_items(ids, path=RAW):
    selected, found = set(ids), {}
    with path.open(encoding="utf8") as f:
        for line in f:
            q = json.loads(line)
            k = "musique:" + q["id"]
            if k not in selected:
                continue
            require(k not in found and q["answerable"], "Duplicate or unanswerable training record")
            evidence = tuple(p["title"] + "\n" + p["paragraph_text"] for p in q["paragraphs"])
            aliases = tuple(dict.fromkeys([q["answer"], *q["answer_aliases"]]))
            problem = Problem(k, "T1", "train", q["question"], aliases, evidence, supporting=(), reference=None)
            require(not problem.policy_input().supporting and all(isinstance(a, str) for a in aliases),
                    "Role separation failed")
            found[k] = problem
    require(set(found) == selected, "Training IDs missing from raw train file")
    require(len({qa_normalize(q.question) for q in found.values()}) == len(found), "Repeated training question")
    return {k: found[k] for k in ids}


def inputs(arm, seed, split_path):
    require(os.getenv("VLLM_USE_V2_MODEL_RUNNER")=="0", "Pin vLLM V1 including alias scoring workers")
    require(__debug__ and SEED == 20261126, "Use unoptimized interpreter and frozen base seed")
    require(BASE == a19.QWEN and MODEL_CATALOG[BASE]["revision"] == REVISION, "Unexpected base")
    require(read(ADAPTER_TEST)["passed"], "Check adapter qualification")
    train = split_keys(read(split_path))
    train_plan = read(a19.stage_d.PLAN)
    require(train_plan["learning_rate"] == 2e-5 and a19.UPDATES == N_UPDATES and a22.STEPS == N_STEPS,
            "Optimizer settings changed")
    paths = [a19.stage_d.PLAN, a19.stage_d.VALUE_PLAN, ROOT / "plan/models.json",
             ROOT / "plan/a27_models.json", ADAPTER_TEST, RAW]
    config = {
        "schema": 2, "base": BASE, "base_revision": REVISION, "arm": arm,
        "deterministic_optimization": True, "python_hash_seed": 0, "cublas_workspace": ":4096:8",
        "seed_index": seed, "seed_offset": (seed - 1) * 1000, "base_seed": SEED,
        "split_sha256": digest(split_path), "ordered_train_digest": fingerprint(train),
        "initial_board": [], "allocation": "one shuffle, no support labels", "updates": N_UPDATES,
        "optimizer_steps_per_update": N_STEPS, "questions_per_update": 16,
        "rollouts_per_question": GROUP, "width": WIDTH, "temperature": 0.7,
        "lr": train_plan["learning_rate"], "padding": "right", "reader_cap": 32, "answerer_cap": 16,
        "inputs": {str(p.relative_to(ROOT)): digest(p) for p in paths},
        "code": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                 if not p.name.startswith("clean_") or p.name == "clean_train.py"},
    }
    return config, training_items(train)


def ensure_scope(path):
    require(path.is_absolute() and path.resolve() == path and ROOT in path.parents,
            "Refusing output outside the isolated clean experiment")
    return path


def verify_rows(rows, items, step, offset):
    require([(r["problem"], r["replicate"]) for r in rows] ==
            [(k, j) for k in items for j in range(GROUP)], "Wrong tasks or replicates")
    calls = set()
    for row in rows:
        q = items[row["problem"]]
        episode = f"I8:C:train:{step}:{WIDTH}:{q.id}:{row['replicate']}"
        require(row["width"] == WIDTH and row["episode"] == episode and not row["waves"][0]["board_before"],
                "Rollout mismatch or injected card")
        require(tuple(score_problem(row["answer"], q)) == (row["em"], row["f1"]), "Reward mismatch")
        hands = q.policy_input().policy_evidence_indices(WIDTH)
        require([w["reader"] for w in row["waves"][0]["readers"]] == list(range(WIDTH)),
                "Missing first-wave readers")
        for wave in row["waves"]:
            if wave["answerer"] is not None:
                require(len(wave["answerer_samples"]) == 1, "Unexpected answerer samples")
            for w in wave["readers"]:
                hand = hands[w["reader"]]
                require(w["reader"] == w["share"] and
                        len("\n\n".join(q.evidence[p] for p in hand)) == w["share_chars"] and
                        (not w["posted"] or w["card"]["paragraph"] in hand), "Mismatched evidence")
        for c in a19.stage_d.all_calls(row):
            key = a24.call_key(c)
            require(key not in calls and c["seed"] == stable_seed(SEED, episode, c["action"]) + offset,
                    "Duplicate or wrong sampling seed")
            require(c["temperature"] == 0.7 and c["cap"] == (16 if ":answerer" in c["action"] else 32),
                    "Sampling settings changed")
            calls.add(key)


class AuditRollouts:
    def __init__(self, engine, step):
        self.engine, self.step = engine, step
        self.count = 0

    def generate(self, requests):
        expected = self.step > 1
        tag = self.engine.lora
        require((tag is not None)==expected and (not expected or tag.lora_int_id==self.step-1),
                "Incorrect rollout checkpoint version")
        require(all(r.adapter for r in requests), "Factual call bypasses policy")
        results = self.engine.generate(requests)
        require(len(requests)==len(results) and all(r["adapter"]==expected for r in results),
                "Adapter not applied as requested")
        self.count += len(results)
        return results


def collect(engine, items, folder, step, offset):
    path = folder / "rollout.json"
    batches = [folder / "batches" / f"{i:02d}.json" for i in range(len(items))]
    if not path.exists():
        rows, elapsed = [], 0.0
        for item, partial in zip(items.values(), batches, strict=True):
            if not partial.exists():
                t0 = monotonic()
                # Give the sampler no gold aliases, reference or support labels.
                blind = replace(item, answers=())
                indexed = [(blind, j, dict(label=f"C:train:{step}", replay=True, train_answerer=True,
                                           answerer_samples=1, triggered_relay=True, initial_board=(),
                                           score_outcome=False)) for j in range(GROUP)]
                checked = AuditRollouts(engine, step)
                group = a19.run_batch(checked, indexed, WIDTH, seed_offset=offset)
                for row in group:
                    row["em"], row["f1"] = score_problem(row["answer"], item)
                write_json(partial, {"rows": group, "gpu_seconds": monotonic() - t0,
                                     "calls_checked":checked.count,"serving_step":step-1})
            block = read(partial)
            require(block["serving_step"]==step-1 and block["calls_checked"]==sum(
                1 for r in block["rows"] for c in a19.stage_d.all_calls(r)), "Bad rollout adapter audit")
            rows.extend(block["rows"])
            elapsed += block["gpu_seconds"]
        verify_rows(rows, items, step, offset)
        calls = [c for row in rows for c in a19.stage_d.all_calls(row)]
        write_json(path, {"rows": rows, "group_size": GROUP, "seed_offset": offset,
                          "serving_step":step-1, "calls_checked":len(calls), "model_runner":"v1",
                          "injection_chosen": [], "injected": [], "gpu_seconds": elapsed,
                          "wall_seconds": elapsed, "inference_stack": engine.stack,
                          **{k: sum(c[k] for c in calls) for k in a19.TOKEN_FIELDS}})
    rollout = read(path)
    require(rollout["serving_step"]==step-1 and rollout["model_runner"]=="v1"
            and rollout["calls_checked"]==sum(1 for r in rollout["rows"] for c in a19.stage_d.all_calls(r)),
            "Unaudited rollout")
    require(not rollout["injected"] and not rollout["injection_chosen"] and rollout["seed_offset"] == offset,
            "Unexpected injection or seed offset")
    verify_rows(rollout["rows"], items, step, offset)
    for partial in batches:
        partial.unlink(missing_ok=True)
    return rollout


def right_parity(trainer, rows, folder):
    # Historical A12 only measured right if left failed. Compare explicitly.
    import torch
    from .policy import completion_logprobs

    policy, _, _, pad = trainer
    samples = [(w["call"], None) for r in rows for _, w in a19.stage_d.reader_writes(r)
               if w["call"]["completion_ids"]][:64]
    require(len(samples) == 64, "Insufficient reader calls for right-padding check")
    errors, padded = [], 0
    with torch.no_grad():
        for batch in a12.training_replay_batches(BASE, samples):
            lengths = [len(c["prompt_ids"]) + len(c["completion_ids"]) for c, _ in batch]
            padded += sum(n < max(lengths) for n in lengths)
            expected = torch.cat([completion_logprobs(policy, c["prompt_ids"], c["completion_ids"], c["temperature"])
                                  for c, _ in batch])
            values, valid = a12.replay(policy, batch, pad, "right")
            errors.append((values[valid] - expected).abs().cpu())
    delta = a12.distribution(torch.cat(errors).numpy())
    result = {"outputs": len(samples), "padded": padded, "limit": a12.PAD_LIMIT, "right": delta,
              "passed": bool(padded and delta["mean"] <= a12.PAD_LIMIT)}
    write_json(folder / "padding.json", result)
    print(json.dumps({"padding": result}), flush=True)
    require(result["passed"], "Right padding failed the token log-probability parity gate")


class SoloSeedOffset:
    """Only CCPO's additional empty-board answer uses a wave-one answerer."""
    def __init__(self, engine, offset):
        self.engine, self.offset = engine, offset

    def generate(self, requests):
        return self.engine.generate([replace(r, seed=r.seed + self.offset)
                                     if r.action == "wave:1:answerer" else r for r in requests])


def baseline(arm, engine, rows, items, folder, step, previous, offset):
    if arm == "BL-LEAD-8":
        judged = a19.lead.judge_rollouts(engine, items, rows, folder)
        credit = {k: judged[k] for k in (*a19.TOKEN_FIELDS, "gpu_seconds", "wall_seconds")}
        credit.update(judge_calls=len(judged["calls"]),
                      parsable_judges=sum(c["parsable"] for c in judged["calls"]))
        actions = a19.lead.actions(rows, judged["labels"], (step - 1) / (N_UPDATES - 1))
        return a19.PolicyBatch(actions, len(rows), 0.001, True), credit
    require(arm in ("BL-SHARP", "BL-CCPO"), "Unknown baseline")
    solo = arm == "BL-CCPO"
    outcomes, credit = a19.ablation.measure(SoloSeedOffset(engine, offset) if solo else engine,
                                           items, rows, folder, solo=solo, seed_offset=offset)
    require(set(outcomes) == {r["episode"] for r in rows} and
            all(len(result["removed"]) == WIDTH and (result["solo"] is not None) == solo
                for result in outcomes.values()), "Incomplete ablations")
    if solo:
        history = previous["credit"]["history"] if previous else {}
        actions, credit["history"] = a19.ablation.ccpo_actions(rows, outcomes, history)
    else:
        actions = a19.ablation.sharp_actions(rows, outcomes)
    return a19.PolicyBatch(actions, len(rows)), credit


def optimize(trainer, batch, rows, folder):
    import torch
    require(torch.are_deterministic_algorithms_enabled() and
            not torch.is_deterministic_algorithms_warn_only_enabled(), "Deterministic PPO required")
    # Common A24 replay, optimizer and divisor. Only LEAD's KL needs zero-weight terms.
    outputs, shards = a24.partition(rows, batch.actions)
    require(all(o["factual"] for o in outputs), "Synthetic actions in factual policy update")
    write_json(folder / "advantages.json", {"outputs": outputs})
    if not batch.kl_coefficient:
        shards = [(tasks, [(call, w) for call, w in group if call["completion_ids"] and
                           (any(w) if isinstance(w, tuple) else w)]) for tasks, group in shards]
    require(len(shards) == 4 and all(len(tasks) == 4 for tasks, _ in shards), "Wrong minibatches")
    return a24.train_policy(trainer, "right", batch, shards)


def check_steps(details, keys):
    expected = [(epoch, keys[i:i + 4]) for epoch in (1, 2) for i in range(0, 16, 4)]
    require(len(details) == N_STEPS and [(s["epoch"], s["tasks"]) for s in details] == expected,
            "Unequal update schedule")
    require(all(math.isfinite(s["gradient_norm"]) and math.isfinite(s["loss"]) for s in details),
            "Non-finite update")


def checkpoint_files(step):
    return ["adapter_config.json", "adapter_model.safetensors"] + (["optimizer.pt"] if step < N_UPDATES else [])


def trainer_signature(trainer, done):
    """Hash parameters and Adam moments by name, independent of archive layout."""
    import torch
    policy, optimizer, parameters, _ = trainer
    named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    require(len(named) == 256 and len(optimizer.param_groups) == 1 and
            all(p is q and p is r for (_, p), q, r in zip(named, parameters,
                optimizer.param_groups[0]["params"], strict=True)), "Parameter group/order drift")
    weights = hashlib.sha256()
    moments = hashlib.sha256()
    for name, p in named:
        weights.update(name.encode())
        weights.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        state = optimizer.state.get(p, {})
        require(bool(state) == bool(done), "Adam state missing or premature")
        if done:
            require(set(state) == {"step", "exp_avg", "exp_avg_sq"} and
                    int(state["step"].item()) == done * N_STEPS, "Adam step or moment keys changed")
            for k in sorted(state):
                moments.update((name + "/" + k).encode())
                moments.update(state[k].detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return {"weights": weights.hexdigest(), "moments": moments.hexdigest(),
            "parameters": len(named), "steps": done * N_STEPS}


def save_checkpoint(trainer, target, step):
    import torch
    from safetensors import safe_open

    # A summary is committed only after a successful readback. An interrupted
    # export is overwritten from the previous committed optimizer on retry.
    ensure_scope(target).mkdir(parents=True, exist_ok=True)
    trainer[0].save_pretrained(target, safe_serialization=True)
    if step < N_UPDATES:
        torch.save(trainer[1].state_dict(), target / "optimizer.pt")
        state = torch.load(target / "optimizer.pt", map_location="cpu", weights_only=True)
        require(state["state"] and max(float(s["step"]) for s in state["state"].values()) == step * N_STEPS,
                "Optimizer state did not advance")
        del state
    adapter = read(target / "adapter_config.json")
    require(adapter["r"] == 16 and adapter["lora_alpha"] == 32 and adapter["lora_dropout"] == 0,
            "LoRA settings changed")
    with safe_open(target / "adapter_model.safetensors", framework="pt") as f:
        keys = list(f.keys())
        require(keys and all(torch.isfinite(f.get_tensor(k)).all().item() for k in keys), "Bad adapter weights")
    return {name: digest(target / name) for name in checkpoint_files(step)}


def verify_checkpoint(checkpoints, summary):
    step = summary["step"]
    target = ensure_scope(checkpoints / f"update_{step}")
    require(summary["checkpoint"] == {name: digest(target / name) for name in checkpoint_files(step)},
            "Checkpoint changed")


def prune(checkpoints, done):
    for i in range(1, done):
        for name in ("optimizer.pt", "adapter_model.safetensors", "vllm/adapter_model.safetensors"):
            ensure_scope(checkpoints / f"update_{i}" / name).unlink(missing_ok=True)


def completed(dest, checkpoints, config, keys):
    prev = None
    for i in range(1, N_UPDATES + 1):
        folder = dest / f"update_{i}"
        path = folder / "summary.json"
        if not path.exists():
            continue
        summary = read(path)
        require(i == 1 + (prev["step"] if prev else 0) and summary["step"] == i
                and summary["config_digest"] == fingerprint(config), "Unmatched summary")
        check_steps(summary["optimizer_steps"], stepslice(keys, i))
        for name, expected in summary["files"].items():
            require(digest(folder / name) == expected, f"Training artifact changed: {path}, {name}")
        prev = summary
    if prev:
        verify_checkpoint(checkpoints, prev)
    return prev


def update(trainer, config, items, step, dest, checkpoints, previous, smoke):
    import torch
    started = monotonic()
    before = trainer_signature(trainer, step - 1)
    require(not previous or before == previous["after"], "Checkpoint state mismatch before update")
    if step == 1:
        require(before["weights"] == "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71",
                "Initial parameter tensors differ from the fixed seed calibration")
    arm, offset = config["arm"], config["seed_offset"]
    folder = ensure_scope(dest / f"update_{step}")
    previous_path = checkpoints / f"update_{step - 1}" if previous else None
    export = a19.qwen_serving_adapter(previous_path) if previous else None
    print(f"{dest.name} update {step} rollout", flush=True)
    engine = a19.resident_engine(BASE, training=True, async_scheduling=False, logits_processors=[a19.PROCESSOR])
    try:
        if export:
            a19.select_adapter(engine, export, step - 1)
        tokenizer = engine.tokenizer
        rollout = collect(engine, items, folder, step, offset)
        rows = rollout["rows"]
        if not smoke and arm.startswith("BL-"):
            print(f"{dest.name} update {step} baseline credit", flush=True)
            batch, credit = baseline(arm, engine, rows, items, folder, step, previous, offset)
    finally:
        engine.close()
        del engine
        torch.cuda.empty_cache()
    if step == 1:
        right_parity(trainer, rows, folder)
    if smoke:
        return
    if not arm.startswith("BL-"):
        print(f"{dest.name} update {step} board credit", flush=True)
        weights, credit = a25.prepare_credit(arm, tokenizer, trainer, rows, items, export, folder,
                                             card_only=arm == "F-CS")
        batch = a19.PolicyBatch([entry for group in weights.values() for entry in group], len(rows))
    print(f"{dest.name} update {step} optimizer", flush=True)
    prior_det = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prior_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    try:
        result = optimize(trainer, batch, rows, folder)
    finally:
        torch.use_deterministic_algorithms(prior_det, warn_only=prior_warn)
        torch.backends.cudnn.benchmark = prior_benchmark
    after = trainer_signature(trainer, step)
    check_steps(result["optimizer_steps"], list(items))
    checkpoint = save_checkpoint(trainer, checkpoints / f"update_{step}", step)
    files = ["rollout.json", "advantages.json"]
    if step == 1:
        files.append("padding.json")
    if not arm.startswith("BL-"):
        files.append("scores.json")
    elif arm == "BL-LEAD-8":
        files.append("lead_judges.json")
    else:
        files.extend(f"ablations/{i:02d}.json" for i in range(0, len(rows), GROUP))
    summary = {"arm": arm, "seed_index": config["seed_index"], "step": step,
               "config_digest": fingerprint(config), "checkpoint": checkpoint, "before": before, "after": after,
               "questions": list(items), "rollouts": len(rows), "credit": credit,
               "rollout_cost": {k: rollout[k] for k in (*a19.TOKEN_FIELDS, "gpu_seconds")},
               "optimizer_steps": result["optimizer_steps"], "old_policy_scoring": result["old_policy_scoring"],
               "files": {name: digest(folder / name) for name in files}, "elapsed_this_attempt": monotonic() - started}
    verify_checkpoint(checkpoints, summary)
    write_json(folder / "summary.json", summary)
    print(json.dumps({"run": dest.name, "step": step, "seconds": summary["elapsed_this_attempt"]}), flush=True)
    return summary


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train", "smoke"))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    parser.add_argument("--split", type=Path, default=ROOT / "plan/clean/split.json")
    parser.add_argument("--seconds", type=int, default=6300)
    parser.add_argument("--max-updates", type=int, default=N_UPDATES, choices=range(1, N_UPDATES + 1))
    args = parser.parse_args()
    deadline = monotonic() + args.seconds
    require(args.seconds > 0, "Bad lease duration")
    config, items = inputs(args.arm, args.seed, args.split)
    keys = list(items)
    smoke = args.mode == "smoke"
    name = "clean_smoke" if smoke else NAME
    run = f"{args.arm}-s{args.seed}"
    dest = ensure_scope(ROOT / "results" / name / run)
    checkpoints = ensure_scope(ROOT / "adapters" / name / run)
    cfg = dest / "config.json"
    if cfg.exists():
        require(read(cfg) == config, "Run configuration changed")
    else:
        require(not checkpoints.exists() and not (dest / "update_1").exists(), "Untracked training state")
    if args.mode == "check":
        prior = completed(dest, checkpoints, config, keys)
        print(json.dumps({"run": run, "completed_updates": prior["step"] if prior else 0,
                          "config_digest": fingerprint(config), "split_sha256": config["split_sha256"]}), flush=True)
        return
    require(os.environ.get("PYTHONHASHSEED")=="0" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8",
            "Set PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting training")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not cfg.exists():
            write_json(cfg, config)
        require(read(cfg) == config, "Run configuration changed")
        prior = completed(dest, checkpoints, config, keys)
        done = prior["step"] if prior else 0
        prune(checkpoints, done)
        if done >= args.max_updates:
            return
        trainer = a19.load_trainer(BASE, checkpoints / f"update_{done}" if done else None)
        for step in range(done + 1, args.max_updates + 1):
            if monotonic() + (prior["elapsed_this_attempt"] + 120 if step > done + 1 else 0) >= deadline:
                print(json.dumps({"run": run, "completed_updates": step - 1, "paused": True}), flush=True)
                return
            ids = stepslice(keys, step)[:1 if smoke else None]
            prior = update(trainer, config, {k: items[k] for k in ids}, step, dest, checkpoints, prior, smoke)
            if smoke:
                return
            prune(checkpoints, step)


if __name__ == "__main__":
    guarded(main)

