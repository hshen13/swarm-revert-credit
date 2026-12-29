"""Run Amendment 10 reader training, evaluation, and the cached-model diagnostic."""
import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import islice
from math import floor
import random
from statistics import median
from subprocess import run
import sys
from time import monotonic

import numpy as np

from .ours_v3 import OUT as SMOKE, PLAN, episode_waves, problems, read, reference_request, reference_result, source
from .ours_v3_credit import BASES, OUT, audit_metrics, cluster_correlation, credit, fit_outcome, gold_labels, oracle, outcome_observations, rollout_signals
from .ours_v3_difference import stage_measurement, training_scores
from .ours_v2_train import learning_rate
from .runtime import MODELS, ROOT, SEED, guarded, snapshot, write_json
from .smoke import qualified_engine
from .tasks import load_problems, stable_seed
from .training import ppo_loss

ARMS = ("C1", "C0", "C4", "C2", "C3", "C0_imitation", "C3_imitation", "one_agent")
WIDTH, TASKS, ROLLOUTS, UPDATES = 16, 32, 4, 8
FROZEN = ROOT / "plan/credit_v3.json"


def adapter(base, arm, step):
    return ROOT / "adapters/credit_v3" / base / arm / f"update_{step}" if step else None


def task_batches():
    pool = [p.id for p in load_problems("musique", "train")]
    random.Random(stable_seed(SEED, "amendment-10", "task-order")).shuffle(pool)
    return [pool[k:k + TASKS] for k in range(0, TASKS * UPDATES, TASKS)]


def prepare():
    batches = task_batches()
    rate, rate_source = learning_rate()
    selected = {key for group in batches for key in group}
    items = {p.id: p for p in load_problems("musique", "train") if p.id in selected}
    assert len(items) == TASKS * UPDATES
    assert all(all(p.policy_input().policy_evidence(WIDTH)) for p in items.values())
    plan = {"tasks": batches, "evaluation_items": [p.id for p in problems()], "width": WIDTH,
                       "rollouts": ROLLOUTS, "training_data": source(ROOT / "data/musique/train.jsonl"),
                       "training_oracle": source(ROOT / "data/raw/musique_train.jsonl"), "smoke_plan": source(PLAN),
                       "outcome_prior": source(OUT / "outcome_prior.json"), "learning_rate": rate,
                       "learning_rate_source": source(ROOT / rate_source), "optimizer": "AdamW", "clip": 0.2}
    if FROZEN.is_file():
        assert read(FROZEN) == plan
    else:
        write_json(FROZEN, plan)


def request_options(request, replicate, use_adapter, logprobs):
    seed = request.seed if not replicate else stable_seed(request.seed, "replicate", replicate)
    return replace(request, seed=seed, episode=f"{request.episode}:g{replicate}", adapter=use_adapter,
                   logprobs=0 if logprobs else None)


def i7_batch(engine, indexed, prompts, *, collect=False):
    """Submit each wave across several independent episodes with the answerer frozen."""
    pending, rows = [], [None] * len(indexed)
    for index, (item, replicate) in enumerate(indexed):
        process = episode_waves(engine, item, WIDTH, prompts)
        pending.append((index, replicate, process, next(process)))
    while pending:
        requests = []
        for _, replicate, _, wave in pending:
            for request in wave:
                is_reader = ":reader:" in request.action
                requests.append(request_options(request, replicate, is_reader, collect and is_reader))
        responses = iter(engine.generate(requests))
        next_pending = []
        for index, replicate, process, wave in pending:
            try:
                next_pending.append((index, replicate, process, process.send(list(islice(responses, len(wave))))))
            except StopIteration as finished:
                rows[index] = finished.value
                rows[index]["replicate"] = replicate
        pending = next_pending
    return rows


def one_agent_batch(engine, base, indexed, plan, *, collect=False):
    requests = [request_options(reference_request(base, "default", item, plan), replicate, True, collect)
                for item, replicate in indexed]
    rows = []
    for (item, replicate), call in zip(indexed, engine.generate(requests), strict=True):
        row = reference_result("default", item, call)
        if collect:
            row["call"].update({key: call[key] for key in ("prompt_ids", "completion_ids", "sample_logprobs")})
        rows.append({**row, "replicate": replicate})
    return rows


def engine_for(base, checkpoint=None, *, collect=False):
    return qualified_engine(base, prefix_cache=True, max_context=40960, text_stops=True,
                            record_token_timing=True, adapter_path=checkpoint,
                            logprobs_mode="processed_logprobs" if collect else None)


def collect(base, arm, step):
    dest = OUT / base / arm / f"update_{step}"
    path = dest / "rollout.json"
    if path.is_file():
        return
    plan = read(PLAN)
    task_ids = read(FROZEN)["tasks"][step - 1]
    selected = set(task_ids)
    by_id = {p.id: p for p in load_problems("musique", "train") if p.id in selected}
    indexed = [(by_id[key], g) for key in task_ids for g in range(ROLLOUTS)]
    engine = engine_for(base, adapter(base, arm, step - 1), collect=True)
    try:
        start = monotonic()
        runner = (lambda batch: one_agent_batch(engine, base, batch, plan, collect=True)) if arm == "one_agent" else (
            lambda batch: i7_batch(engine, batch, plan["prompts"], collect=True))
        rows = []
        for offset in range(0, len(indexed), 8):
            chunk = dest / "batches" / f"{offset:03}.json"
            if chunk.is_file():
                rows.extend(read(chunk))
            else:
                batch = runner(indexed[offset:offset + 8])
                write_json(chunk, batch)
                rows.extend(batch)
        calls = [
            call for row in rows
            for call in ([row["call"]] if arm == "one_agent" else
                         [c for wave in row["waves"] for c in
                          ([r["call"] for r in wave["readers"]] + ([wave["answerer"]] if wave["answerer"] else []))])
        ]
        totals = {key: sum(call[key] for call in calls) for key in
                  ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}
        distinct = {}
        for key in task_ids:
            task_rows = [row for row in rows if row["problem"] == key]
            distinct[key] = {"answers": len({r["answer"] for r in task_rows}),
                             "outputs": len({r["call"]["text"] if arm == "one_agent" else
                                             tuple(a["call"]["text"] for w in r["waves"] for a in w["readers"])
                                             for r in task_rows})}
        seconds = monotonic() - start
        write_json(path, {"rows": rows, **totals, "gpu_seconds": seconds, "wall_seconds": seconds,
                          "load_seconds": engine.load_seconds, "distinct_by_task": distinct,
                          "inference_stack": engine.stack})
        print(f"{base} {arm} update {step} rollout: {seconds:.1f} s", flush=True)
    finally:
        engine.close()


def batches_for_replay(actions, token_budget=3584, max_actions=8):
    ordered = sorted(actions, key=lambda a: len(a[0]["prompt_ids"]) + len(a[0]["completion_ids"]), reverse=True)
    offset = 0
    while offset < len(ordered):
        call, _ = ordered[offset]
        length = len(call["prompt_ids"]) + len(call["completion_ids"])
        n = min(max_actions, max(1, token_budget // length))
        yield ordered[offset:offset + n]
        offset += n


def replay_batch(policy, batch, pad, *, entropy=False):
    import torch

    device = policy.device
    prompts = [c["prompt_ids"] for c, _ in batch]
    completions = [c["completion_ids"] for c, _ in batch]
    k = max(map(len, completions))
    maximum = max(len(p) + len(c) for p, c in zip(prompts, completions, strict=True))
    input_ids, attention, masks, targets, logp = [], [], [], [], []
    for prompt, completion, (call, _) in zip(prompts, completions, batch, strict=True):
        prefix = maximum - len(prompt) - len(completion)
        completion_pad = k - len(completion)
        input_ids.append([pad] * prefix + prompt + completion)
        attention.append([0] * prefix + [1] * (len(prompt) + len(completion)))
        masks.append([False] * completion_pad + [True] * len(completion))
        targets.append([pad] * completion_pad + completion)
        logp.append([0.0] * completion_pad + call["sample_logprobs"])
    ids = torch.tensor(input_ids, device=device)
    attention = torch.tensor(attention, device=device)
    positions = (attention.cumsum(-1) - 1).clamp_min(0)
    logits = policy(input_ids=ids, attention_mask=attention, position_ids=positions,
                    use_cache=False, logits_to_keep=k + 1).logits[:, :-1]
    temperatures = torch.tensor([call["temperature"] for call, _ in batch], device=device)
    logits = logits.float() / temperatures[:, None, None]
    labels = torch.tensor(targets, device=device)
    distribution = logits.log_softmax(dim=-1)
    new = distribution.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    result = new, torch.tensor(logp, device=device), torch.tensor(masks, device=device)
    if entropy:
        result += (-(distribution.exp() * distribution).sum(dim=-1),)
    return result


def fit_stage_b(base, arm, step):
    prior = read(OUT / "outcome_prior.json")[base]
    for earlier in range(1, step):
        path = OUT / base / arm / f"update_{earlier}" / "outcome.json"
        prior.extend(read(path))
    return fit_outcome(prior)


def update(base, arm, step):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from .policy import load_policy

    dest = OUT / base / arm / f"update_{step}"
    path = dest / "summary.json"
    if path.is_file():
        return
    torch.manual_seed(SEED + step)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1, 76_000_000_000 / torch.cuda.get_device_properties(0).total_memory))
    plan = read(FROZEN)
    rollout = read(dest / "rollout.json")
    rows = rollout["rows"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem"]].append(row)
    rule = arm.split("_")[0]
    fitter = fit_stage_b(base, arm, step) if rule == "C3" else None
    items = {item.id: item for item in load_problems("musique", "train") if item.id in groups} if arm != "one_agent" else {}
    scoring = None
    actions = {}
    if arm == "one_agent":
        for key, group in groups.items():
            outcomes = np.asarray([row["em"] for row in group])
            actions[key] = [(row["call"], float(a)) for row, a in zip(group, outcomes - outcomes.mean(), strict=True)]
    elif arm == "C4":
        assert stage_measurement(base)["gate"] == "passed", "C4 requires a passing Stage A2 gate"
        scores, score_load, score_stack = training_scores(base, rows, items, dest)
        for key, group in groups.items():
            calls = [write["call"] for row in group for write, _, _ in rollout_signals(row)]
            values = np.asarray([value for row in group for value in scores[key, row["replicate"]]["propagated"]])
            actions[key] = [(call, float(value)) for call, value in zip(calls, values - values.mean(), strict=True)]
        scoring = {"gpu_seconds": sum(s["gpu_seconds"] for s in scores.values()),
                   "wall_seconds": sum(s["wall_seconds"] for s in scores.values()),
                   "load_seconds": score_load, "inference_stack": score_stack}
        torch.cuda.empty_cache()
    else:
        for key, group in groups.items():
            actions[key] = [(w["call"], value) for w, value in credit(group, rule, fitter)]
        write_json(dest / "outcome.json", outcome_observations(rows))
    replay = [(call, a) for group in actions.values() for call, a in group if call["completion_ids"]]
    imitation = arm.endswith("_imitation")
    beta = float(np.std([a for group in actions.values() for _, a in group])) if imitation else None
    load_start = monotonic()
    policy = load_policy(base, "cuda").train()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=plan["learning_rate"])
    previous = adapter(base, arm, step - 1)
    if previous:
        set_peft_model_state_dict(policy, load_file(previous / "adapter_model.safetensors"))
        optimizer.load_state_dict(torch.load(previous / "optimizer.pt", weights_only=True))
    pad = policy.config.pad_token_id
    if pad is None:
        eos = policy.config.eos_token_id
        pad = eos[0] if isinstance(eos, list) else eos
    load_seconds = monotonic() - load_start
    torch.cuda.reset_peak_memory_stats()
    before = monotonic()
    optimizer.zero_grad(set_to_none=True)
    total_error, max_error, tokens, loss_sum = 0.0, 0.0, 0, 0.0
    for batch in batches_for_replay(replay):
        new, old, mask = replay_batch(policy, batch, pad)
        advantage = torch.tensor([a for _, a in batch], device=policy.device).unsqueeze(1)
        if imitation:
            weights = (advantage / beta).clamp_max(np.log(20)).exp() if beta else torch.ones_like(advantage)
            loss = -(new * weights)[mask].sum()
        else:
            loss = ppo_loss(new[mask], old[mask], advantage.expand_as(new)[mask]).sum()
        loss.backward()
        diff = (new.detach() - old).abs()[mask]
        total_error += diff.sum().item()
        max_error = max(max_error, diff.max().item())
        tokens += diff.numel()
        loss_sum += loss.item()
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    update_seconds = monotonic() - before
    checkpoint = adapter(base, arm, step)
    checkpoint.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(checkpoint, safe_serialization=True)
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    corr = {"r": None, "interval": None}
    audit_blocks = {}
    if arm != "one_agent":
        labels = gold_labels("train", set(groups))
        for key, group in groups.items():
            gold = [g for row in group for g in oracle(row, items[key], labels[key])[0]]
            audit_blocks[key] = [[a for _, a in actions[key]], gold]
        corr = cluster_correlation(list(audit_blocks.values()), draws=10000)
    write_json(path, {"base": base, "arm": arm, "update": step, "tasks": len(groups),
                      "rollouts": len(rows), "actions": sum(map(len, actions.values())),
                      "oracle_correlation": corr, "audit_blocks": audit_blocks, "outcome_model": fitter,
                      "prompt_tokens": sum(c["prompt_tokens"] for c, _ in replay), "cached_prompt_tokens": 0,
                      "completion_tokens": tokens, "wall_seconds": update_seconds, "gpu_seconds": update_seconds,
                      "generation_seconds": rollout["gpu_seconds"],
                      "load_seconds": load_seconds + rollout["load_seconds"],
                      "difference_scoring": scoring,
                      "peak_gpu_bytes": torch.cuda.max_memory_reserved(), "loss_sum": loss_sum, "grad_norm": norm.item(),
                      "training_attention": MODELS[base]["training_attention"], "learning_rate": plan["learning_rate"],
                      "inference_stack": rollout["inference_stack"],
                      "imitation_beta": beta, "mean_logprob_delta": total_error / tokens, "max_logprob_delta": max_error,
                      "rollout": source(dest / "rollout.json"), "plan": source(FROZEN)})
    print(f"{base} {arm} update {step}: {update_seconds:.1f} s, {tokens} tokens", flush=True)


def evaluation_summary(base, arm, step, rows, seconds, paths):
    em = np.array([row["em"] for row in rows])
    rng = np.random.default_rng(SEED)
    boot = rng.integers(len(em), size=(10000, len(em)))
    result = {"base": base, "arm": arm, "update": step, "em": float(em.mean()),
              "em_interval": np.quantile(em[boot].mean(axis=1), [0.025, 0.975]).tolist(),
              "median_seconds": median(row["seconds"] for row in rows), "gpu_seconds": seconds,
              "parsable_share": sum(row["parsable"] for row in rows) / len(rows),
              "item_em": {row["problem"]: row["em"] for row in rows}, "inputs": [source(path) for path in paths]}
    is_swarm = "waves" in rows[0]
    if is_swarm:
        labels = gold_labels("dev", {row["problem"] for row in rows})
        records = {p.id: p for p in problems()}
        result.update(audit_metrics([oracle(row, records[row["problem"]], labels[row["problem"]])[1] for row in rows]))
    calls = [call for row in rows for call in (
        [row["call"]] if not is_swarm else
        [call for wave in row["waves"] for call in
         ([r["call"] for r in wave["readers"]] + ([wave["answerer"]] if wave["answerer"] else []))])]
    result["cut_share"] = sum(call["finish"] == "length" for call in calls) / len(calls)
    result.update({key: sum(call[key] for call in calls) for key in
                   ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")})
    return result


def saved_evaluation(base, label, destination):
    folder = SMOKE / base / ("b16" if label == "shared_I7" else "default")
    paths = [folder / f"{p.id.replace(':', '_')}.json" for p in problems()]
    rows = [read(path) for path in paths]
    seconds = sum(row.get("engine_seconds", row["seconds"]) for row in rows)
    stack = SMOKE / base / "engine.json"
    result = evaluation_summary(base, label, 0, rows, seconds, [*paths, stack])
    result["inference_stack"] = read(stack)["stack"]
    write_json(destination, result)


def evaluate(base, arm, step, cumulative, diagnostic=False, *, engine=None):
    dest = OUT / "diagnostic" / arm if diagnostic else OUT / base / arm / f"evaluation_{step}"
    if (dest / "summary.json").is_file():
        return
    plan = read(PLAN)
    if arm == "one_agent":
        label = "default"
    else:
        label = arm if diagnostic else None
    if diagnostic:
        plan["reference_settings"][base] = plan["reference_settings"]["qwen35_9b"]
    owns_engine = engine is None
    if owns_engine:
        engine = engine_for(base, adapter(base, arm, step))
    start = monotonic()
    try:
        assert engine.reset_cache()
        paths = []
        for item in problems():
            path = dest / f"{item.id.replace(':', '_')}.json"
            paths.append(path)
            if path.is_file():
                continue
            if label and label != "I7":
                req = reference_request(base, label, item, plan)
                call, = engine.generate([req])
                row = reference_result(label, item, call)
            else:
                row, = i7_batch(engine, [(item, 0)], plan["prompts"])
            write_json(path, row)
        rows = [read(p) for p in paths]
        evaluation_seconds = sum(r.get("engine_seconds", r["seconds"]) for r in rows)
        elapsed = monotonic() - start
        total_seconds = evaluation_seconds if diagnostic else cumulative + elapsed + engine.load_seconds
        row = evaluation_summary(base, arm, step, rows, total_seconds, paths)
        row.update(evaluation_gpu_seconds=evaluation_seconds, evaluation_wall_seconds=elapsed,
                   model_load_seconds=engine.load_seconds if owns_engine or arm == "I7" else 0)
        row["inference_stack"] = engine.stack
        train = [read(OUT / base / arm / f"update_{i}" / "summary.json") for i in range(1, step + 1)]
        pooled = defaultdict(lambda: [[], []])
        for update_row in train:
            for key, (credits, gold) in update_row["audit_blocks"].items():
                pooled[key][0].extend(credits)
                pooled[key][1].extend(gold)
        if pooled:
            row["training_correlation"] = cluster_correlation(list(pooled.values()), draws=10000)
        write_json(dest / "summary.json", row)
    finally:
        if owns_engine:
            engine.close()


def cell(base, arm):
    # A queued link can reach the lock after the author's hold was registered.
    if (ROOT / "plan/credit_v3_A35_hold").is_file():
        print("Stage B cell held under A35 before starting the model", flush=True)
        sys.exit(125)
    if arm == "C4":
        assert stage_measurement(base)["gate"] == "passed", "C4 requires a passing Stage A2 gate"
    started = monotonic()
    schedule_path = OUT / base / "schedule.json"
    schedule = read(schedule_path) if schedule_path.is_file() else None
    update_zero = OUT / base / "shared_I7/evaluation_0/summary.json"
    reference_zero = OUT / base / "reference_one_agent/evaluation_0/summary.json"
    if not update_zero.is_file():
        saved_evaluation(base, "shared_I7", update_zero)
        saved_evaluation(base, "reference_one_agent", reference_zero)
    for step in range(1, UPDATES + 1):
        step_start = monotonic()
        for operation in ("collect", "update"):
            run([sys.executable, "-B", "-u", "-m", "swarm.ours_v3_credit_train", operation, base, arm, str(step)],
                cwd=ROOT, check=True)
        if schedule is None:
            first_update_seconds = monotonic() - step_start
            prior_eval = max(read(p)["gpu_seconds"] for p in (update_zero, reference_zero))
            eval_reserve = prior_eval * 1.2 + 90
            stage_a2 = stage_measurement(base)
            difference_reserve = 0
            if stage_a2["gate"] == "passed":
                difference_reserve = (stage_a2["scoring_wall_seconds"] / stage_a2["tasks"] * TASKS * ROLLOUTS
                                      + stage_a2["load_seconds"])
            # Forecast with a common cushion once from the first registered C1 update.
            candidates = [n for n in range(1, UPDATES + 1) if
                          n * (first_update_seconds + difference_reserve) * 1.15 + (1 + (n > 4)) * eval_reserve <= 1740]
            schedule = {"updates": max(candidates, default=1), "first_update_seconds": first_update_seconds, "forecast_arm": arm,
                        "evaluation_reserve_seconds": eval_reserve, "difference_reserve_seconds": difference_reserve,
                        "projected_one_fits": bool(candidates)}
            write_json(schedule_path, schedule)
        if step == 4 or step == schedule["updates"]:
            evaluate(base, arm, step, monotonic() - started)
        if step == schedule["updates"]:
            break


def diagnostic_weights():
    base = "qwen38"
    weights = snapshot(base)
    index = weights / "model.safetensors.index.json"
    if not index.is_file():
        return False
    shards = set(read(index)["weight_map"].values())
    return bool(shards) and all((weights / shard).is_file() for shard in shards)


def diagnostic():
    base = "qwen38"
    if not diagnostic_weights():
        raise FileNotFoundError("The pinned Qwen3.8-27B snapshot is incomplete on this server")
    engine = engine_for(base)
    try:
        for arm in ("I7", "no_thinking", "default"):
            evaluate(base, arm, 0, 0, diagnostic=True, engine=engine)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "update", "cell", "diagnostic", "diagnostic-weights"))
    parser.add_argument("base", nargs="?", choices=BASES)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("step", nargs="?", type=int)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "diagnostic":
        diagnostic()
    elif args.action == "diagnostic-weights":
        sys.exit(0 if diagnostic_weights() else 1)
    elif args.action == "cell":
        cell(args.base, args.arm)
    else:
        {"collect": collect, "update": update}[args.action](args.base, args.arm, args.step)


if __name__ == "__main__":
    guarded(main)
