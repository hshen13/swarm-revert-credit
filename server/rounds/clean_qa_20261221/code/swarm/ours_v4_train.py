"""Amendment 11b collection, updates, and I8″ development evaluation."""
import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import islice
from math import floor
import random
from shutil import rmtree
from time import monotonic

import numpy as np

from .ours_v2_train import learning_rate
from .ours_v3 import PLAN as REFERENCE_PLAN
from .ours_v3 import problems as musique_dev50, read, reference_request, reference_result, source
from .ours_v3_credit import fit_logistic, predict
from .ours_v3_credit_train import batches_for_replay, one_agent_batch, replay_batch
from .ours_v4 import VALUE_PROMPTS, READER_CAP, episode_waves, run_item
from .ours_v4_credit import comparison_credit, reader_writes, role_weights, runtime_features, task_evidence
from .ours_v4_credit import verified_predecessor
from .ours_v4_replay import VALUE_OUT as REPLAY
from .ours_v4_stage_a import BASES, VALUE_OUT as SMOKE, VALUE_PLAN, row_path
from .runtime import MODELS, ROOT, SEED, guarded, snapshot, write_json
from .smoke import qualified_engine
from .smoke_budget import gpu_holds
from .tasks import load_problems, stable_seed

OUT = ROOT / "results/train_v4pp"
PLAN = ROOT / "plan/train_v4pp.json"
ARMS = {BASES[0]: ("O", "GT", "MX", "MC", "SF", "1A"),
        BASES[1]: ("O", "GT", "SF", "1A")}
WIDTH, ROLLOUTS, MAX_UPDATES = 16, 64, 16
BUDGET = {BASES[0]: 12 * 3600, BASES[1]: 8 * 3600}
MUSIQUE, HOTPOT = "musique", "hotpot"


def problems(benchmark=MUSIQUE):
    if benchmark == MUSIQUE:
        return musique_dev50()
    return list(islice(benchmark_problems(benchmark, "dev"), 50))


def heldout_problems(benchmark=MUSIQUE):
    if benchmark == MUSIQUE:
        from .ours_a25_cpu import h300

        return h300()
    return list(islice(benchmark_problems(benchmark, "test"), 300))


def benchmark_problems(benchmark, split):
    if benchmark == MUSIQUE:
        yield from load_problems(benchmark, split)
    elif benchmark == HOTPOT:
        for item in load_problems(benchmark, split):
            # All ten paragraphs go to different slots at width 16. The
            # supporting-fact labels are only loaded by measurement code.
            yield replace(item, supporting=(), reference=None)
    else:
        raise ValueError(f"Unknown Stage D trainable benchmark: {benchmark}")


def prepare():
    # Across each four-update block all arms sample the same 64 tasks four times.
    # O samples each task in four distinct batches, allowing later injections.
    items = list(islice(load_problems("musique", "train"), MAX_UPDATES * WIDTH))
    assert len(items) == MAX_UPDATES * WIDTH
    assert all(all(item.policy_input().policy_evidence(WIDTH)) for item in items)
    stage_a = read(VALUE_PLAN)
    assert not ({item.id for item in items} & set(stage_a["train"]))
    rate, rate_source = learning_rate()
    plan = {"tasks": [item.id for item in items], "arms": ARMS, "rollouts": ROLLOUTS, "width": WIDTH,
            "max_updates": MAX_UPDATES, "learning_rate": rate, "clip": 0.2, "seed": SEED,
            "learning_rate_source": source(ROOT / rate_source), "stage_a": source(VALUE_PLAN)}
    if PLAN.is_file():
        assert read(PLAN) == {**plan, "arms": {base: list(arms) for base, arms in ARMS.items()}}
    else:
        write_json(PLAN, plan)


def base_dir(base, arm):
    return OUT / base / arm


def update_dir(base, arm, step):
    return base_dir(base, arm) / f"update_{step}"


def budget_used(base):
    return sum(int((stop - start).total_seconds()) + 1 for _, start, stop in
               gpu_holds(ROOT / "logs", f"train_v4pp_{base}_*.log"))


def forecast(base):
    target = OUT / base / "schedule.json"
    if target.is_file():
        return read(target)["updates"]
    profile_path = update_dir(base, "O", 1) / "summary.json"
    profile = read(profile_path)
    charged = budget_used(base)
    # One measured O update provides all phases, including the exact score-norm pass.
    # Give the comparison arms twice the measured O replay time for additional nonzero actions.
    outside_norm = profile["load_seconds"] + profile["generation_seconds"]
    replay = profile["gpu_seconds"] - profile["gradient_norm_seconds"]
    per_arm = {arm: outside_norm + 2 * replay for arm in ARMS[base]}
    per_arm["O"] = max(charged, outside_norm + profile["gpu_seconds"])
    cells = read(SMOKE / "summary.json")["bases"][base]["cells"]
    dev = cells["A1/k16"]
    probe = cells["A3/k16"]
    seconds_per_eval = dev["tasks"] * dev["timing"]["engine"]["mean"]
    # O has both gated and ungated runs. Each arm loads the engine once per checkpoint.
    readout = ((len(per_arm) + 1) * seconds_per_eval + len(per_arm) * dev["engine"]["load_seconds"]
               + probe["tasks"] * probe["timing"]["engine"]["mean"])
    max_updates = min(MAX_UPDATES, floor((BUDGET[base] / 1.2 + per_arm["O"] - charged - readout) /
                                        sum(per_arm.values())))
    choices = [n for n in (16, 12, 8, 4) if n <= max_updates and
               1.2 * (charged + n * sum(per_arm.values()) - per_arm["O"] + readout * (1 + (n > 8))) <= BUDGET[base]]
    updates = max(choices, default=max(1, min(3, max_updates)))
    write_json(target, {"updates": updates, "forecast_seconds_per_arm_update": per_arm,
                        "aggregate_seconds_per_evaluation": readout, "projected_margin": 1.2,
                        "budget_seconds": BUDGET[base], "already_charged_seconds": charged,
                        "profile": source(profile_path), "stage_a": source(SMOKE / "summary.json")})
    return updates


def checkpoint(base, arm, step):
    return ROOT / "adapters/train_v4pp" / base / arm / f"update_{step}" if step else None


def task_ids(step, arm, benchmark=MUSIQUE):
    ours = arm in ("O", "OA", "P", "B", "E", "F")
    start = ((step - 1) // 4) * ROLLOUTS if ours else (step - 1) * WIDTH
    stop = start + (ROLLOUTS if ours else WIDTH)
    if benchmark == MUSIQUE:
        return read(PLAN)["tasks"][start:stop]
    return [item.id for item in islice(benchmark_problems(benchmark, "train"), start, stop)]


def train_items(ids, benchmark=MUSIQUE):
    selected = set(ids)
    items = {item.id: item for item in benchmark_problems(benchmark, "train") if item.id in selected}
    return [items[key] for key in ids]


def stage_a5(base):
    return [row_path(base, "A5", WIDTH, key, out=SMOKE) for key in read(VALUE_PLAN)["train"]]


def prior_rows(base, step, *, out=OUT, arm="O"):
    for path in stage_a5(base):
        if path.is_file():
            yield read(path)
    for earlier in range(1, step):
        yield from read(out / base / arm / f"update_{earlier}" / "rollout.json")["rows"]


def injections(base, step, items, *, out=OUT):
    chosen = random.Random(stable_seed(SEED, base, step, "inject")).sample(items, len(items) // 4)
    selected = {item.id: item for item in chosen}
    prior = {}
    for row in prior_rows(base, step, out=out):
        if (item := selected.get(row["problem"])) and (card := verified_predecessor(item, row, value_only=True)):
            prior[item.id] = {**card, "wave": 0}
    return set(selected), prior


def engine_for(base, adapter=None, *, collect=False):
    return qualified_engine(base, prefix_cache=True, max_context=40960, adapter_path=adapter,
                            text_stops=True, record_token_timing=True,
                            block_size=read(VALUE_PLAN)["requested_cache_block_size"],
                            logprobs_mode="processed_logprobs" if collect else None)


def rollout_batch(engine, indexed, step, boards):
    pending, rows = [], [None] * len(indexed)
    for index, (item, replicate) in enumerate(indexed):
        wave = episode_waves(item, WIDTH, VALUE_PROMPTS, label=f"C:train:{step}", ordinal=replicate,
                             initial_board=(boards[item.id],) if item.id in boards else (),
                             replay=True, value_only=True)
        pending.append((index, replicate, wave, next(wave)))
    while pending:
        responses = iter(engine.generate([query for _, _, _, group in pending for query in group]))
        active = []
        for index, replicate, wave, queries in pending:
            try:
                active.append((index, replicate, wave, wave.send(list(islice(responses, len(queries))))))
            except StopIteration as finished:
                rows[index] = {**finished.value, "replicate": replicate}
        pending = active
    return rows


def all_calls(row):
    if "waves" not in row:
        return [row["call"]]
    return [call for wave in row["waves"] for call in
            ([r["call"] for r in wave["readers"]] +
             wave.get("answerer_samples", [wave["answerer"]] if wave["answerer"] else []))]


def collect(base, arm, step):
    dest = update_dir(base, arm, step)
    if (dest / "rollout.json").is_file():
        return
    items = train_items(task_ids(step, arm))
    chosen, boards = injections(base, step, items) if arm == "O" else (set(), {})
    indexed = [(item, g) for item in items for g in range(1 if arm == "O" else 4)]
    assert len(indexed) == ROLLOUTS
    engine = engine_for(base, checkpoint(base, arm, step - 1), collect=True)
    try:
        started, rows = monotonic(), []
        references = read(REFERENCE_PLAN)
        for offset in range(0, len(indexed), 4):
            path = dest / "batches" / f"{offset:02}.json"
            if not path.is_file():
                batch = indexed[offset:offset + 4]
                result = (one_agent_batch(engine, base, batch, references, collect=True) if arm == "1A"
                          else rollout_batch(engine, batch, step, boards))
                write_json(path, result)
            rows.extend(read(path))
        calls = [call for row in rows for call in all_calls(row)]
        distinct = defaultdict(set)
        for row in rows:
            distinct[row["problem"]].add(tuple(call["text"] for call in all_calls(row)))
        elapsed = monotonic() - started
        write_json(dest / "rollout.json", {"rows": rows, "injection_chosen": sorted(chosen),
                                         "injected": sorted(boards), "load_seconds": engine.load_seconds,
                                         "inference_stack": engine.stack, "gpu_seconds": elapsed, "wall_seconds": elapsed,
                                         "distinct_outputs": {k: len(v) for k, v in distinct.items()},
                                         **{key: sum(call[key] for call in calls) for key in
                                            ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}})
    finally:
        engine.close()


def value_only_evidence(item, row):
    evidence, targets, _ = task_evidence(item, row, value_only=True)
    return evidence, targets


def critic_observations(item, row, evidence_for=value_only_evidence):
    evidence, _ = evidence_for(item, row)
    return [(item.id, runtime_features(e.wave, e.write), e.correctness)
            for e in evidence if e.independent_label and e.correctness in (0.0, 1.0)]


def fit_critic(base, completed, *, out=OUT, evidence_for=value_only_evidence, all_fixed_labels=False, arm="O"):
    from sklearn.model_selection import GroupKFold

    path = out / base / arm / f"critic_{completed}.json"
    if path.is_file():
        return read(path)
    rows = list(prior_rows(base, completed + 1, out=out, arm=arm))
    ids = sorted({row["problem"] for row in rows})
    items = dict(zip(ids, train_items(ids), strict=True))
    samples, excluded = [], 0
    for row in rows:
        item = items[row["problem"]]
        if all_fixed_labels:
            # A44 admits every fixed Stage D label. Compare with the previous
            # eligibility filter on the same outputs for the report only.
            current, _ = evidence_for(item, row)
            previous, _ = value_only_evidence(item, row)
            for new, old in zip(current, previous, strict=True):
                if new.correctness in (0.0, 1.0):
                    samples.append((item.id, runtime_features(new.wave, new.write), new.correctness))
                    excluded += not (old.independent_label and old.correctness in (0.0, 1.0))
        else:
            samples.extend(critic_observations(item, row, evidence_for))
    model, calibration = None, None
    if samples:
        tasks, features, labels = map(np.asarray, zip(*samples, strict=True))
        folds = min(5, len(set(tasks)))
        if folds >= 2 and len(set(labels)) == 2:
            estimated = np.empty(labels.size)
            for train, held_out in GroupKFold(folds).split(features, labels, tasks):
                estimated[held_out] = predict(fit_logistic(features[train], labels[train]), features[held_out])
            calibration = {"folds": folds, "brier": float(np.mean((labels - estimated) ** 2)), "bins": []}
            for low in range(10):
                subset = (np.minimum(estimated * 10, 9.999).astype(int) == low)
                if subset.any():
                    calibration["bins"].append({"count": int(subset.sum()), "mean_probability": float(estimated[subset].mean()),
                                                "observed_share": float(labels[subset].mean())})
            model = fit_logistic(features, labels)
    result = {"model": model, "calibration": calibration, "samples": len(samples), "tasks": len(ids)}
    if all_fixed_labels:
        result["excluded_by_legacy_filter"] = excluded
        history = [out / base / arm / f"update_{step}" / "rollout.json" for step in range(1, completed + 1)]
        result["inputs"] = [source(path) for path in (*stage_a5(base), *history) if path.is_file()]
    write_json(path, result)
    return result


def o_evidence(base, step, rows, tokenizer, *, out=OUT, evidence_for=value_only_evidence,
               all_fixed_labels=False, arm="O", fill_unlabelled=True):
    items = {item.id: item for item in train_items([row["problem"] for row in rows])}
    critic = (fit_critic(base, ((step - 1) // 4) * 4, out=out, evidence_for=evidence_for,
                         all_fixed_labels=all_fixed_labels, arm=arm) if fill_unlabelled else None)
    sampled, targets = defaultdict(list), defaultdict(list)
    for row in rows:
        evidences, constructed = evidence_for(items[row["problem"]], row)
        for e in evidences:
            call, value = e.write["call"], e.correctness
            if not call["completion_ids"] or (not fill_unlabelled and e.role == "undetermined"):
                continue
            if value is None and critic and critic["model"]:
                value = float(predict(critic["model"], [runtime_features(e.wave, e.write)])[0])
            if value is not None:
                sampled[e.role].append((row["problem"], call, value))
        for target in constructed:
            call = target.write["call"]
            completion = tokenizer.encode(target.text, add_special_tokens=False)
            if 0 < len(completion) <= READER_CAP:
                targets[target.role].append((row["problem"], {**call, "completion_ids": completion,
                                                           "sample_logprobs": [0.0] * len(completion)}))
    return sampled, targets, critic


def train(base, arm, step):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from .policy import completion_logprobs, load_policy
    from .prefix_replay import replay_tree
    from .training import ppo_loss

    dest = update_dir(base, arm, step)
    if (dest / "summary.json").is_file():
        return
    rollout_path = dest / "rollout.json"
    rollout = read(rollout_path)
    rows = rollout["rows"]
    torch.manual_seed(SEED + 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1, 76_000_000_000 / torch.cuda.get_device_properties(0).total_memory))
    started = monotonic()
    policy = load_policy(base, "cuda").train()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=read(PLAN)["learning_rate"])
    if previous := checkpoint(base, arm, step - 1):
        set_peft_model_state_dict(policy, load_file(previous / "adapter_model.safetensors"))
        optimizer.load_state_dict(torch.load(previous / "optimizer.pt", weights_only=True))
    config = policy.config.get_text_config()
    eos = config.eos_token_id
    pad = config.pad_token_id if config.pad_token_id is not None else eos[0] if isinstance(eos, list) else eos
    b1 = REPLAY / "tree.json"
    tree = base == BASES[0] and b1.is_file() and read(b1)["passed"]
    load_seconds = monotonic() - started
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    role_data, critic, norm_seconds = {}, None, 0.0
    if arm == "O":
        tokenizer = AutoTokenizer.from_pretrained(snapshot(base), local_files_only=True)
        sampled, targets, critic = o_evidence(base, step, rows, tokenizer)
        actions = defaultdict(list)
        start_norms = monotonic()
        for role in sorted(set(sampled) | set(targets)):
            examples, constructed = sampled[role], targets[role]
            values = [v for _, _, v in examples]
            if not sum(values) and not constructed:
                continue
            norms = []
            # The baseline gate uses the squared norm of the sequence score under the adapter.
            if len(set(values)) <= 1:
                # With constant credit, the norm-weighted mean is that same constant.
                norms = [1.0] * len(values)
            else:
                for _, call, _ in examples:
                    score = completion_logprobs(policy, call["prompt_ids"], call["completion_ids"], call["temperature"]).sum()
                    derivatives = torch.autograd.grad(score, parameters, allow_unused=True)
                    norms.append(float(sum(g.float().square().sum() for g in derivatives if g is not None)))
            weights, constructed_weight = role_weights(values, len(constructed), norms)
            for (problem, call, _), weight in zip(examples, weights, strict=True):
                actions[problem].append((call, weight))
            for problem, call in constructed:
                actions[problem].append((call, constructed_weight))
            role_data[role] = {"sampled": len(examples), "constructed": len(constructed),
                               "positive_mass": sum(values),
                               "baseline": values[0] * constructed_weight - weights[0] if values else 0.0}
        norm_seconds = monotonic() - start_norms
    else:
        actions = comparison_credit(rows, arm)
    if tree:
        policy.gradient_checkpointing_disable()
    optimizer.zero_grad(set_to_none=True)
    counts = {"actions": 0, "computed_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
    loss_sum, logprob_total, logprob_peak, replayed = 0.0, 0.0, 0.0, 0

    def objective(logp, mask, batch):
        nonlocal logprob_total, logprob_peak, replayed
        weights = logp.new_tensor([weight for _, weight in batch])[:, None]
        if arm in ("O", "SF"):
            return -(logp * weights)[mask].sum()
        width = logp.shape[1]
        old = logp.new_tensor([call["sample_logprobs"] + [0.0] * (width - len(call["sample_logprobs"]))
                               for call, _ in batch])
        delta = (logp.detach() - old).abs()[mask]
        logprob_total += float(delta.sum())
        logprob_peak = max(logprob_peak, float(delta.max()))
        replayed += delta.numel()
        return ppo_loss(logp[mask], old[mask], weights.expand_as(logp)[mask]).sum()

    for group in actions.values():
        live = [(call, weight) for call, weight in group if weight and call["completion_ids"]]
        if not live:
            continue
        counts["actions"] += len(live)
        counts["prompt_tokens"] += sum(len(call["prompt_ids"]) for call, _ in live)
        counts["completion_tokens"] += sum(len(call["completion_ids"]) for call, _ in live)
        if tree:
            loss, computed = replay_tree(policy, live, pad, objective)
            counts["computed_tokens"] += computed
            loss_sum += loss
        else:
            for batch in batches_for_replay(live):
                logp, _, mask = replay_batch(policy, batch, pad)
                loss = objective(logp, mask, batch)
                loss.backward()
                loss_sum += float(loss.detach())
                counts["computed_tokens"] += len(batch) * max(
                    len(call["prompt_ids"]) + len(call["completion_ids"]) for call, _ in batch)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    if counts["actions"]:
        optimizer.step()
    torch.cuda.synchronize()
    elapsed = monotonic() - started
    destination = checkpoint(base, arm, step)
    destination.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(destination, safe_serialization=True)
    torch.save(optimizer.state_dict(), destination / "optimizer.pt")
    write_json(dest / "summary.json", {"base": base, "arm": arm, "update": step,
                                       "replay": "prefix_tree" if tree else "padded",
                                       "wall_seconds": elapsed, "gpu_seconds": elapsed, "cached_prompt_tokens": 0,
                                       "generation_seconds": rollout["gpu_seconds"], "load_seconds": load_seconds + rollout["load_seconds"],
                                       "gradient_norm_seconds": norm_seconds, "loss": loss_sum, "grad_norm": float(norm),
                                       "sample_replay_delta_mean": logprob_total / replayed if replayed else None,
                                       "sample_replay_delta_max": logprob_peak if replayed else None,
                                       "peak_gpu_bytes": torch.cuda.max_memory_reserved(), "roles": role_data,
                                       "critic": critic, "rollout": source(rollout_path), **counts})
    if previous and step - 1 != 8:
        # The preceding checkpoint was used to resume this step. Keep milestone
        # adapters and the latest checkpoint of each arm within the disk floor.
        rmtree(previous)
    print(f"{base} {arm} update {step}: {elapsed:.1f} seconds", flush=True)


def evaluate_injection(engine, base, step, items, labels, bootstrap, *, out=OUT):
    from .ours_v4_report import injection_effect

    dest = out / base / "O" / f"evaluation_{step}"
    probe = dest / "injection_probe"
    if (probe / "summary.json").is_file():
        return
    assert engine.reset_cache()
    sources, injected, unassisted = [], [], []
    for item in items:
        path = row_path(base, "A3", WIDTH, item.id, out=SMOKE)
        original = read(path)
        sources.append(source(path))
        if original.get("skipped"):
            injected.append(original)
            continue
        saved = probe / path.name
        if not saved.is_file():
            write_json(saved, run_item(engine, item, WIDTH, VALUE_PROMPTS, label="A3", value_only=True,
                                       initial_board=original["waves"][0]["board_before"]))
        plain = dest / "ungated" / path.name
        sources.extend([source(saved), source(plain)])
        injected.append(read(saved))
        unassisted.append(read(plain))
    actual = [row for row in injected if not row.get("skipped")]
    calls = [call for row in actual for call in all_calls(row)]
    write_json(probe / "summary.json", {
        **injection_effect(injected, unassisted, labels, bootstrap), "inputs": sources,
        "gpu_seconds": sum(row["engine_seconds"] for row in actual), "inference_stack": engine.stack,
        **{key: sum(call[key] for call in calls) for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")},
    })


def evaluate(base, arm, step, *, engine=None, out=OUT):
    from .information import Bootstrap
    from .ours_v4_report import aggregate_audit, audit_task, label_precision, scores, timing
    from .ours_v4_stage_a import ANNOTATION, annotations

    items = problems()
    by_id = {item.id: item for item in items}
    labels = dict(annotations(set(by_id))) if arm != "1A" else {}
    bootstrap = Bootstrap.create(by_id)
    results = read(SMOKE / "summary.json")["bases"][base]
    threshold = results["A4"]["c_star"]
    model = fit_critic(base, step // 4 * 4, out=out)["model"] if arm == "O" else None
    gate = None
    if model is not None and threshold is not None:
        def gate(wave, write):
            return predict(model, [runtime_features(wave, write)])[0] > threshold

    owns_engine = engine is None
    if owns_engine:
        engine = engine_for(base, checkpoint(base, arm, step))
    try:
        settings = read(REFERENCE_PLAN)
        for label, active_gate in ([("ungated", None), ("gated", gate)] if gate else [("ungated", None)]):
            dest = out / base / arm / f"evaluation_{step}" / label
            if (dest / "summary.json").is_file():
                continue
            assert engine.reset_cache()
            paths = []
            for item in items:
                path = dest / f"{item.id.replace(':', '_')}.json"
                paths.append(path)
                if path.is_file():
                    continue
                if arm == "1A":
                    request = replace(reference_request(base, "default", item, settings), adapter=True)
                    call, = engine.generate([request])
                    row = reference_result("default", item, call)
                else:
                    row = run_item(engine, item, WIDTH, VALUE_PROMPTS, value_only=True, gate=active_gate)
                write_json(path, row)
            rows = [read(path) for path in paths]
            calls = [call for row in rows for call in all_calls(row)]
            readout = {"accuracy": scores(rows, bootstrap), "inputs": [source(path) for path in paths],
                       "gpu_seconds": sum(row.get("engine_seconds", row["seconds"]) for row in rows),
                       "load_seconds": engine.load_seconds, "inference_stack": engine.stack,
                       "gate_threshold": threshold if active_gate else None,
                       **{key: sum(call[key] for call in calls)
                          for key in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}}
            if arm != "1A":
                readout.update(audit=aggregate_audit(rows, [audit_task(row, item, labels[item.id], value_only=True)
                                                         for row, item in zip(rows, items, strict=True)]),
                               label_precision=label_precision(rows, by_id, labels),
                               annotation=source(ANNOTATION),
                               timing=timing(rows))
            write_json(dest / "summary.json", readout)
        if arm == "O":
            evaluate_injection(engine, base, step, items, labels, bootstrap, out=out)
    finally:
        if owns_engine:
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "forecast", "remaining", "collect", "update", "evaluate"))
    parser.add_argument("base", choices=BASES, nargs="?")
    parser.add_argument("arm", nargs="?")
    parser.add_argument("step", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "forecast":
        print(forecast(args.base), flush=True)
    elif args.action == "remaining":
        superseded = (ROOT / "amend/AMENDMENT_12_training_steps.md").is_file()
        print(0 if superseded else max(0, BUDGET[args.base] - budget_used(args.base) - 16), flush=True)
    else:
        assert args.arm in ARMS[args.base] and args.step is not None
        gate = read(SMOKE / "summary.json")["bases"][args.base]["stage_c_parse_gate"]
        assert gate and gate["passed"], "Stage C requires a passing A1″ K=16 parse gate"
        {"collect": collect, "update": train, "evaluate": evaluate}[args.action](args.base, args.arm, args.step)


if __name__ == "__main__":
    guarded(main)
