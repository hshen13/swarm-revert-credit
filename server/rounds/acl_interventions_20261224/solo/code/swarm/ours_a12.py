"""Amendment 12 replay, resident training, and development evaluation."""

import argparse
from collections import defaultdict
from dataclasses import replace
from functools import partial
from itertools import islice
from os import environ
from shutil import rmtree
from time import monotonic

import numpy as np

from . import ours_v4_train as stage_c
from .ours_v3 import read, source
from .ours_v3_credit_train import batches_for_replay, one_agent_batch, replay_batch
from .ours_v4_credit import reader_writes
from .runtime import ROOT, SEED, guarded, write_json
from .smoke import qualified_engine
from .smoke_budget import gpu_holds

RUN = environ.get("SWARM_A12_RUN", "train_a12")
STAGE_D = RUN in ("train_a13", "train_a15", "train_a16", "train_a17", "train_a18")
OUT = ROOT / "results" / RUN
ADAPTERS = ROOT / "adapters" / RUN
ARMS = {stage_c.BASES[0]: ("O", "GT", "1A", "SF", "MC", "MX"),
        stage_c.BASES[1]: ("O", "GT", "1A", "SF")}
PAD_LIMIT = 0.02
ENGINE_MEMORY = 0.45


def budget_used(base):
    return sum(int((stop - start).total_seconds()) + 1 for _, start, stop in
               gpu_holds(ROOT / "logs", f"{RUN}_{base}_*.log"))


def resident_engine(base, *, training=False, memory=None, **options):
    # With the trainer resident, Gemma's KV cache cannot fit a 40,960-token request.
    max_context, default_memory = 40960, ENGINE_MEMORY
    if STAGE_D and base == "gemma4_12b":
        # Reserve more room for Gemma's eager replay while both models stay loaded.
        max_context, default_memory = (16384, 0.40) if training else (24576, ENGINE_MEMORY)
    return qualified_engine(base, prefix_cache=True, max_context=max_context, enable_lora=True,
                            memory=default_memory if memory is None else memory, text_stops=True, record_token_timing=True,
                            block_size=read(stage_c.VALUE_PLAN)["requested_cache_block_size"],
                            logprobs_mode="processed_logprobs", **options)


def select_adapter(engine, path, step):
    from vllm.lora.request import LoRARequest

    if engine.lora is not None:
        engine.llm.llm_engine.remove_lora(engine.lora.lora_int_id)
    engine.lora = LoRARequest(f"update-{step}", step, str(path)) if path else None
    if not engine.reset_cache():
        raise RuntimeError("vLLM prefix cache did not reset between adapter versions")


def update_dir(base, arm, step):
    return OUT / base / arm / f"update_{step}"


def checkpoint(base, arm, step):
    return ADAPTERS / base / arm / f"update_{step}"


def collect(engine, base, arm, step):
    start = monotonic()
    dest = update_dir(base, arm, step)
    path = dest / "rollout.json"
    if path.is_file():
        return read(path), 0.0
    items = stage_c.train_items(stage_c.task_ids(step, arm))
    chosen, boards = set(), {}
    if arm in ("B", "E", "F"):
        from .ours_a16 import p_injections

        chosen, boards = p_injections(base, step, items)
    elif arm in ("O", "OA", "P"):
        if STAGE_D:
            from .ours_a13_train import injections
            chosen, boards = injections(base, step, items, out=OUT, arm=arm)
        else:
            chosen, boards = stage_c.injections(base, step, items, out=OUT)
    indexed = [(item, g) for item in items for g in range(1 if arm in ("O", "OA", "P", "B", "E", "F") else 4)]
    assert len(indexed) == stage_c.ROLLOUTS
    settings = read(stage_c.REFERENCE_PLAN)
    rows = []
    for offset in range(0, len(indexed), 4):
        batch = indexed[offset:offset + 4]
        piece = dest / "batches" / f"{offset:02}.json"
        if not piece.is_file():
            if STAGE_D:
                from .ours_a13_train import rollout_batch
                result = rollout_batch(engine, batch, step, boards, train_answerer=arm in ("OA", "P", "B", "E", "F"),
                                       triggered_relay=arm in ("P", "B", "E", "F"))
            else:
                result = (one_agent_batch(engine, base, batch, settings, collect=True) if arm == "1A"
                          else stage_c.rollout_batch(engine, batch, step, boards))
            write_json(piece, result)
        rows.extend(read(piece))
    distinct = defaultdict(set)
    calls = []
    for row in rows:
        row_calls = stage_c.all_calls(row)
        calls.extend(row_calls)
        distinct[row["problem"]].add(tuple(call["text"] for call in row_calls))
    seconds = monotonic() - start
    result = {"rows": rows, "injection_chosen": sorted(chosen), "injected": sorted(boards),
              "load_seconds": engine.load_seconds, "inference_stack": engine.stack,
              "gpu_seconds": seconds, "wall_seconds": seconds,
              "distinct_outputs": {k: len(v) for k, v in distinct.items()},
              **{key: sum(call[key] for call in calls) for key in
                 ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}}
    write_json(path, result)
    if STAGE_D:
        # The atomic combined record now contains every batch used for resumption.
        rmtree(dest / "batches")
    return result, seconds


def disable_unused_gemma_kv_writes(policy):
    decoder = policy.get_base_model().model.language_model
    if decoder.config.num_kv_shared_layers != 0:
        raise ValueError("Gemma replay requires independent KV projections to disable shared KV writes")
    # Even with no sharing, Gemma writes the last K/V pair of each attention
    # type into a mutable dict that checkpoint closures capture. The stored
    # tensors can retain that graph after backward. No layer reads these pairs.
    for layer in decoder.layers:
        layer.self_attn.store_full_length_kv = False


def load_trainer(base, previous=None, *, resume_optimizer=True):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from .policy import load_policy

    torch.manual_seed(SEED + 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(
        1, 76_000_000_000 / torch.cuda.get_device_properties(0).total_memory))
    policy = load_policy(base, "cuda").train()
    if STAGE_D and base == "gemma4_12b":
        disable_unused_gemma_kv_writes(policy)
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=read(stage_c.PLAN)["learning_rate"])
    if previous:
        set_peft_model_state_dict(policy, load_file(previous / "adapter_model.safetensors"))
        if resume_optimizer:
            optimizer.load_state_dict(torch.load(previous / "optimizer.pt", weights_only=True))
    config = policy.config.get_text_config()
    eos = config.eos_token_id
    pad = config.pad_token_id if config.pad_token_id is not None else eos[0] if isinstance(eos, list) else eos
    return policy, optimizer, parameters, pad


def right_padded_replay(policy, batch, pad, *, entropy=False):
    import torch

    calls = [call for call, _ in batch]
    prompts = [call["prompt_ids"] for call in calls]
    completions = [call["completion_ids"] for call in calls]
    width = max(map(len, completions))
    lengths = [len(p) + len(c) for p, c in zip(prompts, completions, strict=True)]
    longest = max(lengths)
    device = policy.device
    ids = torch.tensor([p + c + [pad] * (longest - n)
                        for p, c, n in zip(prompts, completions, lengths, strict=True)], device=device)
    ends = torch.tensor(lengths, device=device)[:, None]
    offsets = torch.arange(width, device=device)[None, :]
    score_at = torch.tensor([len(p) - 1 for p in prompts], device=device)[:, None] + offsets
    mask = score_at < ends - 1
    score_at = score_at.masked_fill(~mask, 0)
    targets = ids.gather(1, score_at + 1)
    row = torch.arange(len(batch), device=device)[:, None]

    # The native output head still applies its vocabulary projection and logit
    # processing. Select each row's completion states before that projection.
    head = policy.get_output_embeddings()
    select = head.register_forward_pre_hook(lambda _module, args: (args[0][row, score_at],))
    try:
        logits = policy(input_ids=ids, use_cache=False, logits_to_keep=0).logits
    finally:
        select.remove()
    temperatures = torch.tensor([call["temperature"] for call in calls], device=device)
    values = (logits.float() / temperatures[:, None, None]).log_softmax(dim=-1)
    selected = values.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    for index, call in enumerate(calls):
        if stops := call.get("terminal_token_ids"):
            # The saved action observes that generation stopped, without observing which stop token it emitted.
            end = len(completions[index]) - 1
            selected[index, end] = values[index, end, list(stops)].logsumexp(dim=0)
    result = selected, mask
    if entropy:
        result += (-(values.exp() * values).sum(dim=-1),)
    return result


def replay(policy, batch, pad, padding, *, entropy=False):
    if padding == "right":
        return right_padded_replay(policy, batch, pad, entropy=entropy)
    logp, _, mask, *extras = replay_batch(policy, batch, pad, entropy=entropy)
    return logp, mask, *extras


def padding_check(base):
    import torch

    from .policy import completion_logprobs

    path = OUT / base / "padding.json"
    if path.is_file():
        return read(path)
    policy, _, _, pad = load_trainer(base)
    engine = resident_engine(base)
    try:
        rollout, _ = collect(engine, base, "O", 1)
        calls = (write["call"] for row in rollout["rows"] for _, write in reader_writes(row))
        actions = [(call, None) for call in islice((c for c in calls if c["completion_ids"]), 64)]
        assert len(actions) == 64
        batches = list(batches_for_replay(actions))
        with torch.no_grad():
            single = [[completion_logprobs(policy, c["prompt_ids"], c["completion_ids"], c["temperature"])
                       for c, _ in batch] for batch in batches]

            def compare(padding):
                deltas = []
                for batch, expected in zip(batches, single, strict=True):
                    logp, mask = replay(policy, batch, pad, padding)
                    deltas.append((logp[mask] - torch.cat(expected)).abs().cpu())
                return distribution(torch.cat(deltas).numpy())

            left = compare("left")
            right = compare("right") if left["mean"] > PAD_LIMIT else None
        padding = "right" if right else "left"
        result = {"outputs": len(actions), "limit": PAD_LIMIT, "left": left, "right": right,
                  "selected": padding, "passed": (right or left)["mean"] <= PAD_LIMIT,
                  "peak_trainer_bytes": torch.cuda.max_memory_reserved(),
                  "rollout": source(update_dir(base, "O", 1) / "rollout.json")}
        write_json(path, result)
        print(f"{base} padding check {result}", flush=True)
        return result
    finally:
        engine.close()


def distribution(values):
    return {"tokens": int(values.size), "mean": float(values.mean()),
            "p99": float(np.quantile(values, 0.99)), "max": float(values.max())}


def score_norms(policy, batch, pad, padding):
    import torch

    norms = torch.zeros(len(batch), device=policy.device)
    visited = set()
    replaying = False

    class NormHook(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, output):
            # Let the decoder's activation checkpoint recompute the LoRA
            # input instead of keeping a copy alive in a Python hook.
            ctx.save_for_backward(inputs)
            return output

        @staticmethod
        def backward(ctx, gradient):
            inputs, = ctx.saved_tensors
            # Per example, dW = dYᵀX. Sum squared entries across the
            # disjoint adapter matrices without mixing examples first.
            derivative = gradient.detach().transpose(1, 2).bmm(inputs)
            norms.add_(derivative.float().square().sum(dim=(1, 2)))
            return None, gradient

    def record(module, args, output):
        inputs, = args
        if not replaying:
            if (module in visited or not isinstance(module, torch.nn.Linear) or module.bias is not None
                    or inputs.ndim != 3 or inputs.shape[0] != len(batch)):
                raise RuntimeError("Per-output norms require one batched call to each bias-free LoRA linear")
            visited.add(module)
        return NormHook.apply(inputs.detach(), output)

    adapters = [module for name, module in policy.named_modules()
                if name.endswith((".lora_A.default", ".lora_B.default"))]
    assert adapters, "No LoRA linear layers found"
    hooks = [module.register_forward_hook(record) for module in adapters]
    try:
        logp, mask = replay(policy, batch, pad, padding)
        replaying = True
        # Restrict the backward to the adapter parameters. Activation derivatives
        # are still propagated through the frozen decoder by autograd.
        torch.autograd.grad(logp[mask].sum(), [module.weight for module in adapters], allow_unused=True)
    finally:
        for hook in hooks:
            hook.remove()
    return norms.cpu().tolist()


def sampled_calls(rows, arm):
    if arm == "1A":
        return [row["call"] for row in rows if row["call"]["completion_ids"]]
    readers = [write["call"] for row in rows for _, write in reader_writes(row)
               if write["call"]["completion_ids"]]
    if arm in ("OA", "P", "B", "E", "F"):
        readers.extend(call for row in rows for wave in row["waves"]
                       for call in wave.get("answerer_samples", ()) if call["completion_ids"])
    return readers


def training_replay_batches(base, actions, *, norms=False):
    if base in ("qwen38", "nemotron35"):
        return batches_for_replay(actions, max_actions=1)
    # Gemma Stage D exhausted memory holding LoRA activations with vLLM
    # resident. Split only the replay work within each optimizer minibatch.
    if STAGE_D and base == "gemma4_12b":
        return batches_for_replay(actions, token_budget=896, max_actions=4 if norms else 8)
    if norms:
        return batches_for_replay(actions, token_budget=1792, max_actions=4)
    return batches_for_replay(actions)


def old_policy(policy, engine, base, arm, step, rows, pad, padding):
    import torch

    from .ours_v4_credit import comparison_credit, role_weights

    calls = sampled_calls(rows, arm)
    roles, critic, norm_ids = {}, None, set()
    sampled, targets = {}, {}
    if arm in ("O", "OA", "P"):
        if STAGE_D:
            from .ours_a13_credit import task_evidence
            evidence_for = partial(task_evidence, triggered_relay=True) if arm == "P" else task_evidence
            sampled, targets, critic = stage_c.o_evidence(
                base, step, rows, engine.tokenizer, out=OUT, evidence_for=evidence_for, all_fixed_labels=True,
                arm=arm, fill_unlabelled=arm != "P")
        else:
            sampled, targets, critic = stage_c.o_evidence(base, step, rows, engine.tokenizer, out=OUT)
        for examples in sampled.values():
            if sum(value for _, _, value in examples):
                norm_ids.update(id(call) for _, call, _ in examples)
    if arm in ("OA", "P", "B", "E", "F"):
        from .ours_a13_train import answerer_credit

        answer_actions, roles["answerer"] = answerer_credit(rows, unnormalized=arm == "F")
        if arm != "F":
            norm_ids.update(id(call) for _, call, _ in answer_actions)
    with_norm = [call for call in calls if id(call) in norm_ids]
    old, norms, differences = {}, {}, []

    def keep(batch, logp, mask):
        for (call, _), values, valid in zip(batch, logp.cpu(), mask.cpu(), strict=True):
            old[id(call)] = values[valid].clone()

    for batch in training_replay_batches(base, [(call, None) for call in with_norm], norms=True):
        values = score_norms(policy, batch, pad, padding)
        norms.update((id(call), value) for (call, _), value in zip(batch, values, strict=True))
    if arm in ("O", "OA", "P"):
        actions = defaultdict(list)
        for role in sorted(set(sampled) | set(targets)):
            examples, constructed = sampled[role], targets[role]
            values = [value for _, _, value in examples]
            if not sum(values) and not constructed:
                if arm == "P":
                    roles[role] = {"sampled": len(examples), "constructed": 0,
                                   "positive_mass": 0.0, "baseline": None}
                continue
            weights, target_weight = role_weights(
                values, len(constructed), [norms.get(id(call), 0.0) for _, call, _ in examples])
            for (problem, call, _), weight in zip(examples, weights, strict=True):
                actions[problem].append((call, weight))
            for problem, call in constructed:
                actions[problem].append((call, target_weight))
            roles[role] = {"sampled": len(examples), "constructed": len(constructed),
                           "positive_mass": sum(values),
                           "baseline": values[0] * target_weight - weights[0] if values else 0.0}
    elif arm in ("B", "E", "F"):
        from .ours_a16 import reader_credit
        from .ours_a17 import evaluate_edits

        actions, roles["reader"] = reader_credit(policy, engine, base, rows, pad, padding,
                                                 update_dir(base, arm, step),
                                                 evaluate_edits if arm in ("E", "F") else None,
                                                 unnormalized=arm == "F")
    else:
        actions = comparison_credit(rows, arm)
    if arm in ("OA", "P", "B", "E", "F"):
        for problem, call, weight in answer_actions:
            actions[problem].append((call, weight))
        # The exact group mean determines the baseline. Gradient norms
        # are measured without selecting or adjusting that baseline.
        if arm != "F":
            answer_norms = [norms[id(call)] for _, call, _ in answer_actions]
            roles["answerer"]["norm_outputs"] = len(answer_norms)
            roles["answerer"]["mean_grad_norm_sq"] = float(np.mean(answer_norms)) if answer_norms else None
    with torch.no_grad():
        # Use the optimizer's exact replay batch shape so its first ratio
        # starts at one, even when padding introduces tiny numerical drift.
        for _, live in minibatches(rows, actions):
            for group in replay_groups(live, shared_normalizer=arm == "F").values():
                for batch in training_replay_batches(base, group):
                    keep(batch, *replay(policy, batch, pad, padding))
        missing = [(call, None) for call in calls if id(call) not in old]
        for batch in training_replay_batches(base, missing):
            keep(batch, *replay(policy, batch, pad, padding))
    answer_differences = []
    for call in calls:
        delta = (old[id(call)] - torch.tensor(call["sample_logprobs"])).abs().numpy()
        differences.append(delta)
        if arm in ("OA", "P", "B", "E", "F") and ":answerer" in call["action"]:
            answer_differences.append(delta)
    replay_difference = distribution(np.concatenate(differences))
    if answer_differences:
        replay_difference["answerer"] = distribution(np.concatenate(answer_differences))
    return actions, old, replay_difference, roles, critic, len(norm_ids)


def minibatches(rows, actions):
    tasks = list(dict.fromkeys(row["problem"] for row in rows))
    assert len(tasks) % 4 == 0
    size = len(tasks) // 4
    batches = []
    for start in range(0, len(tasks), size):
        shard = tasks[start:start + size]
        examples = [(call, weight) for task in shard for call, weight in actions.get(task, ())
                    if (any(weight) if isinstance(weight, tuple) else weight) and call["completion_ids"]]
        batches.append((shard, examples))
    return batches


def replay_groups(examples, *, shared_normalizer):
    if not shared_normalizer:
        return {"all": examples}
    return {"reader": [entry for entry in examples if ":answerer" not in entry[0]["action"]],
            "answerer": [entry for entry in examples if ":answerer" in entry[0]["action"]]}


def optimize(policy, optimizer, parameters, pad, padding, base, rows, actions, old, *, shared_normalizer=False):
    import torch

    from .training import ppo_loss

    batches = minibatches(rows, actions)
    divisor = len(rows) if shared_normalizer else 1
    steps = []
    for epoch in range(2):
        for tasks, examples in batches:
            start = monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, computed = 0.0, 0
            role_norms, reader_gradients = {}, {}
            for role, group in replay_groups(examples, shared_normalizer=shared_normalizer).items():
                for batch in training_replay_batches(base, group):
                    logp, mask = replay(policy, batch, pad, padding)
                    weights = logp.new_tensor([weight if isinstance(weight, tuple) else (weight, weight)
                                               for _, weight in batch])
                    token_weights = torch.where(mask.cumsum(-1) == 1, weights[:, :1], weights[:, 1:])
                    previous = torch.cat([old[id(call)] for call, _ in batch]).to(policy.device)
                    loss = ppo_loss(logp[mask], previous, token_weights[mask]).sum() / divisor
                    loss.backward()
                    loss_sum += float(loss.detach())
                    computed += len(batch) * max(len(call["prompt_ids"]) + len(call["completion_ids"])
                                                 for call, _ in batch)
                if shared_normalizer:
                    gradients = {p: p.grad for p in parameters if p.grad is not None}
                    norms = [grad.detach().float().norm() for grad in gradients.values()]
                    role_norms[role] = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0
                    if role == "reader":
                        reader_gradients = gradients
                        optimizer.zero_grad(set_to_none=True)
            for parameter, gradient in reader_gradients.items():
                if parameter.grad is None:
                    parameter.grad = gradient
                else:
                    parameter.grad.add_(gradient)
            if not examples:
                # A whole task shard can have zero weight. Its registered
                # optimizer step still advances AdamW with a zero gradient.
                for parameter in parameters:
                    parameter.grad = torch.zeros_like(parameter)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            seconds = monotonic() - start
            steps.append({"epoch": epoch + 1, "tasks": tasks, "loss": loss_sum, "grad_norm": float(norm),
                          "wall_seconds": seconds, "gpu_seconds": seconds, "actions": len(examples),
                          "prompt_tokens": sum(len(c["prompt_ids"]) for c, _ in examples),
                          "completion_tokens": sum(len(c["completion_ids"]) for c, _ in examples),
                          "cached_prompt_tokens": 0, "computed_tokens": computed,
                          **({"role_grad_norms": role_norms, "rollout_normalizer": divisor} if shared_normalizer else {})})
    return steps


def train_update(engine, policy, optimizer, parameters, pad, padding, base, arm, step, *, save_optimizer=True):
    import torch

    dest = update_dir(base, arm, step)
    started = monotonic()
    rollout, sampling_seconds = collect(engine, base, arm, step)
    started_old = monotonic()
    actions, old, differences, roles, critic, norm_outputs = old_policy(
        policy, engine, base, arm, step, rollout["rows"], pad, padding)
    torch.cuda.synchronize()
    old_seconds = monotonic() - started_old
    started_steps = monotonic()
    steps = optimize(policy, optimizer, parameters, pad, padding, base, rollout["rows"], actions, old,
                     shared_normalizer=arm == "F")
    steps_seconds = monotonic() - started_steps
    target = checkpoint(base, arm, step)
    target.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(target, safe_serialization=True)
    if save_optimizer:
        torch.save(optimizer.state_dict(), target / "optimizer.pt")
    total = monotonic() - started
    result = {"base": base, "arm": arm, "update": step, "rollout": source(dest / "rollout.json"),
              "padding": padding, "roles": roles, "critic": critic, "norm_outputs": norm_outputs,
              "sample_replay": differences, "optimizer_steps": steps,
              "sampling_seconds": rollout["gpu_seconds"], "sampling_seconds_this_link": sampling_seconds,
              "old_logprob_seconds": old_seconds,
              "steps_seconds": steps_seconds, "elapsed_seconds": total,
              "peak_trainer_bytes": torch.cuda.max_memory_reserved()}
    if arm == "P":
        from .ours_a15 import update_counts
        result["amendment_15"] = update_counts(rollout["rows"])
    if arm == "F":
        from .ours_a18 import rollout_timing
        result["amendment_18"] = rollout_timing(rollout)
    write_json(dest / "summary.json", result)
    print(f"{base} {arm} update {step}: {total:.1f} s (old {old_seconds:.1f}, steps {steps_seconds:.1f})",
          flush=True)
    return result


def evaluation_actions(engine, base, arm, *, recover=None):
    from .ours_v3 import OUT as I7, reference_request

    items = stage_c.problems()
    settings = read(stage_c.REFERENCE_PLAN)
    actions, inputs, captures = [], [], []
    token_changes, reconstructed = 0, 0

    def add(query, call, observed=None):
        nonlocal token_changes, reconstructed

        # Re-run the original query with its seed to recover hidden stop IDs.
        # If the decoded result differs, use the original visible text.
        if (observed is not None and observed["text"] == call["text"]
                and observed["completion_tokens"] == call["completion_tokens"]):
            completion = observed["completion_ids"]
        else:
            reconstructed += 1
            completion = engine.tokenizer.encode(call["text"], add_special_tokens=False)
        token_changes += len(completion) != call["completion_tokens"]
        if completion:
            prompt = engine.input_ids(query)
            assert len(prompt) == call["prompt_tokens"], "Saved update-0 request no longer matches its prompt"
            actions.append(({"prompt_ids": prompt, "completion_ids": completion,
                             "sample_logprobs": [0.0] * len(completion),
                             "temperature": call["temperature"]}, None))

    for item in items:
        if arm == "1A":
            path = I7 / base / "default" / f"{item.id.replace(':', '_')}.json"
            query = reference_request(base, "default", item, settings)
            observed = recover([query]) if recover else []
            captures.extend(observed)
            add(query, read(path)["call"], observed[0] if observed else None)
        else:
            path = stage_c.row_path(base, "A1", stage_c.WIDTH, item.id, out=stage_c.SMOKE)
            row = read(path)
            relay = stage_c.episode_waves(item, stage_c.WIDTH, stage_c.VALUE_PROMPTS, value_only=True)
            queries = next(relay)
            for index, wave in enumerate(row["waves"]):
                outputs = [write["call"] for write in wave["readers"]]
                observed = recover(queries) if outputs and recover else []
                captures.extend(observed)
                for i, (query, call) in enumerate(zip(queries[:len(outputs)], outputs, strict=True)):
                    add(query, call, observed[i] if observed else None)
                if wave["answerer"]:
                    outputs.append(wave["answerer"])
                try:
                    queries = relay.send(outputs)
                except StopIteration:
                    assert index == len(row["waves"]) - 1
            relay.close()
        inputs.append(source(path))
    accounting = {key: sum(call[key] for call in captures) for key in
                  ("prompt_tokens", "cached_prompt_tokens", "completion_tokens")}
    return actions, inputs, {"encoded_length_differs": token_changes, "reconstructed_outputs": reconstructed,
                             "recovery_tokens": accounting}


def measure_policy_change(engine, policy, pad, padding, base, arm, step):
    import torch

    folder = OUT / base / arm / f"evaluation_{step}"
    report = folder / "policy_change.json"
    if report.is_file():
        return
    comparison = "one_agent" if arm == "1A" else "reader"
    baseline = OUT / base / f"initial_{comparison}_logprobs.json"

    def score(actions):
        values = []
        with torch.no_grad():
            for batch in batches_for_replay(actions):
                logp, mask = replay(policy, batch, pad, padding)
                values.append(logp[mask].cpu().numpy())
        return np.concatenate(values)

    if not baseline.is_file():
        started = monotonic()
        if STAGE_D:
            from .ours_a13_train import d0_actions
            actions, inputs, accounting = d0_actions(base, out=ROOT / "results/train_a15" if arm in ("B", "E", "F") else OUT)
        else:
            endpoint_lora = engine.lora
            engine.lora = None
            try:
                assert engine.reset_cache()

                def recover(queries):
                    return engine.generate([replace(query, logprobs=0) for query in queries])

                actions, inputs, accounting = evaluation_actions(engine, base, arm, recover=recover)
            finally:
                engine.lora = endpoint_lora
                assert engine.reset_cache()
        accounting["recovery_gpu_seconds"] = monotonic() - started
        with policy.disable_adapter():
            initial = score(actions)
        write_json(baseline, {"logprobs": initial.tolist(), "inputs": inputs, "actions": actions,
                              "padding": padding, **accounting})
    reference = read(baseline)
    assert reference["padding"] == padding
    values = score(reference["actions"])
    write_json(report, {**distribution(np.abs(values - np.asarray(reference["logprobs"]))),
                        "outputs": len(reference["actions"]),
                        **{key: reference[key] for key in ("encoded_length_differs", "reconstructed_outputs",
                                                         "recovery_tokens", "recovery_gpu_seconds")},
                        "scope": comparison, "initial": source(baseline), "inputs": reference["inputs"]})


def evaluate(engine, policy, pad, padding, base, arm, step):
    path = OUT / base / arm / f"evaluation_{step}" / "timing.json"
    if path.is_file():
        return
    started = monotonic()
    if STAGE_D:
        from .ours_a13_train import evaluate_relay
        evaluate_relay(engine, base, arm, step, out=OUT)
    else:
        stage_c.evaluate(base, arm, step, engine=engine, out=OUT)
    measure_policy_change(engine, policy, pad, padding, base, arm, step)
    seconds = monotonic() - started
    write_json(path, {"gpu_seconds": seconds, "wall_seconds": seconds})


def schedule(base):
    from .ours_v3 import OUT as I7
    from .ours_v4_train import MAX_UPDATES

    path = OUT / base / "schedule.json"
    if path.is_file():
        return read(path)
    profiles = {arm: update_dir(base, arm, 1) / "summary.json" for arm in ("O", "GT")}
    ours, gt = map(read, profiles.values())
    pad_result = read(OUT / base / "padding.json")
    sampling = read(ROOT / pad_result["rollout"]["path"])["gpu_seconds"]
    seconds = {"O": ours["elapsed_seconds"] + sampling, "GT": gt["elapsed_seconds"]}
    # The unfinished arms share the GT replay path, but their reward rules
    # give different numbers of actions nonzero weights. Use the historical
    # relative replay workload for the step projection and record its source.
    history = {arm: stage_c.update_dir(stage_c.BASES[0], arm, 1) / "summary.json" for arm in ARMS[base]}
    prior = {arm: read(h) for arm, h in history.items()}
    for arm in ARMS[base][2:]:
        step_share = prior[arm]["computed_tokens"] / prior["GT"]["computed_tokens"]
        sample_share = prior[arm]["generation_seconds"] / prior["GT"]["generation_seconds"]
        seconds[arm] = (gt["sampling_seconds"] * sample_share + gt["old_logprob_seconds"]
                        + gt["steps_seconds"] * step_share)
    smoke = read(stage_c.SMOKE / "summary.json")["bases"][base]["cells"]
    a1, a3 = smoke["A1/k16"], smoke["A3/k16"]
    one_eval = a1["tasks"] * a1["timing"]["engine"]["mean"]
    probe_eval = a3["tasks"] * a3["timing"]["engine"]["mean"]
    eval_seconds = {arm: one_eval + gt["old_logprob_seconds"] for arm in seconds}
    eval_seconds["O"] += one_eval + probe_eval
    default_rows = sorted((I7 / base / "default").glob("musique*.json"))
    eval_seconds["1A"] = sum(read(path)["seconds"] for path in default_rows) + gt["old_logprob_seconds"]
    charged = budget_used(base)
    setup = float(a1["engine"]["load_seconds"]) + 30
    cap = stage_c.BUDGET[base]

    def projected(updates):
        total = charged + one_eval + eval_seconds["1A"] + gt["old_logprob_seconds"]
        for arm in ARMS[base]:
            iterations = updates - (arm in profiles)
            work = iterations * seconds[arm] + 2 * eval_seconds[arm]
            links = max(1, int(np.ceil(work / (7180 - setup))))
            total += work + links * setup
        return total

    forecasts = {str(n): projected(n) for n in range(2, MAX_UPDATES + 1, 2)}
    updates = max((int(n) for n, estimate in forecasts.items() if estimate <= cap), default=0)
    result = {"updates": updates, "optimizer_steps_per_update": 8, "already_charged_seconds": charged,
              "budget_seconds": cap, "forecast_seconds_per_arm_update": seconds,
              "forecast_seconds_per_arm_evaluation": eval_seconds, "load_seconds_per_link": setup,
              "projected_total_seconds": forecasts,
              "profiles": [source(p) for p in profiles.values()], "history": [source(p) for p in history.values()],
              "one_agent_sources": [source(p) for p in default_rows],
              "stage_a": source(stage_c.SMOKE / "summary.json")}
    write_json(path, result)
    return result


def completed(base, arm, updates):
    milestones = {updates // 2, updates} if updates > 1 else set()
    return ((update_dir(base, arm, updates) / "summary.json").is_file()
            and all((OUT / base / arm / f"evaluation_{step}" / "timing.json").is_file() for step in milestones))


def cell(base, arm, updates):
    from .ours_a42 import OUT as ADAPTER_CHECK, qwen_serving_adapter

    if completed(base, arm, updates):
        return
    adapter_check = read(ADAPTER_CHECK / base / "summary.json")
    assert adapter_check["passed"], "A42 requires vLLM and trainer adapter agreement before any update"
    use_qwen_export = "fixed_b_vs_c" in adapter_check
    if base == "qwen35_9b":
        assert (RUN == "train_a12_restart" or STAGE_D) == use_qwen_export
    transient_exports = set()

    def serving_checkpoint(step):
        if not step:
            return None
        path = checkpoint(base, arm, step)
        if not use_qwen_export:
            return path
        export = qwen_serving_adapter(path)
        if STAGE_D:
            transient_exports.add(export)
        return export

    started = monotonic()
    limit = int(environ["SWARM_A12_LINK_SECONDS"])
    padding_out = ROOT / "results/train_a13" if arm in ("P", "B", "E", "F") else OUT
    check = read(padding_out / base / "padding.json")
    assert check["passed"], "A12 training requires passing the padding check"
    padding = check["selected"]
    plan = read(OUT / base / "schedule.json") if updates > 1 and not STAGE_D else None
    milestones = {updates // 2, updates} if updates > 1 else set()
    done = 0
    while done < updates and (update_dir(base, arm, done + 1) / "summary.json").is_file():
        done += 1
    # vLLM registers its own Transformers configs on import. Load the
    # Hugging Face trainer first, then start vLLM's spawned worker.
    policy, optimizer, parameters, pad = load_trainer(
        base, checkpoint(base, arm, done) if done else None,
        resume_optimizer=not STAGE_D or done < updates)
    options = {}
    if arm in ("B", "E", "F"):
        from .ours_a16 import PROCESSOR

        options["logits_processors"] = [PROCESSOR]
    if arm in ("E", "F"):
        # vLLM's async GPU output copy failed in mixed prompt-prefill steps
        # during alias scoring, including with bounded request batches.
        options["async_scheduling"] = False
    engine = resident_engine(base, training=True, **options)
    try:
        if arm == "B":
            from .ours_a16 import factual_check

            factual_check(engine)
        elif arm == "E":
            from .ours_a17 import gate_check

            if not gate_check(engine):
                raise SystemExit(17)
        elif arm == "F":
            from .ours_a18 import diagnostics, log_rollout_timing, stop_after_evaluation

            diagnostics(engine)
        select_adapter(engine, serving_checkpoint(done), done)
        if done in milestones:
            evaluate(engine, policy, pad, padding, base, arm, done)
            if arm == "F":
                stop_after_evaluation(read(OUT / base / arm / f"evaluation_{done}/ungated/summary.json"), done)
        for step in range(done + 1, updates + 1):
            if step > done + 1:
                past = read(update_dir(base, arm, step - 1) / "summary.json")["elapsed_seconds"]
                evaluation = 0.0
                if step in milestones:
                    if plan:
                        evaluation = plan["forecast_seconds_per_arm_evaluation"][arm]
                    else:
                        prior_eval = OUT / base / arm / f"evaluation_{updates // 2}" / "timing.json"
                        if prior_eval.is_file():
                            evaluation = read(prior_eval)["gpu_seconds"]
                if monotonic() - started + past + evaluation + 30 > limit:
                    return
            result = train_update(engine, policy, optimizer, parameters, pad, padding, base, arm, step,
                                  save_optimizer=not STAGE_D or step < updates)
            if arm == "F":
                log_rollout_timing(result["amendment_18"])
            select_adapter(engine, serving_checkpoint(step), step)
            if step in milestones:
                evaluate(engine, policy, pad, padding, base, arm, step)
            if step > 1:
                previous = checkpoint(base, arm, step - 1)
                if step - 1 in milestones:
                    (previous / "optimizer.pt").unlink(missing_ok=True)
                else:
                    rmtree(previous)
            if arm == "F" and step in milestones:
                stop_after_evaluation(read(OUT / base / arm / f"evaluation_{step}/ungated/summary.json"), step)
    finally:
        engine.close()
        for export in transient_exports:
            if export.is_dir():
                rmtree(export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("padding", "remaining", "schedule", "cell", "completed"))
    parser.add_argument("base", choices=stage_c.BASES)
    parser.add_argument("arm", nargs="?")
    parser.add_argument("updates", nargs="?", type=int)
    args = parser.parse_args()
    if args.action == "remaining":
        print(max(0, stage_c.BUDGET[args.base] - budget_used(args.base) - 16))
    elif args.action == "schedule":
        print(schedule(args.base)["updates"])
    elif args.action == "completed":
        raise SystemExit(0 if completed(args.base, args.arm, args.updates) else 1)
    else:
        gate = read(stage_c.SMOKE / "summary.json")["bases"][args.base]["stage_c_parse_gate"]
        assert gate and gate["passed"], "Stage C requires a passing A1″ K=16 parse gate"
        if args.action == "padding":
            if not padding_check(args.base)["passed"]:
                raise SystemExit(1)
        else:
            if RUN == "train_a16":
                assert args.base == "qwen35_9b" and args.arm == "B" and args.updates == 8
            elif RUN == "train_a17":
                assert args.base == "qwen35_9b" and args.arm == "E" and args.updates == 8
            elif RUN == "train_a18":
                assert args.base == "qwen35_9b" and args.arm == "F" and args.updates == 8
            elif RUN == "train_a15":
                assert args.base == "qwen35_9b" and args.arm == "P" and args.updates == 8
            elif STAGE_D:
                from .ours_a13 import ARMS as stage_d_arms
                assert args.arm in stage_d_arms[args.base] and args.updates == 4
            else:
                assert args.arm in ARMS[args.base] and args.updates
            cell(args.base, args.arm, args.updates)


if __name__ == "__main__":
    guarded(main)
