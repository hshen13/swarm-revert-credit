from os import environ
import numpy as np
from . import ours_v4_train as stage_c
from .ours_v3 import read
from .ours_v3_credit_train import batches_for_replay, replay_batch
from .runtime import SEED
from .smoke import qualified_engine

RUN = environ.get("SWARM_A12_RUN", "train_a12")

STAGE_D = RUN in ("train_a13", "train_a15", "train_a16", "train_a17", "train_a18")

PAD_LIMIT = 0.02

ENGINE_MEMORY = 0.45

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

def distribution(values):
    return {"tokens": int(values.size), "mean": float(values.mean()),
            "p99": float(np.quantile(values, 0.99)), "max": float(values.max())}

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
