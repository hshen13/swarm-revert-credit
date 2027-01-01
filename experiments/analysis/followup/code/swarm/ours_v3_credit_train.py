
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
