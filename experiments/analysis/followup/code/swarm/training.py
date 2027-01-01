
def ppo_loss(new_logp, old_logp, advantage, clip=0.2, *, dual_clip=None):
    import torch

    ratio = (new_logp - old_logp).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    if dual_clip is not None:
        objective = torch.where(advantage < 0, torch.maximum(objective, dual_clip * advantage), objective)
    return -objective

def token_advantages(values, mask, actions):
    if all(not isinstance(weight, tuple) for _, weight in actions):
        return values.new_tensor([weight for _, weight in actions])[:, None].expand_as(values)[mask]
    flattened = []
    for call, weight in actions:
        length = len(call["completion_ids"])
        per_token = weight if isinstance(weight, tuple) else (weight,) * length
        if len(per_token) != length:
            raise ValueError("Each completion token requires exactly one advantage")
        flattened.extend(per_token)
    return values.new_tensor(flattened)
