from dataclasses import dataclass
from time import monotonic
from . import ours_a19_ablation as ablation, ours_a19_lead as lead, ours_v4_train as stage_d
from .ours_a12 import load_trainer, replay, resident_engine, select_adapter, training_replay_batches
from .ours_a13 import QWEN, TOKEN_FIELDS
from .ours_a13_relay import run_batch
from .ours_a16 import PROCESSOR
from .ours_a42 import qwen_serving_adapter

UPDATES = 8

GROUP_SIZE = 4

def policy_step(policy, optimizer, parameters, pad, padding, actions, divisor, *, kl_coefficient=None,
                sampled_trajectory_gradient=False, old_logp=None, kl_divisor=None, dual_clip=None, base=QWEN):
    import torch

    from .training import ppo_loss, token_advantages

    started = monotonic()
    optimizer.zero_grad(set_to_none=True)
    loss_total, kl_total = 0.0, 0.0
    for batch in training_replay_batches(base, actions):
        if kl_coefficient:
            with torch.no_grad(), policy.disable_adapter():
                reference, _ = replay(policy, batch, pad, padding)
        logp, mask = replay(policy, batch, pad, padding)
        sum_tokens = kl_coefficient is None or sampled_trajectory_gradient
        if old_logp is not None:
            old = torch.cat([old_logp[id(call)] for call, _ in batch]).to(logp.device)
            advantage = token_advantages(logp, mask, batch)
            pg = ppo_loss(logp[mask], old, advantage, dual_clip=dual_clip)
            if not sum_tokens:
                lengths = mask.sum(dim=-1)
                pg = pg / lengths.repeat_interleave(lengths)
            loss = pg.sum() / divisor
        elif sum_tokens:
            # At the snapshot policy the clipped trajectory ratio is one. Its
            # derivative is the token-log-probability sum (or mean for GSPO).
            weights = logp.new_tensor([weight for _, weight in batch])
            loss = -((logp * mask).sum(dim=-1) * weights).sum() / divisor
        else:
            # A single synchronized step uses the unchanged trainer as its old policy.
            advantage = logp.new_tensor([weight for _, weight in batch]).unsqueeze(-1)
            pg = ppo_loss(logp, logp.detach(), advantage)
            loss = ((pg * mask).sum(dim=-1) / mask.sum(dim=-1)).sum() / divisor
        if kl_coefficient:
            log_ratio = (reference - logp).masked_fill(~mask, 0)
            kl = (log_ratio.expm1() - log_ratio).sum(dim=-1) / mask.sum(dim=-1)
            normalizer = kl_divisor or (len(actions) if sampled_trajectory_gradient else divisor)
            loss = loss + kl_coefficient * kl.sum() / normalizer
            kl_total += float(kl.detach().sum()) / normalizer
        loss.backward()
        loss_total += float(loss.detach())
    if not actions and old_logp is not None:
        for parameter in parameters:
            parameter.grad = torch.zeros_like(parameter)
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = monotonic() - started
    return {"loss": loss_total, "gradient_norm": float(norm), "actions": len(actions),
            "gpu_seconds": elapsed, "wall_seconds": elapsed,
            **({"dual_clip": dual_clip} if old_logp is not None and dual_clip is not None else {}),
            **({"mean_kl": kl_total, "kl_coefficient": kl_coefficient} if kl_coefficient is not None else {}),
            "prompt_tokens": sum(len(call["prompt_ids"]) for call, _ in actions),
            "completion_tokens": sum(len(call["completion_ids"]) for call, _ in actions),
            "cached_prompt_tokens": 0}

@dataclass
class PolicyBatch:
    actions: list
    divisor: int
    kl_coefficient: float | None = None
    sampled_trajectory_gradient: bool = False
    dual_clip: float | None = None

    def step(self, trainer, padding, actions, **options):
        return policy_step(*trainer, padding, actions, self.divisor, kl_coefficient=self.kl_coefficient,
                           sampled_trajectory_gradient=self.sampled_trajectory_gradient,
                           dual_clip=self.dual_clip, **options)
