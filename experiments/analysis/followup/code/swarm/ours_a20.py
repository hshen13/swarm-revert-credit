from .ours_a12 import replay, training_replay_batches
from .ours_a13 import QWEN

def score_aliases(policy, pad, padding, boards, *, base=QWEN):
    import torch

    calls = [(alias, None) for group in boards for alias in group]
    scores = {}
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            for batch in training_replay_batches(base, calls):
                logp, mask = replay(policy, batch, pad, padding)
                for (call, _), value in zip(batch, (logp * mask).sum(dim=-1).tolist(), strict=True):
                    scores[id(call)] = value
    finally:
        policy.train(was_training)
    return [[scores[id(alias)] for alias in group] for group in boards]
