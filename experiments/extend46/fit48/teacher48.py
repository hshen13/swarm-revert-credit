"""No-generation likelihoods of annotated training answers on the current policy."""
from hashlib import sha256
from time import monotonic
import json, math
from .ours_a12 import right_padded_replay, training_replay_batches
from .ours_a13 import QWEN

PATH = "trainer_forward48"


def score_board_queries(trainer, export, queries, folder):
    """Score one fixed list of factual/edited boards without touching the optimizer."""
    import torch
    policy, _, _, pad = trainer
    calls = [call for group in queries for call in group]
    if not queries or not all(queries) or any(not c["prompt_ids"] or not c["completion_ids"] or
            c["temperature"] != 1 or c.get("terminal_token_ids") or
            len(c["prompt_ids"])+len(c["completion_ids"])>40960 for c in calls):
        raise ValueError("invalid teacher-forced prefix or suffix")
    results = [None] * len(calls)
    started = monotonic()
    was_training = policy.training
    batches = []
    try:
        policy.eval()
        with torch.no_grad():
            for batch in training_replay_batches(QWEN, [(c,i) for i,c in enumerate(calls)]):
                values, mask = right_padded_replay(policy, batch, pad)
                batches.append([idx for _,idx in batch])
                for (c,index), row, keep in zip(batch,values.detach().cpu(),mask.detach().cpu(),strict=True):
                    prompt, target = c["prompt_ids"], c["completion_ids"]
                    logp = row[keep].tolist()
                    if (results[index] is not None or len(logp)!=len(target) or
                        not all(math.isfinite(v) and v<=1e-6 for v in logp)):
                        raise ValueError("invalid log likelihood")
                    signature = sha256(json.dumps([prompt,target],separators=(",",":")).encode()).hexdigest()
                    results[index] = dict(tokens=logp, inputs_sha256=signature,
                                          prompt_tokens=len(prompt),completion_tokens=len(target))
    finally:
        policy.train(was_training)
    elapsed = monotonic()-started
    stream = iter(results)
    groups = [[next(stream) for _ in g] for g in queries]
    if not all(results) or next(stream,None) is not None:
        raise ValueError("missing or extra training answer")
    return dict(log_scores=[[math.fsum(r["tokens"]) for r in g] for g in groups],
                score_paths=[PATH]*len(groups), trainer_calls=groups, microbatches=batches,
                prompt_tokens=sum(r["prompt_tokens"] for r in results),
                completion_tokens=sum(r["completion_tokens"] for r in results),
                cached_prompt_tokens=0, wall_seconds=elapsed, gpu_seconds=elapsed, load_seconds=0,
                scorer_stack=dict(base=QWEN,backend=PATH,torch=str(torch.__version__),policy="current",
                                  temperature=1.,padding="right",training=False,no_grad=True,
                                  suffix="ANSWER: alias",generated_tokens=0))
