# -*- coding: utf-8 -*-
"""Print the key structure of one saved development row and one saved training row. Read-only, CPU, no text."""
from swarm.ours_v3 import OUT as SMOKE, problems, read
from swarm.ours_v3_credit import OUT as CREDIT


def keys(o, depth=0, limit=3):
    if isinstance(o, dict):
        for k, v in o.items():
            kind = type(v).__name__
            size = len(v) if hasattr(v, "__len__") and not isinstance(v, str) else ""
            print("  " * depth + f"{k}: {kind} {size}")
            if depth < limit and isinstance(v, (dict, list)) and k not in ("prompt_ids", "completion_ids", "token_logprobs", "sample_logprobs"):
                keys(v, depth + 1, limit)
    elif isinstance(o, list) and o:
        keys(o[0], depth, limit)


item = problems()[0]
row = read(SMOKE / "qwen35_9b" / "b16" / f"{item.id.replace(':', '_')}.json")
print("== development row")
keys(row)
stack = None
for wave in row["waves"]:
    for w in wave["readers"]:
        stack = w["call"].get("inference_stack")
        break
    break
print("inference_stack in call:", None if stack is None else {k: stack[k] for k in ("max_num_seqs", "enable_prefix_caching", "batch_invariant") if k in stack},
      "cache_block_size" in (stack or {}))
for base in ("qwen35_9b", "gemma4_12b"):
    for name in ("engine.json", "b16/engine.json"):
        p = SMOKE / base / name
        if p.is_file():
            e = read(p)
            print(base, name, {k: e[k] for k in e if "block" in k or "seqs" in k or "cache" in k or "batch" in k})
print("files in base dir:", sorted(x.name for x in (SMOKE / "qwen35_9b").iterdir())[:20])
train = read(CREDIT / "qwen35_9b" / "C1" / "update_1" / "rollout.json")
print("== training file")
keys({k: v for k, v in train.items() if k != "rows"}, limit=1)
print("rows", len(train["rows"]))
keys(train["rows"][0], limit=2)
