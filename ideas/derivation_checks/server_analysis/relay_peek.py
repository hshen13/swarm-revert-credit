# -*- coding: utf-8 -*-
"""Print file lists and key structures only (no text content) for the raw data and the pilot samples."""
import json
from pathlib import Path

from swarm.runtime import ROOT


def keys(o, depth=0, limit=2):
    if isinstance(o, dict):
        for k, v in list(o.items())[:40]:
            size = len(v) if hasattr(v, "__len__") and not isinstance(v, str) else ""
            print("  " * depth + f"{k}: {type(v).__name__} {size}")
            if depth < limit and isinstance(v, (dict, list)) and k not in ("prompt_ids", "completion_ids"):
                keys(v, depth + 1, limit)
    elif isinstance(o, list) and o:
        keys(o[0], depth, limit)


print("raw:", sorted(p.name for p in (ROOT / "data/raw").iterdir())[:40])
with (ROOT / "data/raw/musique_train.jsonl").open() as f:
    rec = json.loads(f.readline())
print("musique record keys:", sorted(rec.keys()))
print("decomposition keys:", sorted(rec["question_decomposition"][0].keys()), " paragraph keys:", sorted(rec["paragraphs"][0].keys()))
seed = ROOT / "results/pilot/seed/qwen35_9b"
print("seed datasets:", sorted(p.name for p in seed.iterdir()))
for ds in ("arxivmath_training", "musique", "livecodebench", "apps"):
    d = seed / ds
    if not d.is_dir():
        print(ds, "no dir")
        continue
    names = sorted(p.name for p in d.iterdir())
    print(ds, len(names), names[:30])
    for name in names:
        p = d / name
        if p.is_file() and p.suffix == ".json" and p.stat().st_size < 400_000_000 and name.startswith(("I1", "I0.")):
            data = json.loads(p.read_text())
            print("  ==", name, type(data).__name__, len(data))
            keys(data if isinstance(data, dict) else data[:1], 1, 3)
            break
