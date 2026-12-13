"""Read-only (CPU): by number of gold hops (measurement only), EM, last hop on the final board, waves run,
answerer MORE decisions, and whether the deepest hop reached by wave 2 bounds L. Readouts: D0' (b'), P u8, B u8,
plus the frozen one-agent default if available. Also: answerer MORE samples in the training rollouts of P and B."""
import json, collections
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems

R = Path("/workspace/arr_swarm/results")
items = {i.id: i for i in problems()}
gold = dict(annotations(set(items)))
READ = [("D0' b'", R / "train_a15/qwen35_9b/D0/b"), ("P u8", R / "train_a15/qwen35_9b/P/evaluation_8/ungated"),
        ("B u8", R / "train_a16/qwen35_9b/B/evaluation_8/ungated"), ("B u4", R / "train_a16/qwen35_9b/B/evaluation_4/ungated")]


def load(d):
    return {r["problem"]: r for r in (json.loads(p.read_text()) for p in sorted(d.glob("musique_*.json")))}


print("hop counts on the 50 items:", dict(sorted(collections.Counter(len(gold[p]) for p in items).items())))
for name, d in READ:
    if not d.is_dir():
        print(name, "missing", d); continue
    rows = load(d)
    c = collections.Counter()
    for pid, r in rows.items():
        h = len(gold[pid])
        final = r["waves"][-1]["board"]
        L = any(hop_fact(dict(cd), gold[pid][-1]) for cd in final)
        deepest = max([k + 1 for k, hop in enumerate(gold[pid]) if any(hop_fact(dict(cd), hop) for cd in final)] or [0])
        c[(h, "n")] += 1; c[(h, "em")] += r["em"]; c[(h, "L")] += L; c[(h, "waves")] += len(r["waves"])
        c[(h, "deepest")] += deepest
        for w in r["waves"]:
            a = w.get("answerer")
            if a:
                c[(h, "answerer calls")] += 1
                c[(h, "MORE")] += a["text"].strip().upper().startswith("MORE")
    print(f"{name}:")
    for h in sorted({k[0] for k in c}):
        n = c[(h, "n")]
        print(f"   {h} hops: n {n:2d}  EM {c[(h, 'em')]:.0f}  L {c[(h, 'L')]}  waves {c[(h, 'waves')] / n:.2f}"
              f"  answerer calls {c[(h, 'answerer calls')]}  MORE {c[(h, 'MORE')]}  mean deepest hop on board {c[(h, 'deepest')] / n:.2f}")

for arm, base in (("P", R / "train_a15/qwen35_9b/P"), ("B", R / "train_a16/qwen35_9b/B")):
    for u in (1, 4, 8):
        p = base / f"update_{u}" / "rollout.json"
        if not p.is_file():
            continue
        rows = json.loads(p.read_text())["rows"]
        c = collections.Counter()
        for r in rows:
            for w in r["waves"]:
                for s in w.get("answerer_samples") or []:
                    t = s["text"].strip().upper()
                    c["samples"] += 1; c["MORE"] += t.startswith("MORE")
                a = w.get("answerer")
                if a:
                    c["calls"] += 1; c["sample0 MORE"] += a["text"].strip().upper().startswith("MORE")
        print(f"{arm} update {u}: answerer calls {c['calls']}, sample-0 MORE {c['sample0 MORE']}, all samples {c['samples']}, MORE samples {c['MORE']}")
