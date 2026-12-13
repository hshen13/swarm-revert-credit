"""Read-only (CPU). Scores the sealed A24 baseline-law predictions V1-V8
(amend/A24_REVISED_PREDICTIONS_BASELINE_LAW.md, sha256 cc25f2e8..., sealed 2026-12-02T11:21:44Z) for one arm.

Per update:
  holder-exact credit sum and sign (wave-1 outputs incl. trained alternatives; same class rule as ours_a24_report)
  mean advantage over all wave-1 outputs (V5), batch EM (V5)
  training holder-exact rate in factual rollouts (V6-V8), and S's rate in the same update (V7)
  for BL-SHARP: share of |holder-exact credit| in (task, slot) groups whose outcome and removal terms are constant (V2)
Gold hops label outputs only.
Usage: python claude_a24_vchecks.py <arm>"""
import json, sys, collections
from math import fsum
from pathlib import Path
from swarm.ours_a19_train import UPDATES, stage_d
from swarm.ours_a23 import TRAIN_GOLD
from swarm.ours_a24 import OUT
from swarm.ours_v4 import VALUE_CARD
from swarm.ours_v4_stage_a import annotations
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize

arm = sys.argv[1]
base = OUT / arm
S_BASE = ROOT / "results/train_a22/qwen35_9b/S"
train_ids = set(t for step in range(1, UPDATES + 1) for t in stage_d.task_ids(step, "F"))
gold = dict(annotations(train_ids, path=TRAIN_GOLD))
held = {}
for item in stage_d.train_items(sorted(train_ids)):
    hands = item.policy_input().policy_evidence_indices(stage_d.WIDTH)
    held[item.id] = [{qa_normalize(a) for hop in gold[item.id] if hop["paragraph"] in hand
                      for a in (hop["answer"], *hop["aliases"])} - {""} for hand in hands]


def is_exact(problem, share, text):
    al = held[problem][share]
    v = VALUE_CARD.fullmatch(text.strip())
    return bool(al) and v is not None and qa_normalize(v["value"]) in al


def holder_rate(folder, u):
    p = folder / f"update_{u}" / "rollout.json"
    if not p.exists():
        return None, None
    rows = json.load(open(p))["rows"]
    n = x = 0
    for r in rows:
        for w in r["waves"][0]["readers"]:
            if held[r["problem"]][w["share"]]:
                n += 1
                x += is_exact(r["problem"], w["share"], w["call"]["text"])
    return x / n, rows


def sharp_constant_groups(u, rows):
    """(problem, slot) groups whose EM and removal outcome are the same in every rollout of the task."""
    outcomes = {}
    for f in sorted((base / f"update_{u}" / "ablations").glob("*.json")):
        outcomes.update(json.load(open(f))["outcomes"])
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["problem"]].append(r)
    const = set()
    for prob, rs in by_task.items():
        width = rs[0]["width"]
        for slot in range(width):
            em = {r["em"] for r in rs}
            rem = {outcomes[r["episode"]]["removed"][slot] for r in rs}
            if len(em) == 1 and len(rem) == 1:
                const.add((prob, slot))
    return const


print(f"arm {arm}")
pos = neg = zero = 0
rates, s_rates, below = [], [], 0
prev_em = None
v5_hits = v5_n = 0
v2_num = v2_den = 0.0
for u in range(1, UPDATES + 1):
    ap = base / f"update_{u}" / "advantages.json"
    if not ap.exists():
        continue
    outs = json.load(open(ap))["outputs"]
    w1 = [e for e in outs if e.get("wave") == 1]
    ex = [e for e in w1 if is_exact(e["problem"], e["share"], e["text"])]
    s = fsum(e["advantage"] for e in ex)
    pos += s > 0; neg += s < 0; zero += s == 0
    mean_w1 = fsum(e["advantage"] for e in w1) / max(1, len(w1))
    rate, rows = holder_rate(base, u)
    srate, _ = holder_rate(S_BASE, u)
    em = sum(r["em"] for r in rows) / len(rows) if rows else None
    line = (f"u{u}: holder-exact n={len(ex)} sum={s:+.4f} | mean w1 adv {mean_w1:+.4f} | batch EM {em:.3f}"
            f" | holder-exact rate {rate:.3f} (S {srate:.3f})")
    if 2 <= u <= 7:
        rates.append(rate); s_rates.append(srate); below += rate < srate
    if prev_em is not None and em != prev_em and mean_w1 != 0:
        v5_n += 1
        v5_hits += (mean_w1 > 0) == (em > prev_em)
    prev_em = em
    if arm == "BL-SHARP" and rows:
        const = sharp_constant_groups(u, rows)
        a_const = fsum(abs(e["advantage"]) for e in ex if (e["problem"], e["reader"]) in const)
        a_all = fsum(abs(e["advantage"]) for e in ex)
        v2_num += a_const; v2_den += a_all
        line += f" | V2 share of |credit| in outcome-constant groups {a_const / a_all if a_all else float('nan'):.3f}"
    print(line)
print(f"signs: + {pos}, - {neg}, 0 {zero}")
if rates:
    print(f"mean holder-exact rate u2-u7: {sum(rates)/len(rates):.3f} (S {sum(s_rates)/len(s_rates):.3f}); "
          f"below S in {below}/{len(rates)} updates")
print(f"V5 (mean w1 advantage sign = sign of batch EM change): {v5_hits}/{v5_n}")
if arm == "BL-SHARP":
    print(f"V2 pooled share: {v2_num / v2_den if v2_den else float('nan'):.3f}")
