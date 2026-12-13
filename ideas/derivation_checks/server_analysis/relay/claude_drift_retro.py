"""Read-only (CPU). Retrodiction of the Adam credit-share law on saved baseline runs.
For each arm/update: recompute the arm's per-output advantages with its own code on the saved rollout, then
  C_k = sum_{m in type k} A_m (1[m writes VALUE] - p_k)   (signed credit mass on 'write VALUE' in type k)
  R   = sqrt(sum_m A_m^2 * len_m)                           (Adam normalization: total credit RMS)
and the observed VALUE rate p_k at this update's rollout and the next one. Types: wave-1 reader, woken reader."""
import json, sys, math, collections
from swarm.ours_a19_train import joint_actions, drmas_actions, JOINT_POLICY_GRADIENT
from swarm import ours_a19_atgrpo as atgrpo

def kind(call):
    a = call.get("action", "")
    if "answerer" in a: return "answerer"
    w = int(a.split(":")[1]) if a.startswith("wave:") else 0
    return "wave1" if w == 1 else "woken"

def is_value(call):
    return call.get("text", "").strip().upper().startswith("VALUE")

def logit(p): p = min(max(p, 1e-3), 1 - 1e-3); return math.log(p / (1 - p))

base = sys.argv[1]
for arm in sys.argv[2:]:
    rows_by_u = {}
    for u in range(1, 9):
        try: rows_by_u[u] = json.load(open(f"{base}/{arm}/update_{u}/rollout.json"))["rows"]
        except FileNotFoundError: break
    out = []
    for u, rows in rows_by_u.items():
        if arm == "BL-DrMAS": acts = drmas_actions(rows, penalize_content_rejections=True)
        elif arm == "BL-ATGRPO": acts = atgrpo.actions(rows)
        else: acts = joint_actions(rows, JOINT_POLICY_GRADIENT[arm])
        n = collections.Counter(); v = collections.Counter()
        for call, a in acts:
            k = kind(call); n[k] += 1; v[k] += is_value(call)
        p = {k: v[k] / n[k] for k in n if k != "answerer"}
        C = collections.Counter(); R2 = 0.0
        for call, a in acts:
            k = kind(call); R2 += a * a * max(1, len(call.get("completion_ids") or []))
            if k in p: C[k] += a * (is_value(call) - p[k])
        R = math.sqrt(R2) if R2 > 0 else float("nan")
        out.append({"u": u, "n": dict(n), "p_value": {k: round(x, 3) for k, x in p.items()},
                    "C/R": {k: round(C[k] / R, 4) for k in p}, "R": round(R, 3)})
    print("ARM", arm)
    for i, o in enumerate(out):
        nxt = out[i + 1]["p_value"] if i + 1 < len(out) else None
        dz = {k: round(logit(nxt[k]) - logit(o["p_value"][k]), 3) for k in o["p_value"] if nxt and k in nxt} if nxt else None
        print(json.dumps({**o, "dz_obs_next": dz}))
