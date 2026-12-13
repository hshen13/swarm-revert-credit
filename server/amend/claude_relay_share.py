"""Read-only (CPU). Credit share of answer-carrying behaviours, per arm and update, with the arm's own advantages.
Behaviour classes use only the task answer (allowed for measurement): an output 'carries the answer' if its VALUE
normalizes to a gold alias (exact) or contains one (sentence). Types: wave-1 reader, woken reader.
  share_b = sum_{m in type} A_m (1[m in b] - p_b) / sqrt(sum_all A_m^2 len_m)."""
import json, sys, math, collections
from swarm.ours_a19_train import joint_actions, drmas_actions, JOINT_POLICY_GRADIENT
from swarm import ours_a19_atgrpo as atgrpo
from swarm.ours_v4_train import train_items
from swarm.scoring import qa_normalize as N

def kind(call):
    a = call.get("action", ""); 
    if "answerer" in a: return "answerer"
    return "wave1" if a.startswith("wave:1:") else "woken"

base = sys.argv[1]
for arm in sys.argv[2:]:
    print("ARM", arm)
    tot = collections.Counter()
    for u in range(1, 9):
        try: rows = json.load(open(f"{base}/{arm}/update_{u}/rollout.json"))["rows"]
        except FileNotFoundError: break
        items = {i.id: i for i in train_items(sorted({r["problem"] for r in rows}))}
        alias = {}
        for pid, it in items.items():
            al = getattr(it, "aliases", None) or getattr(it, "answers", None) or [getattr(it, "answer", "")]
            if isinstance(al, str): al = [al]
            alias[pid] = {N(a) for a in al if a}
        call_pid = {}
        for r in rows:
            for wv in r["waves"]:
                for x in wv["readers"]: call_pid[id(x["call"])] = r["problem"]
        if arm == "BL-DrMAS": acts = drmas_actions(rows, penalize_content_rejections=True)
        elif arm == "BL-ATGRPO": acts = atgrpo.actions(rows)
        else: acts = joint_actions(rows, JOINT_POLICY_GRADIENT[arm])
        # map calls to problems by text match fallback
        by_text = {}
        for r in rows:
            for wv in r["waves"]:
                for x in wv["readers"]: by_text.setdefault((x["call"]["action"], x["call"]["text"]), r["problem"])
        cls = []
        R2 = 0.0
        for call, a in acts:
            k = kind(call); R2 += a * a * max(1, len(call.get("completion_ids") or []))
            if k == "answerer": continue
            pid = call_pid.get(id(call)) or by_text.get((call.get("action"), call.get("text")))
            t = call.get("text", ""); v = N(t.partition(":")[2]) if t.strip().upper().startswith("VALUE") else ""
            al = alias.get(pid, set())
            exact = bool(v) and v in al
            sent = bool(v) and not exact and any(x and x in v for x in al)
            cls.append((k, a, exact, sent))
        R = math.sqrt(R2)
        line = {"u": u}
        for k in ("wave1", "woken"):
            sub = [c for c in cls if c[0] == k]
            if not sub: continue
            for name, idx in (("exact", 2), ("sent", 3)):
                p = sum(c[idx] for c in sub) / len(sub)
                C = sum(c[1] * (c[idx] - p) for c in sub)
                line[f"{k}:{name} n={sum(c[idx] for c in sub)}/{len(sub)}"] = round(C / R, 4)
                tot[f"{k}:{name}:share"] += C / R; tot[f"{k}:{name}:n"] += sum(c[idx] for c in sub)
        print(json.dumps(line))
    print("SUM over updates", json.dumps({k: round(v, 3) for k, v in tot.items()}))
