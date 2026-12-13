"""Read-only (CPU). Per training update, how far the credit of exact holder outputs stands above the credit of all
holder outputs, in units of the update's overall credit scale.

Theory (policy gradient on a class share, Adam-normalized step): the log-odds of the exact class among wave-1 holder
outputs moves in proportion to
    r_u = (mean A over exact holder outputs - mean A over all holder outputs) / RMS(A over all reader outputs of the update).
The sign of the summed exact credit (F5/V1/V4) is not this quantity: a broadcast advantage gives exact and sentence
outputs of the same rollout the same credit.
Per arm: r_u per update, R = mean r_u over updates 1..last-1, and the change of the exact share from update 1 to the
mean over updates 2..last-1 (the share at update u reflects updates 1..u-1). Gold hops label outputs only.
Usage (from code/): PYTHONPATH=. .venv/bin/python ../amend/claude_contrast.py <arm folder> [...]"""
import json, sys
from math import fsum, sqrt
from pathlib import Path
from swarm.ours_a19_train import UPDATES, stage_d
from swarm.ours_a23 import TRAIN_GOLD
from swarm.ours_v4 import VALUE_CARD
from swarm.ours_v4_stage_a import annotations
from swarm.scoring import qa_normalize

train_ids = set(t for step in range(1, UPDATES + 1) for t in stage_d.task_ids(step, "F"))
gold = dict(annotations(train_ids, path=TRAIN_GOLD))
held = {}
for item in stage_d.train_items(sorted(train_ids)):
    hands = item.policy_input().policy_evidence_indices(stage_d.WIDTH)
    held[item.id] = [{qa_normalize(a) for hop in gold[item.id] if hop["paragraph"] in hand
                      for a in (hop["answer"], *hop["aliases"])} - {""} for hand in hands]


def kind(text, al):
    v = VALUE_CARD.fullmatch(text.strip())
    if v is None:
        return "NONE"
    val = qa_normalize(v["value"])
    if not val or val == "none":
        return "NONE"
    if val in al:
        return "exact"
    if any(a and a in val for a in al):
        return "sentence"
    return "other"


def share_exact(folder, u):
    p = folder / f"update_{u}" / "rollout.json"
    if not p.exists():
        return None
    n = x = 0
    for r in json.load(open(p))["rows"]:
        if r["problem"] not in held:
            continue
        for w in r["waves"][0]["readers"]:
            al = held[r["problem"]][w["share"]]
            if al:
                k = kind(w["call"]["text"], al)
                if k in ("exact", "sentence", "other", "NONE"):
                    n += 1
                    x += k == "exact"
    return x / n if n else None


def reader_outputs(folder, u):
    """Reader outputs of one update with the credit the arm's rule gave them, as dicts with problem, wave, share,
    text, advantage. S: s_sync(B) - s_sync(B minus cone) for posted cards, 0 otherwise (removals.json, the A22 rule).
    BL-MAGRPO-8: EM - task-group mean on every output. Other arms: their saved advantages.json (reader outputs)."""
    rp, ap, ro = (folder / f"update_{u}" / n for n in ("removals.json", "advantages.json", "rollout.json"))
    if ap.exists():
        return [e for e in json.load(open(ap))["outputs"] if e.get("wave") is not None and e.get("reader") is not None]
    if not ro.exists():
        return None
    rows = json.load(open(ro))["rows"]
    credit = None
    if folder.name == "S":
        if not rp.exists():
            return None
        rm = json.load(open(rp))
        credit = {(e["episode"], e["wave"], e["reader"]): rm["factual"][e["episode"]] - e["s_sync"] for e in rm["edits"]}
    elif folder.name == "BL-MAGRPO-8":
        grp = {}
        for r in rows:
            grp.setdefault(r["problem"], []).append(r["em"] or 0)
    else:
        return None
    outs = []
    for r in rows:
        for wv in r["waves"]:
            for x in wv["readers"] or []:
                if credit is not None:
                    a = credit.get((r["episode"], wv["wave"], x["reader"]), 0.0) if x.get("posted") else 0.0
                else:
                    g = grp[r["problem"]]
                    a = (r["em"] or 0) - sum(g) / len(g)
                outs.append({"problem": r["problem"], "episode": r["episode"], "wave": wv["wave"],
                             "share": x["share"], "text": x["call"]["text"], "advantage": a})
    return outs


for folder in map(Path, sys.argv[1:]):
    rs, rw, shares = {}, {}, {}
    for u in range(1, UPDATES + 1):
        outs = reader_outputs(folder, u)
        if not outs:
            continue
        scale = sqrt(fsum(e["advantage"] ** 2 for e in outs) / len(outs))
        hold = [e for e in outs if e["wave"] == 1 and e["problem"] in held and held[e["problem"]][e["share"]]]
        by = {"exact": [], "sentence": []}
        for e in hold:
            k = kind(e["text"], held[e["problem"]][e["share"]])
            if k in by:
                by[k].append(e["advantage"])
        m_all = fsum(e["advantage"] for e in hold) / max(1, len(hold))
        m_ex = fsum(by["exact"]) / len(by["exact"]) if by["exact"] else float("nan")
        m_se = fsum(by["sentence"]) / len(by["sentence"]) if by["sentence"] else float("nan")
        rs[u] = (m_ex - m_all) / scale if scale > 0 else float("nan")
        # Within-rollout part: exact credit minus the mean credit of holder outputs of the same rollout. A credit that is
        # broadcast to every output of a rollout has no within-rollout part; its contrast is all between rollouts.
        roll = {}
        for e in hold:
            roll.setdefault(e["episode"], []).append(e["advantage"])
        ex = [e for e in hold if kind(e["text"], held[e["problem"]][e["share"]]) == "exact"]
        w = fsum(e["advantage"] - fsum(roll[e["episode"]]) / len(roll[e["episode"]]) for e in ex) / max(1, len(ex))
        rw[u] = w / scale if scale > 0 else float("nan")
        shares[u] = share_exact(folder, u)
        print(f"{folder.name} u{u}: scale {scale:.4f} | exact n={len(by['exact'])} mean {m_ex:+.4f} | sentence "
              f"n={len(by['sentence'])} mean {m_se:+.4f} | holder mean {m_all:+.4f} | r {rs[u]:+.4f} | "
              f"r_within {rw[u]:+.4f} | exact share {shares[u]:.3f}")
    last = max(rs)
    drive = [rs[u] for u in range(1, last) if rs[u] == rs[u]]
    drive_w = [rw[u] for u in range(1, last) if rw[u] == rw[u]]
    later = [shares[u] for u in range(2, last) if shares.get(u) is not None]
    R = fsum(drive) / len(drive)
    Rw = fsum(drive_w) / len(drive_w)
    d = fsum(later) / len(later) - shares[1]
    print(f"SUMMARY {folder.name}: R {R:+.4f} | R_within {Rw:+.4f} over u1-u{last - 1} | exact share u1 "
          f"{shares[1]:.3f} -> mean u2-u{last - 1} {fsum(later) / len(later):.3f} (change {d:+.3f})")
