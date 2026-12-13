"""Read-only (CPU). Gold hops are read only to score; no rule below reads them.

A. Arm O training rollouts (stage D1, updates 1-4): how often the registered A13 none role (reach walked only
   through cards already on the board) falls on readers that hold a gold chain paragraph, by hop position.
B. Paragraph-level reach (machine rule from evidence text, question text and final-answer aliases only):
   back(d)  = alias paragraphs, then any paragraph whose text contains the title of a reached paragraph (d links);
   fwd(d)   = paragraphs whose title appears in the question, then any paragraph whose title appears in the text
              of a reached paragraph (d links).
   none = slots holding no alias and no paragraph in the chosen reach.  Report none slots per task and chain
   holders that would be labelled none.
C. Bridge targets on question-to-answer title paths (fwd meets back): a paragraph q on such a path gets
   VALUE: <title of the next paragraph on a shortest path to an alias paragraph>.  Precision/recall vs gold."""
import json, collections, statistics as st
from pathlib import Path
from swarm.ours_v4 import contains
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems, train_items, VALUE_PLAN, read
from swarm.ours_a13_credit import relay_roles
from swarm.scoring import qa_normalize as N

K = 16
BASE = Path("/workspace/arr_swarm/results/train_a13/qwen35_9b/O")
ROWS = {u: json.loads((BASE / f"update_{u}" / "rollout.json").read_text())["rows"] for u in (1, 2, 3, 4)}
ROLL_IDS = list(dict.fromkeys(r["problem"] for u in ROWS for r in ROWS[u]))
ALL = {i.id: i for i in list(problems()) + list(train_items(read(VALUE_PLAN)["train"])) + list(train_items(ROLL_IDS))}
GOLD = dict(annotations(set(ALL)))


def title(t):
    return t.partition("\n")[0].strip()


def same_value(a, b):
    a, b = N(a), N(b)
    return bool(a and b) and (a == b or contains(a, b) or contains(b, a))


# ---------------------------------------------------------------- A
print("A. registered A13 none role on arm-O training rollouts")
for u in (1, 2, 3, 4):
    rows = ROWS[u]
    c = collections.Counter()
    for r in rows:
        item = ALL[r["problem"]]
        task = item.policy_input()
        sup = list(task.supporting)
        if not sup:
            continue
        hands = task.policy_evidence_indices(r["share_count"])
        slot = {q: s for s, h in enumerate(hands) for q in h}
        roles = relay_roles(item, task, hands, r["waves"][-1]["board"])
        chain_slots = {slot[q] for q in sup}
        n = len(sup)
        c["rollouts"] += 1
        c[f"rollouts ({n} supporting)"] += 1
        on_board = any(N(cd["value"]) in roles.aliases for cd in r["waves"][-1]["board"])
        c[f"rollouts with an alias card ({n} supporting)"] += on_board
        c["none slots"] += len(roles.none)
        c["none slots holding a supporting paragraph"] += len(roles.none & chain_slots)
        c["supporting holders (non-last) in rollouts with an alias card"] += on_board * len(chain_slots - roles.last)
        c[f"rollouts where some supporting holder is none ({n} supporting)"] += bool(roles.none & chain_slots)
        # wave-1 NONE targets actually written for supporting holders (one per observation)
        for w in r["waves"]:
            for x in (w["readers"] or []):
                if x["reader"] in roles.none:
                    c["NONE-target observations"] += 1
                    c["NONE-target observations on supporting holders"] += x["reader"] in chain_slots
    print(f"  update {u}:", json.dumps(dict(sorted(c.items())), ensure_ascii=False))


# ---------------------------------------------------------------- B, C
def reach(ev, seeds, step, d):
    level = {q: 0 for q in seeds}
    frontier = set(seeds)
    for l in range(1, d + 1):
        nxt = {q2 for q2 in range(len(ev)) if q2 not in level and any(step(q, q2) for q in frontier)}
        for q2 in nxt:
            level[q2] = l
        frontier = nxt
    return level


def analyse(items, name, d=3):
    c = collections.Counter()
    for item in items:
        hops = GOLD.get(item.id)
        if not hops:
            continue
        task = item.policy_input()
        ev = task.evidence
        T = [title(p) for p in ev]
        hands = task.policy_evidence_indices(K)
        slot = {q: s for s, h in enumerate(hands) for q in h}
        aliases = {N(a) for a in item.answers} - {""}
        alias_p = {q for q in range(len(ev)) if any(contains(a, ev[q]) for a in aliases)}
        anchors = {q for q in range(len(ev)) if T[q] and contains(T[q], task.question)}
        # back: q2 joins when its text names the title of a reached paragraph q (q2 -> q is a forward link)
        back = reach(ev, alias_p, lambda q, q2: slot[q2] != slot[q] and T[q] and contains(T[q], ev[q2]), d)
        fwd = reach(ev, anchors, lambda q, q2: slot[q2] != slot[q] and T[q2] and contains(T[q2], ev[q]), d)
        chain = [h["paragraph"] for h in hops]
        c["tasks"] += 1
        c["alias paragraphs"] += len(alias_p)
        c["question-anchor paragraphs"] += len(anchors)
        c["first-hop paragraph is a question anchor"] += chain[0] in anchors
        for nm, keep in (("back", set(back)), ("fwd", set(fwd)), ("back|fwd", set(back) | set(fwd)),
                         ("back&fwd path", {q for q in set(back) & set(fwd)} | alias_p)):
            on = {slot[q] for q in keep} | {slot[q] for q in alias_p}
            none = set(range(K)) - on
            c[f"[{nm}] none slots"] += len(none)
            c[f"[{nm}] chain holders labelled none"] += len({slot[q] for q in chain} & none)
            c[f"[{nm}] first-hop holder labelled none"] += slot[chain[0]] in none
        # C: bridge targets on fwd-meets-back paths
        hit = set()
        for q in set(back) & set(fwd):
            if q in alias_p:
                continue
            nexts = [q2 for q2 in back if back[q2] == back[q] - 1 and slot[q2] != slot[q] and T[q2] and contains(T[q2], ev[q])]
            if not nexts:
                continue
            c["C targets"] += 1
            c["C targets with one next paragraph"] += len(nexts) == 1
            val = T[nexts[0]]
            gh = {h["paragraph"]: h for h in hops[:-1]}.get(q)
            c["C targets on a gold bridge paragraph"] += gh is not None
            ok = gh is not None and any(same_value(val, a) for a in [gh["answer"], *gh.get("aliases", [])])
            c["C targets on a gold bridge paragraph with the gold value"] += ok
            if ok:
                hit.add(q)
        c["gold bridge paragraphs"] += len(hops) - 1
        c["C gold bridge paragraphs given the right target"] += len(hit)
        c["C first-hop paragraph given the right target"] += chain[0] in hit
    n = c["tasks"]
    if not n:
        print(name, "no annotated tasks")
        return
    print(name, f"(per-task none slots of {K}: " + ", ".join(
        f"{nm} {c[f'[{nm}] none slots']/n:.1f}" for nm in ("back", "fwd", "back|fwd", "back&fwd path")) + ")")
    print(json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))


print("B/C. paragraph-level reach and path targets")
analyse(problems(), "dev50")
analyse(train_items(read(VALUE_PLAN)["train"]), "train pool")
analyse(train_items(ROLL_IDS), "stage-D training tasks")
