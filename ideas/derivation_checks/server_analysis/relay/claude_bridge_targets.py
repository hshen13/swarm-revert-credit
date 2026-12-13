"""Read-only (CPU): precision/recall of constructed bridge targets built backward from the final answer only.
Rule (machine only; uses the gold FINAL answer aliases, as the registered last-hop targets do, and never the hop
annotation): level 0 = paragraphs in any share that contain a final-answer alias; a paragraph q of another share
whose text contains the title of a level-l paragraph joins level l+1 with target VALUE: <that title>.
Gold hops are read only to score the rule."""
import json, collections
from swarm.ours_v4 import contains
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import problems, train_items, VALUE_PLAN, read
from swarm.scoring import qa_normalize as N

K = 16


def title(t):
    return t.partition("\n")[0].strip()


def run(items, name, levels=3):
    gold = dict(annotations({i.id for i in items}))
    c = collections.Counter()
    for item in items:
        hops = gold.get(item.id)
        if not hops:
            continue
        task = item.policy_input()
        ev = task.evidence
        hands = task.policy_evidence_indices(K)
        share_of = {q: s for s, h in enumerate(hands) for q in h}
        aliases = {N(a) for a in item.answers} - {""}
        level = {q for q in share_of if any(contains(a, ev[q]) for a in aliases)}
        seen = set(level)
        gold_bridge = {h["paragraph"]: h for h in hops[:-1]}
        c["tasks"] += 1
        c["level-0 paragraphs (contain final alias)"] += len(level)
        c["level-0 contains gold last paragraph"] += hops[-1]["paragraph"] in level
        hit_any = set()
        for l in range(1, levels + 1):
            titles = {(q, title(ev[q])) for q in level if title(ev[q])}
            nxt = {}
            for q2 in share_of:
                if q2 in seen:
                    continue
                for q, t in titles:
                    if share_of[q2] != share_of[q] and contains(t, ev[q2]):
                        nxt.setdefault(q2, t)
            for q2, t in nxt.items():
                c[f"level-{l} targets"] += 1
                h = gold_bridge.get(q2)
                ok = h is not None and (contains(N(h["answer"]), N(t)) or contains(N(t), N(h["answer"])))
                c[f"level-{l} targets on a gold bridge paragraph with the gold value"] += ok
                c[f"level-{l} targets on a gold bridge paragraph"] += h is not None
                if ok:
                    hit_any.add(q2)
            seen |= set(nxt)
            level = set(nxt)
        c["gold bridge paragraphs"] += len(gold_bridge)
        c["gold bridge paragraphs given the right target"] += len(hit_any)
        c["first-hop paragraph given the right target"] += hops[0]["paragraph"] in hit_any
    print(name, json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))


run(problems(), "dev50")
run(train_items(read(VALUE_PLAN)["train"]), "train pool")
