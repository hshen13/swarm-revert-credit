"""Read-only (CPU). Amendment 22 training rollouts: per update, classify every reader output (gold hops of the training
items are used only to label, from data/raw/musique_train.jsonl) and sum the credit each class received.
S credit = s_sync(B) - s_sync(B minus cone) for posted cards (from removals.json), 0 otherwise (the A22 rule).
MAGRPO-8 credit = EM - task-group mean on every output.
Classes:
  w1-holder-{exact,sentence,other,NONE}   wave-1 reader whose share holds the first gold hop
  w1-holder-later-hop-*                   wave-1 reader whose share holds only later hops
  w1-non-{VALUE,NONE}                     wave-1 reader holding no gold hop
  relay-{exact,sentence,echo,other,NONE}  woken holder of hop h>=2 while hop h-1 is on the board and hop h is not
  woken-holder-other-situation-*          woken holder outside that situation
  woken-non-{echo,VALUE,NONE}             woken reader holding no gold hop
Usage: python claude_a22_classes.py <arm> [updates...]"""
import json, sys, collections
from pathlib import Path
from swarm.ours_v4_report import hop_fact
from swarm.ours_v4_stage_a import annotations
from swarm.ours_v4_train import train_items
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize as N

arm = sys.argv[1]
base = ROOT / "results/train_a22/qwen35_9b" / arm
ups = [int(u) for u in sys.argv[2:]] or sorted(int(p.name.split("_")[1]) for p in base.glob("update_*") if (p / "rollout.json").exists())


def aliases(h):
    return {N(a) for a in h.get("aliases", [h["answer"]])} | {N(h["answer"])}


def kind(isv, v, al, trig_board):
    if not isv or not v:
        return "NONE"
    if v in al:
        return "exact"
    if any(a and a in v for a in al):
        return "sentence"
    if v in trig_board:
        return "echo"
    return "other"


for u in ups:
    d = json.loads((base / f"update_{u}/rollout.json").read_text())
    rows = d["rows"]
    ids = sorted({r["problem"] for r in rows})
    gold = dict(annotations(set(ids), path=ROOT / "data/raw/musique_train.jsonl"))
    items = {i.id: i for i in train_items(ids)}
    credit = {}
    if arm == "S":
        rp = base / f"update_{u}/removals.json"
        if not rp.exists():
            print("update", u, "no removals.json (credit not computed)")
        else:
            rm = json.loads(rp.read_text())
            fac = rm["factual"]
            for e in rm["edits"]:
                credit[(e["episode"], e["wave"], e["reader"])] = fac[e["episode"]] - e["s_sync"]
    else:
        g = collections.defaultdict(list)
        for r in rows:
            g[r["problem"]].append(r["em"] or 0)
    cnt = collections.Counter(); posted = collections.Counter(); asum = collections.Counter(); apos = collections.Counter()
    checks = collections.defaultdict(collections.Counter)
    for r in rows:
        hops = gold.get(r["problem"], [])
        task = items[r["problem"]].policy_input(); hands = task.policy_evidence_indices(r["share_count"])
        if arm != "S":
            grp = g[r["problem"]]; adv = (r["em"] or 0) - sum(grp) / len(grp)
        for wv in r["waves"]:
            before = wv.get("board_before") or []
            bvals = {N(c["value"]) for c in before}
            for x in wv["readers"] or []:
                t = x["call"]["text"].strip(); isv = t.upper().startswith("VALUE")
                v = N(t.partition(":")[2]) if isv else ""
                hand = set(hands[x["share"]])
                held = [i for i, h in enumerate(hops) if h["paragraph"] in hand]
                trig = {N(q) for q in (x.get("triggers") or [])}
                if wv["wave"] == 1:
                    if 0 in held:
                        k = "w1-holder-" + kind(isv, v, aliases(hops[0]), set())
                    elif held:
                        al = set().union(*(aliases(hops[i]) for i in held))
                        k = "w1-holder-later-hop-" + kind(isv, v, al, set())
                    else:
                        k = "w1-non-" + ("VALUE" if isv else "NONE")
                else:
                    relay = [i for i in held if i >= 1 and any(hop_fact(dict(c), hops[i - 1]) for c in before)
                             and not any(hop_fact(dict(c), hops[i]) for c in before)]
                    if relay:
                        k = "relay-" + kind(isv, v, aliases(hops[relay[0]]), trig | bvals)
                    elif held:
                        al = set().union(*(aliases(hops[i]) for i in held))
                        k = "woken-holder-other-situation-" + kind(isv, v, al, trig | bvals)
                    else:
                        k = "woken-non-" + ("NONE" if not isv or not v else ("echo" if v in trig | bvals else "VALUE"))
                cnt[k] += 1
                posted[k] += bool(x.get("posted"))
                checks[k][x.get("check")] += 1
                if arm == "S":
                    a = credit.get((r["episode"], wv["wave"], x["reader"]), 0.0) if x.get("posted") else 0.0
                else:
                    a = adv
                asum[k] += a; apos[k] += abs(a)
    tot = sum(cnt.values())
    print(f"== {arm} update {u}: {len(rows)} rollouts, {tot} reader outputs, EM {sum((r['em'] or 0) for r in rows)}/{len(rows)}")
    relay_tot = sum(c for k, c in cnt.items() if k.startswith("relay-"))
    for k in sorted(cnt):
        sh = f" relay-share={cnt[k] / relay_tot:.3f}" if k.startswith("relay-") and relay_tot else ""
        top = ",".join(f"{c}:{n}" for c, n in checks[k].most_common(3))
        print(f"  {k:42s} n={cnt[k]:4d} posted={posted[k]:4d} sumA={asum[k]:+8.3f} sum|A|={apos[k]:7.3f}{sh}  checks[{top}]")
