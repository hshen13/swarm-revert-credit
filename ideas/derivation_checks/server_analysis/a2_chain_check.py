# -*- coding: utf-8 -*-
"""Read-only CPU check on the saved amendment 09 rollouts at B = 16: is the task, as structure I7 runs it,
a chain (AND over hops) at all?  Prints aggregates only.

1. EM by which gold hop facts are on the final board.
2. The last-hop owner: in which wave is the last-hop fact first posted, and was the bridge fact
   (the hop just before it) already on the board the owner could see?
3. The last-hop owner's rate of posting the last-hop fact per output, with and without the bridge visible.
4. How many posted cards carry a span that is NOT the final answer while the last-hop card is on board,
   and EM by that count (selection among candidates).
"""
from collections import defaultdict

from swarm.ours_v3 import OUT as SMOKE, problems, read
from swarm.ours_v3_credit import gold_labels, rollout_signals
from swarm.ours_v3_report import matches

WIDTH = 16


def rate(pairs):
    n = len(pairs)
    return f"{sum(pairs)}/{n} ({sum(pairs) / n:.2f})" if n else "0/0"


def analyse(base):
    items = problems()
    labels = gold_labels("dev", {item.id for item in items})
    em_by = defaultdict(list)
    first_wave = defaultdict(int)
    bridge_seen_at_post = []
    post_rate = defaultdict(list)
    em_by_rivals = defaultdict(list)
    for item in items:
        row = read(SMOKE / base / f"b{WIDTH}" / f"{item.id.replace(':', '_')}.json")
        hops = labels[item.id]
        last = len(hops) - 1
        slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
        owners = {p: reader for reader, hand in enumerate(slots) for p in hand}
        owner_of = [owners[p] for _, p, _ in hops]
        posted_wave = {}          # hop -> first wave in which its fact was posted by its owner
        last_owner_outputs = []   # (wave, posted the last-hop fact)
        rivals = 0
        for write, posted, _ in rollout_signals(row):
            card = write["card"]
            wave = None
            for w in row["waves"]:
                if write in w["readers"]:
                    wave = w["wave"]
                    break
            text = (card["answer"] + "\n" + card["quote"]) if posted else ""
            carried = {h for h, (_, _, aliases) in enumerate(hops)
                       if posted and owner_of[h] == write["reader"] and matches(aliases, text)}
            for h in carried:
                posted_wave.setdefault(h, wave)
            if write["reader"] == owner_of[last]:
                last_owner_outputs.append((wave, last in carried))
            if posted and last not in carried:
                rivals += 1
        on_board = set(posted_wave)
        key = ("all hops on board" if len(on_board) == len(hops)
               else "last hop on board, an earlier one missing" if last in on_board
               else "last hop not on board, some earlier hop on board" if on_board
               else "no gold hop fact on board")
        em_by[key].append(int(row["em"]))
        if last in on_board:
            em_by_rivals["0-3 other cards" if rivals <= 3 else "4-7 other cards" if rivals <= 7
                         else "8+ other cards"].append(int(row["em"]))
            first_wave[posted_wave[last]] += 1
            bridge = last - 1
            bridge_seen_at_post.append(int(bridge in posted_wave and posted_wave[bridge] < posted_wave[last]))
        # per output of the last-hop owner, up to and including the first time it posts the fact
        done = False
        for wave, hit in last_owner_outputs:
            if done:
                break
            bridge = last - 1
            visible = bridge in posted_wave and posted_wave[bridge] < wave
            post_rate["bridge visible to the owner" if visible else "bridge not visible"].append(int(hit))
            done = hit

    print(f"\n===== {base}, B = {WIDTH}, {len(items)} tasks =====")
    print("1. EM by gold facts on the final board")
    for key in ("all hops on board", "last hop on board, an earlier one missing",
                "last hop not on board, some earlier hop on board", "no gold hop fact on board"):
        print(f"   {key:<52} EM {rate(em_by[key])}")
    print("2. wave in which the last-hop fact was first posted:",
          ", ".join(f"wave {w}: {n}" for w, n in sorted(first_wave.items())))
    print(f"   bridge fact already on the board at that moment: {rate(bridge_seen_at_post)}")
    print("3. last-hop owner posts the last-hop fact, per output")
    for key in ("bridge not visible", "bridge visible to the owner"):
        print(f"   {key:<32} {rate(post_rate[key])}")
    print("4. EM when the last-hop card is on board, by number of other posted cards")
    for key in ("0-3 other cards", "4-7 other cards", "8+ other cards"):
        print(f"   {key:<18} EM {rate(em_by_rivals[key])}")


for base in ("qwen35_9b", "gemma4_12b"):
    analyse(base)
