# Read-only, CPU. On the saved smoke_v3 (I7) rollouts: what each machine-computable signal tells about
# whether ONE reader card added a gold hop fact to the board, measured against the MuSiQue hop annotation.
# Signals: team outcome Y, machine check M (card posted), chain use U (the card's answer span is reused by a
# later card of another reader or by the final answer). Nothing here is a model run; no GPU.
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/workspace/arr_swarm/code")
from swarm.scoring import qa_normalize  # noqa: E402
from swarm.tasks import load_problems  # noqa: E402

ROOT = Path("/workspace/arr_swarm")
OUT = ROOT / "results/smoke_v3"


def gold_hops():
    labels = {}
    with (ROOT / "data/raw/musique_dev.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            hops = []
            n = len(row["question_decomposition"])
            for index, hop in enumerate(row["question_decomposition"]):
                answers = [hop["answer"]]
                if hop["answer"] == row["answer"]:
                    answers.extend(row["answer_aliases"])
                position = "first" if index == 0 else "last" if index == n - 1 else "middle"
                aliases = {a for a in (qa_normalize(x) for x in answers) if a}
                hops.append((position, hop["paragraph_support_idx"], aliases))
            labels[f"musique:{row['id']}"] = hops
    return labels


def matches(aliases, text):
    normalized = f" {qa_normalize(text)} "
    return any(f" {alias} " in normalized for alias in aliases)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def loto(X, y, groups):
    """Leave-one-task-out logistic prediction of y from X."""
    pred = np.zeros(len(y))
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(set(y[tr])) < 2:
            pred[te] = y[tr].mean()
            continue
        pred[te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return pred


LABELS = gold_hops()
RECORDS = {item.id: item for item in load_problems("musique", "dev")}


def analyse(base, width):
    rows = [json.loads(p.read_text()) for p in sorted((OUT / base / f"b{width}").glob("*.json"))]
    if not rows:
        return
    cards = []          # one entry per reader output that could still change the board (used == True)
    hop_rows = []       # one entry per (task, gold hop)
    em_by_cover = defaultdict(list)
    for t, row in enumerate(rows):
        key = row["problem"]
        hands = RECORDS[key].policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
        owned = defaultdict(list)
        for h, (position, paragraph, aliases) in enumerate(LABELS[key]):
            owner, = (slot for slot, hand in enumerate(hands) if paragraph in hand)
            owned[owner].append((h, position, aliases))
        final = qa_normalize(row["answer"] or "")
        board = row["waves"][-1]["board"]
        raw_found, on_board = set(), set()
        for wave in row["waves"]:
            for write in wave["readers"]:
                if not write.get("used", True):
                    continue
                i = write["reader"]
                text = write["call"].get("text", "")
                posted = write["check"] == "posted"
                card = write["card"] or {}
                card_text = (card.get("answer", "") + "\n" + card.get("quote", "")) if card else ""
                gold = False
                for h, position, aliases in owned.get(i, ()):
                    if matches(aliases, text):
                        raw_found.add(h)
                    if posted and matches(aliases, card_text):
                        gold = True
                        on_board.add(h)
                use = False
                if posted:
                    a = qa_normalize(card.get("answer", ""))
                    if len(a) >= 2:
                        if final and (a in final or final in a):
                            use = True
                        for other in board:
                            if other["reader"] != i and other["wave"] > wave["wave"] and a in qa_normalize(other["quote"]):
                                use = True
                cards.append({"task": t, "wave": wave["wave"], "owner": bool(owned.get(i)), "status": write["check"],
                              "posted": posted, "gold": gold, "use": use, "Y": float(row["em"]),
                              "raw": any(matches(al, text) for _, _, al in owned.get(i, ()))})
        for h, (position, _, _) in enumerate(LABELS[key]):
            hop_rows.append((position, h in raw_found, h in on_board))
        n = len(LABELS[key])
        em_by_cover["all hops on board" if len(on_board) == n else "not all"].append(row["em"])
        em_by_cover["all hops written by their owner" if len(raw_found) == n else "not all written"].append(row["em"])

    print(f"\n== {base}  B={width}: {len(rows)} tasks, EM {np.mean([r['em'] for r in rows]):.2f}, "
          f"{len(cards)} reader outputs that could still change the board")
    # 1. where the hop facts are lost
    print("  1. gold hop facts: written by the owner at some wave (raw text) / reached the board")
    for pos in ("first", "middle", "last", "all"):
        sel = [r for r in hop_rows if pos == "all" or r[0] == pos]
        if sel:
            print(f"     {pos:<6} n={len(sel):>3}  written {np.mean([r[1] for r in sel]):.2f}   on board {np.mean([r[2] for r in sel]):.2f}")
    for name in ("all hops on board", "not all", "all hops written by their owner", "not all written"):
        v = em_by_cover[name]
        print(f"     tasks with {name:<32} n={len(v):>2}  EM {np.mean(v) if v else float('nan'):.2f}")
    a_on, a_not = em_by_cover["all hops on board"], em_by_cover["not all"]
    w_all = len(em_by_cover["all hops written by their owner"]) / len(rows)
    if a_on and a_not:
        pred = w_all * np.mean(a_on) + (1 - w_all) * np.mean(a_not)
        print(f"     series-model PREDICTION (not a result): if every written fact were posted, share of tasks with all hops "
              f"{len(a_on) / len(rows):.2f} -> {w_all:.2f}, EM {np.mean([r['em'] for r in rows]):.2f} -> {pred:.2f}")
    # 2. what readers do
    own = [c for c in cards if c["owner"]]
    non = [c for c in cards if not c["owner"]]
    print(f"  2. owners of a gold paragraph: {len(own)} outputs; fact in raw text {np.mean([c['raw'] for c in own]):.2f}; "
          f"posted {np.mean([c['posted'] for c in own]):.2f}; posted and gold {np.mean([c['gold'] for c in own]):.2f}")
    lost = Counter(c["status"] for c in own if c["raw"] and not c["gold"])
    print(f"     owner outputs with the fact in raw text that did not post it, by check result: {dict(lost)}")
    print(f"     non-owners: {len(non)} outputs; NONE {np.mean([c['status'] == 'none' for c in non]):.2f}; "
          f"posted (a card that is not a gold fact) {np.mean([c['posted'] for c in non]):.2f}")
    posted = [c for c in cards if c["posted"]]
    print(f"     posted cards {len(posted)}: gold fact {np.mean([c['gold'] for c in posted]):.2f}")
    # 3. signals against 'this output added a gold fact'
    g = np.array([c["gold"] for c in cards], float)
    Y = np.array([c["Y"] for c in cards])
    M = np.array([c["posted"] for c in cards], float)
    U = np.array([c["use"] for c in cards], float)
    task = np.array([c["task"] for c in cards])
    print(f"  3. signal about 'this reader output added a gold fact' over all {len(cards)} outputs (base rate {g.mean():.3f})")

    def lr(sig, name):
        c1 = sig[g == 1].mean() if (g == 1).any() else float("nan")
        c0 = sig[g == 0].mean()
        print(f"     {name:<46} P(signal | gold) {c1:.2f}   P(signal | not) {c0:.2f}   corr {corr(sig, g):5.2f}   R2 {corr(sig, g) ** 2:.3f}")

    lr(Y, "team outcome Y")
    lr(M, "machine check passed M")
    lr(U, "chain use U (posted and span reused)")
    for name, X in (("fused: Y + M", np.c_[Y, M, Y * M]), ("fused: M + U", np.c_[M, U]),
                    ("fused: Y + M + U", np.c_[Y, M, U, Y * M, Y * U])):
        p = loto(X, g, task)
        print(f"     {name:<46} left-out-task prediction: corr {corr(p, g):5.2f}   R2 {corr(p, g) ** 2:.3f}")
    # 4. among posted cards: can anything tell a gold fact from a distractor?
    sel = M == 1
    if sel.sum() > 20 and len(set(g[sel])) == 2:
        print(f"  4. among the {int(sel.sum())} posted cards (gold share {g[sel].mean():.2f}): signal about gold vs distractor")
        for name, sig in (("team outcome Y", Y), ("chain use U", U)):
            print(f"     {name:<46} P(signal | gold) {sig[sel & (g == 1)].mean():.2f}   P(signal | distractor) {sig[sel & (g == 0)].mean():.2f}"
                  f"   corr {corr(sig[sel], g[sel]):5.2f}")
        p = loto(np.c_[Y, U, Y * U][sel], g[sel], task[sel])
        print(f"     {'fused: Y + U':<46} left-out-task prediction: corr {corr(p, g[sel]):5.2f}")


for base, widths in (("qwen35_9b", (4, 8, 16)), ("gemma4_12b", (4, 16))):
    for width in widths:
        analyse(base, width)
