"""CPU-only behavioral deletion and exact score-function checks. No fitted agents."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import argparse
import json
from pathlib import Path

import task as t

check = t.check
EXPOSURES = ("A_router", "A_ledger", "B_router", "B_ledger")
METHODS = ("card","ewr","any")


@lru_cache(maxsize=None)
def reference(c, a, b):
    """Independent exhaustive solver. Enumerate B's quantities in reverse order."""
    candidates = {}
    for x in range(c[0],-1,-1):
        for y in range(c[1],-1,-1):
            for z in range(c[2],-1,-1):
                right = (x,y,z)
                left = tuple(u-v for u,v in zip(c,right))
                u = sum(n*v for n,v in zip(a,left))
                v = sum(n*v for n,v in zip(b,right))
                candidates[left] = u*v
    best = max(candidates.values())
    winners = [p for p,v in candidates.items() if v == best]
    return min(winners),len(winners)


def independent_label(w):
    valuation = tuple(w.ledgers[i][w.route[i]] for i in range(2))
    label, n = reference(w.stock, *valuation)
    check(n == 1 and label == t.gold(w), "incorrect or tied target")
    return label


def verify_worlds(split):
    """Bound any deterministic or randomized decision from partial observations."""
    cases = [w for b in split for w in b]
    for b in split:
        check(len(b) == 16 and len(set(b)) == 16 and len({w.stock for w in b}) == 1, "block shape")
        check(sorted(Counter(independent_label(w) for w in b).values()) == [4]*4, "unbalanced target")
    out = {}
    for n in range(5):
        for visible in combinations(range(4), n):
            bins = defaultdict(Counter)
            for w in cases:
                signals = (w.route[0],w.ledgers[0],w.route[1],w.ledgers[1])
                key = (w.stock,)+tuple(signals[j] for j in visible)
                bins[key][independent_label(w)] += 1
            bound = sum(max(bucket.values()) for bucket in bins.values())
            # A side's private value is known only if both its route and its ledger
            # are visible. Grant the decider all remaining observations for free.
            known = sum(set(pair) <= set(visible) for pair in ((0,1),(2,3)))
            check(bound * 2**(2-known) == len(cases), "single-view shortcut")
            name = "+".join(EXPOSURES[i] for i in visible) or "stock_only"
            out[name] = dict(transcripts=len(bins), optimal_hits=bound, n=len(cases), ceiling=bound/len(cases))
    return out


def correctness(w, board):
    action = t.decision(w.stock,board)
    reports = {r.side:r.valuation for r in board[1]}
    inputs = [reports.get(side,(1,1,1)) for side in range(2)]
    check(action == reference(w.stock,*inputs)[0], "allocator mismatch")
    return int(action == independent_label(w))


def score_delta(w, baseline, edited):
    return baseline - correctness(w,edited)


def deletions(worlds, mode):
    """Remove each primary source once. Other attempts remain unchanged."""
    errors = {m:Counter() for m in METHODS}
    oracle = Counter()
    for w in worlds:
        attempts = t.attempts_for(w,mode)
        board = t.rerun(attempts,w.ledgers)
        score = correctness(w,board)
        check(score == 1, "honest relay failed")
        for side in range(2):
            rm = t.SIDES[side]+"-main"
            actual = t.rerun(attempts,w.ledgers,rm)
            target = score_delta(w,score,actual)
            oracle[target] += 1
            for m in METHODS:
                alt = t.edit(board,rm,m)
                estimate = score_delta(w,score,alt)
                errors[m][estimate,target] += 1
    n = 2*len(worlds)
    out = {}
    for method, freq in errors.items():
        check(sum(freq.values()) == n, "missing intervention")
        out[method] = dict(n=n, mismatches=sum(v for (est,obs),v in freq.items() if est != obs),
                           mse=sum((est-obs)**2*v for (est,obs),v in freq.items())/n,
                           credit_sum=sum(est*v for (est,obs),v in freq.items()),
                           false_positive=freq[1,0], false_negative=freq[0,1])
    return dict(interventions=n,rerun_nonzero=oracle[1],estimates=out)


def gradients(worlds, mode):
    """Enumerate both Bernoulli policy choices at p=q=.5, with no parameter updates."""
    keys = ("team_return", "card", "ewr", "any", "rerun")
    accum = [{k:Counter() for k in keys} for _ in range(2)]
    for w in worlds:
        for actions in product((0,1),repeat=2):
            attempts = t.attempts_for(w,mode,actions)
            board = t.rerun(attempts,w.ledgers)
            reward = correctness(w,board)
            check(reward == actions[0]*actions[1], "wrong ticket was optimal")
            for side in range(2):
                rm = t.SIDES[side]+"-main"
                signed = 2*actions[side]-1
                for method in METHODS:
                    delta = score_delta(w,reward,t.edit(board,rm,method))
                    accum[side][method][signed*delta] += 1
                delta = score_delta(w,reward,t.rerun(attempts,w.ledgers,rm))
                accum[side]["rerun"][signed*delta] += 1
                accum[side]["team_return"][signed*reward] += 1
    output = {}
    for side,entries in zip(t.SIDES,accum):
        out = {}
        for method, freq in entries.items():
            n = sum(freq.values())
            check(n == len(worlds)*4, "action support incomplete")
            mean = Fraction(sum(k*v for k,v in freq.items()),2*n)
            second = Fraction(sum(k*k*v for k,v in freq.items()),4*n)
            out[method] = dict(n=n,mean=float(mean),variance=float(second-mean**2),
                               nonzero=n-freq[0],bias=float(mean-Fraction(1,8)))
        output[side] = out
    return output


def audit():
    splits = t.generate()
    all_stocks = [tuple(sorted(b[0].stock)) for blocks in splits.values() for b in blocks]
    check(len(all_stocks) == len(set(all_stocks)) == 64, "stock reused")
    check(min(map(sum,all_stocks)) >= 9, "stock overlaps previous task or calibration")
    out = {}
    for name,blocks in splits.items():
        worlds = [w for b in blocks for w in b]
        bounds = verify_worlds(blocks)
        modes = {}
        for mode in t.MODES:
            result = deletions(worlds,mode)
            # In alternate and duplicate treatments the second channel is a deterministic
            # copy of the *same routing action*. Removing just the main post is not the
            # gradient of that joint action. Exclude these modes from gradient comparisons.
            if mode in ("sole","adaptive"):
                result["proxy_gradient"] = gradients(worlds,mode)
            modes[mode] = result
        out[name] = dict(blocks=len(blocks),worlds=len(worlds),ceiling=bounds,modes=modes)
    return dict(version=t.VERSION,kind="balanced synthetic oracle check, no language-model results",
                splits=out,objective="Exact optimum. Retain invalid and suboptimal decisions as misses.",
                interventions="Delete one primary route after a truthful rollout. Recompute duplicate admission, "
                              "clerk reports and the fixed allocator. Estimates edit the stored board only.",
                gradients="Analytic finite-action average at p=q=0.5. Direct terminal return is uncentered. "
                          "p and q independently control two primary decisions. No model is trained.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    path = p.parse_args().output
    data = (json.dumps(audit(),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if path.exists():
        check(path.read_bytes() == data, "previous report differs")
    else:
        with path.open("xb") as f:
            f.write(data)
    print("Synthetic oracle checks passed on all three splits.")
