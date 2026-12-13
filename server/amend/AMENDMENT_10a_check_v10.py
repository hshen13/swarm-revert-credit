# -*- coding: utf-8 -*-
"""Leave-one-out credit: probability domain against log domain (exact enumeration / closed forms; no model output).

Series team: K parts, part k right with probability p. A graded answerer gives the gold answer probability
    P(B) = m * prod_k a_k,   a_k = hi if part k is right else lo   (0 < lo < hi <= 1).
lo -> 0 is the hard AND.  Two leave-one-out credits for part k, 'removed' meaning a_k is replaced by lo:
    probability domain:  P(B) - P(B without k) = m * (a_k - lo) * prod_{j != k} a_j
    log domain:          log P(B) - log P(B without k) = log a_k - log lo
R2 = Var(E[t_k | credit]) / Var(t_k): how much the credit tells about whether part k was right.
"""
import itertools
import math


def r2_of(signal_values):
    """signal_values: list of (probability, t_k, signal). Returns Var(E[t|signal]) / Var(t)."""
    p = sum(w * t for w, t, _ in signal_values)
    groups = {}
    for w, t, s in signal_values:
        a, b = groups.get(round(s, 12), (0.0, 0.0))
        groups[round(s, 12)] = (a + w, b + w * t)
    return sum(tot * (num / tot - p) ** 2 for tot, num in groups.values() if tot > 0) / (p * (1 - p))


def credits(K, p, m, lo, hi):
    prob, log = [], []
    for others in itertools.product((0, 1), repeat=K - 1):
        w_o = math.prod(p if o else 1 - p for o in others)
        rest = math.prod(hi if o else lo for o in others)
        for t in (0, 1):
            w = w_o * (p if t else 1 - p)
            a = hi if t else lo
            prob.append((w, t, m * (a - lo) * rest if lo > 0 else m * a * rest))
            log.append((w, t, math.log(a) - math.log(lo) if lo > 0 else float(t)))
    return r2_of(prob), r2_of(log)


def odds(x):
    return x / (1 - x)


print("1. Hard AND (lo = 0, hi = 1): the exact change of the success probability when one part is removed")
print("   has the same ceiling as the outcome itself, odds(p^K) / odds(p)")
print("   K    p     R2 enumerated   odds(p^K)/odds(p)")
for K in (2, 4, 8, 16):
    for p in (0.75, 0.9):
        v, _ = credits(K, p, 1.0, 0.0, 1.0)
        print(f"  {K:>2}  {p:.2f}     {v:.4f}          {odds(p ** K) / odds(p):.4f}")

print("\n2. Graded answerer (a part that is wrong multiplies the answer probability by lo/hi instead of 0)")
print("   observed with a small relative noise the probability-domain credit is not usable; here it is exact,")
print("   so both domains identify t_k. What differs is the SIZE of the signal the gradient sees:")
print("   K    lo/hi   mean |prob-domain credit| when part k is right   log-domain credit when right")
for K in (4, 16):
    for ratio in (0.5, 0.1, 0.01):
        hi, lo, p, m = 1.0, ratio, 0.75, 0.6
        mean_prob = sum(math.prod(p if o else 1 - p for o in others) * m * (hi - lo) * math.prod(hi if o else lo for o in others)
                        for others in itertools.product((0, 1), repeat=K - 1))
        print(f"  {K:>2}   {ratio:<5}   {mean_prob:.5f}                                         {math.log(hi) - math.log(lo):.3f}")

print("\n3. Additivity: sum of log-domain leave-one-out credits equals log P(B) - log P(empty board) exactly")
K, lo, hi = 6, 0.2, 0.9
worst = 0.0
for ts in itertools.product((0, 1), repeat=K):
    full = sum(math.log(hi if t else lo) for t in ts)
    empty = K * math.log(lo)
    worst = max(worst, abs((full - empty) - sum(math.log(hi if t else lo) - math.log(lo) for t in ts)))
print(f"   max abs gap over all 2^{K} boards: {worst:.1e}")
