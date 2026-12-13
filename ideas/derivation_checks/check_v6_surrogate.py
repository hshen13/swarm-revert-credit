# -*- coding: utf-8 -*-
"""Exact checks for DERIVATION_v6 proposition 29 (the swarm surrogate).

J(theta') = E_theta[ sum_T g(a_T) prod_{j in T} rho_j prod_{j not in T} (1 - rho_j) ]
Enumeration on toy games. Not model results.
Run:  python -I check_v6_surrogate.py
"""
import itertools
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script directory
from check_v6 import GAMES, T, gate_greedy, gate_topm, probs  # noqa: E402


def subsets(n):
    for r in range(n + 1):
        for c in itertools.combinations(range(n), r):
            yield c


def make_g(v, gate=None):
    """g(a, T): value of the board built from the posts in T (after the gate, if any)"""
    def g(a, Tset):
        if gate is None:
            return v(tuple(a[j] for j in Tset))
        S = gate(a, tuple(Tset))
        return v(tuple(a[j] for j in S))
    return g


def tables(N, g):
    """for every tuple a: g on every subset, and the first- and second-order differences"""
    out = {}
    subs = list(subsets(N))
    for a in itertools.product(range(T), repeat=N):
        gv = {s: g(a, s) for s in subs}
        full = tuple(range(N))
        D1 = [gv[full] - gv[tuple(i for i in full if i != j)] for j in range(N)]
        D2 = {}
        for j in range(N):
            for k in range(j + 1, N):
                D2[(j, k)] = (gv[full] - gv[tuple(i for i in full if i != j)]
                              - gv[tuple(i for i in full if i != k)]
                              + gv[tuple(i for i in full if i not in (j, k))])
        out[a] = (gv, D1, D2)
    return out


def J_direct(N, p, tab):
    full = tuple(range(N))
    return sum(float(np.prod([p[t] for t in a])) * tab[a][0][full] for a in tab)


def estimators(N, p, q, tab):
    """expectations under p of: plain IS, first-order, second-order, full multilinear; and their variances"""
    full = tuple(range(N))
    r = q / p
    m = {k: 0.0 for k in ("is", "o1", "o2", "ml")}
    s = {k: 0.0 for k in m}
    for a, (gv, D1, D2) in tab.items():
        pa = float(np.prod([p[t] for t in a]))
        rho = [r[t] for t in a]
        e_is = gv[full] * float(np.prod(rho))
        e1 = gv[full] + sum((rho[j] - 1) * D1[j] for j in range(N))
        e2 = e1 + sum((rho[j] - 1) * (rho[k] - 1) * D2[(j, k)] for (j, k) in D2)
        eml = 0.0
        for sset, val in gv.items():
            w = 1.0
            for j in range(N):
                w *= rho[j] if j in sset else (1 - rho[j])
            eml += w * val
        for k, e in (("is", e_is), ("o1", e1), ("o2", e2), ("ml", eml)):
            m[k] += pa * e
            s[k] += pa * e * e
    var = {k: s[k] - m[k] ** 2 for k in m}
    return m, var


def kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


def tr_step(N, p, tab, eps, order):
    """maximise the order-1 / order-2 / exact surrogate over q subject to KL(p||q) <= eps"""
    def neg(th):
        q = probs(th)
        m, _ = estimators(N, p, q, tab)
        return -m[order]
    th0 = np.log(p)
    best = None
    for start in [th0] + [th0 + 0.3 * d for d in np.eye(T)] + [th0 - 0.3 * d for d in np.eye(T)]:
        res = minimize(neg, start, method="SLSQP",
                       constraints=[{"type": "ineq", "fun": lambda th: eps - kl(p, probs(th))}],
                       options={"maxiter": 200, "ftol": 1e-12})
        if kl(p, probs(res.x)) <= eps + 1e-8 and (best is None or res.fun < best.fun):
            best = res
    return probs(best.x)


def run(label, N, v, gate, p0):
    g = make_g(v, gate)
    tab = tables(N, g)
    print(f"\n[{label}] N={N}")
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(4):
        p = probs(rng.normal(size=T))
        q = probs(rng.normal(size=T))
        m, var = estimators(N, p, q, tab)
        Jq = J_direct(N, q, tab)
        worst = max(worst, abs(m["ml"] - Jq), abs(m["is"] - Jq))
    print(f"  multilinear surrogate and plain importance weighting both equal J(theta') for random pairs: max abs diff = {worst:.2e}")
    p = np.array(p0, float)
    J0 = J_direct(N, p, tab)
    # error of the truncations and variance of the estimators along the gradient direction
    g1 = np.zeros(T)
    for a, (gv, D1, D2) in tab.items():
        pa = float(np.prod([p[t] for t in a]))
        for j in range(N):
            e = -p.copy()
            e[a[j]] += 1
            g1 += pa * D1[j] * e
    print(f"  start policy ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}), J = {J0:.4f}")
    print("  step along the gradient:  KL      true gain   order-1 pred   order-2 pred   var(plain IS)  var(order-1)  var(multilinear)")
    for step in (0.5, 1.0, 2.0, 4.0):
        q = probs(np.log(p) + step * g1 / np.linalg.norm(g1))
        m, var = estimators(N, p, q, tab)
        Jq = J_direct(N, q, tab)
        print(f"    {step:4.1f}                  {kl(p, q):.3f}   {Jq - J0:+.4f}     {m['o1'] - J0:+.4f}        {m['o2'] - J0:+.4f}"
              f"        {var['is']:.4f}        {var['o1']:.4f}        {var['ml']:.4f}")
    print("  one trust-region step, true gain of the maximiser of each surrogate:")
    print("    KL radius   order-1    order-2    exact")
    for eps in (0.02, 0.05, 0.1, 0.2, 0.4):
        row = []
        for order in ("o1", "o2", "ml"):
            q = tr_step(N, p, tab, eps, order)
            row.append(J_direct(N, q, tab) - J0)
        print(f"    {eps:5.2f}      {row[0]:+.4f}   {row[1]:+.4f}   {row[2]:+.4f}")
    print("  ten trust-region steps at radius 0.2, J after each step:")
    for order in ("o1", "o2"):
        pp = p.copy()
        traj = []
        for _ in range(10):
            pp = tr_step(N, pp, tab, 0.2, order)
            traj.append(J_direct(N, pp, tab))
        print(f"    {order}: " + " ".join(f"{x:.3f}" for x in traj))


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    for name in ("split", "crowd", "counts"):
        run(f"{name}, all posts written", 4, GAMES[name], None, (0.75, 0.15, 0.10))
    run("split, top-2 gate by per-post score", 5, GAMES["split"],
        lambda a, ix: gate_topm(a, ix, (2, 1, 0), 2), (0.3, 0.3, 0.4))
    gcache = {}

    def gval(types):
        if types not in gcache:
            gcache[types] = GAMES["split"](types)
        return gcache[types]
    run("split, board-aware gate", 5, GAMES["split"],
        lambda a, ix: gate_greedy(a, ix, gval, 3), (0.6, 0.1, 0.3))
