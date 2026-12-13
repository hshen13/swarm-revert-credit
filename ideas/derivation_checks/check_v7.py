# -*- coding: utf-8 -*-
"""Checks for the division-of-labour model of a swarm (DERIVATION_v7).

A task is split into K parts; sub-agent k writes a_k; t_k in {0,1} says whether the part is right (latent);
the team outcome is Y = t_1 * ... * t_K; a rubric gives a score s(a_k) for each part.
Exact enumeration on a toy with four output types, plus closed-form arithmetic.
The numbers are properties of the toy and of example constants. They are not model results.
Run:  python -I check_v7.py
"""
import itertools
import math

import numpy as np
from scipy.optimize import minimize

A = 4  # output types: 0 right+clear, 1 right+unclear, 2 wrong+visible, 3 wrong+looks right


def softmax(th):
    e = np.exp(th - np.max(th))
    return e / e.sum()


# ---------------------------------------------------------------- 1. redundancy
def check_redundancy():
    print("1. Same number of calls, two ways to use them (perfect per-part check, n tries)")
    print("   p     K    n   whole task n times   each part up to n times")
    for p in (0.5, 0.7, 0.9):
        for K in (4, 8, 16):
            n = 4
            sys_lvl = 1 - (1 - p ** K) ** n
            comp_lvl = (1 - (1 - p) ** n) ** K
            print(f"   {p:.1f}  {K:3d}  {n:2d}      {sys_lvl:8.4f}             {comp_lvl:8.4f}")


# ---------------------------------------------------------------- 2. odds x likelihood ratio, cost
def emax_geom(q, K, jmax=10000):
    """E[max of K i.i.d. geometric(q) on {1,2,...}]"""
    tot = 0.0
    for j in range(jmax):
        term = 1 - (1 - (1 - q) ** j) ** K
        tot += term
        if term < 1e-13:
            break
    return tot


def check_odds_and_cost():
    print("\n2. Accept-or-redo with an imperfect check (false accept alpha, false reject beta)")
    p, alpha, beta = 0.7, 0.10, 0.15
    c, u = p * (1 - beta), (1 - p) * alpha
    post = c / (c + u)
    lhs = post / (1 - post)
    rhs = p / (1 - p) * (1 - beta) / alpha
    print(f"   odds after acceptance {lhs:.4f} = prior odds x likelihood ratio {rhs:.4f}; "
          f"part right {p:.2f} -> {post:.4f}; acceptance per try {c + u:.3f}")
    print("   K   unchecked p^K   checked   rounds (parts in parallel)   whole-task attempts until all parts right")
    for K in (4, 8, 16, 32, 64):
        print(f"   {K:2d}    {p ** K:10.2e}   {post ** K:7.4f}        {emax_geom(c + u, K):6.2f}"
              f"                       {1 / p ** K:12.1f}")
    print("   Rubric items needed so that the whole task is right with probability 0.9 (each item passes a right part "
          "0.9 and a wrong part 0.3):")
    a1, a0, delta = 0.9, 0.3, 0.1
    lam = np.linspace(0.001, 0.999, 999)
    chern = float(np.max(-np.log(a1 ** lam * a0 ** (1 - lam) + (1 - a1) ** lam * (1 - a0) ** (1 - lam))))
    kl = a1 * math.log(a1 / a0) + (1 - a1) * math.log((1 - a1) / (1 - a0))
    print(f"   one item: log likelihood ratio of a pass {math.log(a1 / a0):.3f} nats, KL {kl:.3f}, Chernoff information {chern:.3f}")
    for K in (4, 8, 16, 32, 64, 256):
        need = math.log(K / delta) - math.log(p / (1 - p))  # log-odds still missing per part (union bound)
        m = max(0, math.ceil(need / math.log(a1 / a0)))
        print(f"   K = {K:3d}: {m} items per part")


# ---------------------------------------------------------------- 3. gradient estimators
def all_tuples(K):
    return np.array(list(itertools.product(range(A), repeat=K)), dtype=int)


def estimator_stats(K, pi, tau, s):
    """exact mean and total variance of several estimators of grad J, J = P(Y=1) = p^K"""
    tup = all_tuples(K)
    Pa = np.prod(pi[tup], axis=1)
    Tk, Sk = tau[tup], s[tup]
    T = np.prod(Tk, axis=1)
    S = np.prod(Sk, axis=1)
    S_minus = S[:, None] / Sk
    p = float(pi @ tau)
    ph = float(pi @ s)
    mu = ph ** (K - 1)
    onehot = np.eye(A)[tup]                       # n, K, A
    psi = onehot - pi[None, None, :]
    true = K * p ** (K - 1) * (pi * tau - p * pi)
    J = p ** K

    def stat(w1, w0):
        """w1, w0: weights (n, K) when Y = 1 and when Y = 0"""
        e1 = np.einsum("nk,nka->na", w1, psi)
        e0 = np.einsum("nk,nka->na", w0, psi)
        mean = (Pa * T) @ e1 + (Pa * (1 - T)) @ e0
        second = (Pa * T) @ np.sum(e1 ** 2, axis=1) + (Pa * (1 - T)) @ np.sum(e0 ** 2, axis=1)
        bias = np.linalg.norm(mean - true) / np.linalg.norm(true)
        var = second - mean @ mean
        return bias, var

    ones = np.ones_like(Sk)
    out = {}
    out["team outcome"] = stat(ones * (1 - J), ones * (0 - J))
    out["rubric product as reward"] = stat(ones * (S[:, None] - ph ** K), ones * (S[:, None] - ph ** K))
    with np.errstate(divide="ignore", invalid="ignore"):
        r0 = np.where((1 - S[:, None]) > 1e-12, Sk * (1 - S_minus) / (1 - S[:, None]), 1.0)
    out["posterior credit"] = stat(mu * (1 - ph) * ones, mu * (r0 - ph))
    cv = (S_minus - mu) * Sk + mu * ph
    out["team outcome minus what the rubric says about the others"] = stat(1 - cv, 0 - cv)
    return out, np.linalg.norm(true)


def check_estimators():
    print("\n3. Gradient estimators for the sub-agents (exact mean and variance; policy (0.35, 0.25, 0.25, 0.15))")
    pi = np.array([0.35, 0.25, 0.25, 0.15])
    scen = {
        "rubric exact": (np.array([1.0, 1.0, 0.0, 0.0]), None),
        "rubric calibrated, parts noisy": (np.array([0.95, 0.7, 0.2, 0.05]), None),
        "rubric coarse (sees clear / unclear only)": (np.array([1.0, 1.0, 0.0, 0.0]), "coarse"),
        "rubric fooled by type 3": (np.array([1.0, 1.0, 0.0, 0.0]), np.array([0.9, 0.4, 0.1, 0.8])),
        "rubric uninformative": (np.array([1.0, 1.0, 0.0, 0.0]), "flat"),
    }
    for K in (4, 8):
        print(f"  K = {K}")
        for name, (tau, s) in scen.items():
            if s is None:
                s = tau.copy()
            elif isinstance(s, str) and s == "coarse":
                hi = pi[0] / (pi[0] + pi[3])
                lo = pi[1] / (pi[1] + pi[2])
                s = np.array([hi, lo, lo, hi])
            elif isinstance(s, str) and s == "flat":
                s = np.full(A, float(pi @ tau))
            s = np.clip(s, 1e-6, 1 - 1e-6)
            res, gn = estimator_stats(K, pi, tau, s)
            v_team = res["team outcome"][1]
            print(f"   {name}")
            for est, (bias, var) in res.items():
                print(f"     {est:58s} relative bias {bias:6.3f}   variance / team variance {var / v_team:7.4f}")


# ---------------------------------------------------------------- 4. rubric fitted from team outcomes only
def check_bag_likelihood():
    print("\n4. Rubric fitted from team outcomes only (likelihood P(Y=1 | parts) = product of scores)")
    tau = np.array([0.95, 0.7, 0.2, 0.05])
    pi = np.array([0.35, 0.25, 0.25, 0.15])
    for K in (2, 4, 6):
        tup = all_tuples(K)
        Pa = np.prod(pi[tup], axis=1)
        T = np.prod(tau[tup], axis=1)

        def nll(z):
            s = 1 / (1 + np.exp(-z))
            S = np.clip(np.prod(s[tup], axis=1), 1e-12, 1 - 1e-12)
            return -float(Pa @ (T * np.log(S) + (1 - T) * np.log(1 - S)))
        best = None
        for seed in range(3):
            z0 = np.random.default_rng(seed).normal(size=A)
            r = minimize(nll, z0, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        s_hat = 1 / (1 + np.exp(-best.x))
        # finite sample
        rng = np.random.default_rng(1)
        n = 4000
        a = rng.choice(A, size=(n, K), p=pi)
        y = (rng.random((n, K)) < tau[a]).all(axis=1).astype(float)

        def nll_s(z):
            s = 1 / (1 + np.exp(-z))
            S = np.clip(np.prod(s[a], axis=1), 1e-9, 1 - 1e-9)
            return -float(np.mean(y * np.log(S) + (1 - y) * np.log(1 - S)))
        r2 = minimize(nll_s, np.zeros(A), method="L-BFGS-B")
        s_fin = 1 / (1 + np.exp(-r2.x))
        print(f"   K = {K}: population fit max error {np.max(np.abs(s_hat - tau)):.1e};"
              f" 4000 tasks ({int(y.sum())} successes): fitted {np.round(s_fin, 2)} against truth {tau}")


# ---------------------------------------------------------------- 5. what RL on the rubric does
def check_dynamics():
    print("\n5. Training on 'passed the rubric' against training on the outcome (exact expected updates, 400 steps)")
    tau = np.array([1.0, 1.0, 0.0, 0.0])
    K = 8
    th0 = np.log(np.array([0.35, 0.25, 0.25, 0.15]))

    def run(kind, steps=400, eta=0.3):
        th = th0.copy()
        ident = 0.0
        for _ in range(steps):
            pi = softmax(th)
            if kind == "coarse":
                hi = pi[0] / (pi[0] + pi[3])
                lo = pi[1] / (pi[1] + pi[2])
                s = np.array([hi, lo, lo, hi])
                g = s - pi @ s
            elif kind == "fooled":
                s = np.array([0.8, 0.4, 0.1, 0.9])
                c, u = pi @ (tau * s), pi @ ((1 - tau) * s)
                sc = (pi * tau * s) @ s / c
                su = (pi * (1 - tau) * s) @ s / u
                g = s - pi @ s
                th2 = th + 1e-4 * g
                p2 = softmax(th2)
                d = (math.log(p2 @ (tau * s)) - math.log(p2 @ ((1 - tau) * s))) - (math.log(c) - math.log(u))
                ident = max(ident, abs(d / 1e-4 - (sc - su)))
            else:  # outcome
                p = pi @ tau
                g = (tau - p) / p
            th = th + eta * g
        pi = softmax(th)
        return pi, ident
    for kind, label in (("coarse", "reward = coarse rubric, re-calibrated on the policy every step"),
                        ("fooled", "reward = fixed rubric that scores type 3 highest"),
                        ("outcome", "reward = outcome (what the corrected estimator follows in expectation)")):
        pi, ident = run(kind)
        p = float(pi @ tau)
        extra = f"; law for the log-odds of precision holds to {ident:.1e}" if kind == "fooled" else ""
        print(f"   {label}: part right {p:.3f}, whole task p^{K} = {p ** K:.3f}{extra}")


# ---------------------------------------------------------------- 6. exact gradient under accept-or-redo
def check_retry_gradient():
    print("\n6. Gradient of 'right given accepted' under accept-or-redo")
    tau = np.array([1.0, 1.0, 0.0, 0.0])
    s = np.array([0.9, 0.5, 0.1, 0.6])
    th = np.array([0.2, -0.1, 0.3, -0.4])

    def logprec(t):
        pi = softmax(t)
        return math.log(pi @ (tau * s)) - math.log(pi @ s)
    fd = np.array([(logprec(th + 1e-6 * e) - logprec(th - 1e-6 * e)) / 2e-6 for e in np.eye(A)])
    pi = softmax(th)
    c, q = pi @ (tau * s), pi @ s
    prec = c / q
    psi = np.eye(A) - pi[None, :]
    form = (pi * s * (tau / prec - 1) / q) @ psi
    print(f"   formula E[psi * s * (t/precision - 1)]/q against finite differences: max abs diff = {np.max(np.abs(fd - form)):.1e}")


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    check_redundancy()
    check_odds_and_cost()
    check_estimators()
    check_bag_likelihood()
    check_dynamics()
    check_retry_gradient()
