# -*- coding: utf-8 -*-
"""Numerical checks for the relay chapters of the derivation (v11).  Sections continue check_v12.py.

Exact enumeration on small softmax policies.  Toy numbers are illustrations, not results.  Run: python check_v13.py
"""
import math

import numpy as np

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print(f"   [{'pass' if cond else 'FAIL'}] {name}")


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def numgrad(f, theta, eps=1e-6):
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        d = np.zeros_like(theta)
        d[i] = eps
        g[i] = (f(theta + d) - f(theta - d)) / (2 * eps)
    return g


# --------------------------------------------------------------------------------------------------------------
print("S29  relay of two readers: gradient for the earlier reader, by what the later reader is shown")
# reader 1 actions: the right pair in two wordings, a wrong value under the right key, an irrelevant card, nothing
# reader 2 actions: right final card, wrong final card, nothing;  Y = 1 iff reader 2 writes the right final card
A1 = ("right_a", "right_b", "wrong_value", "irrelevant", "none")
CONTENT = {"right_a": "right", "right_b": "right", "wrong_value": "wrong_value", "irrelevant": "irrelevant", "none": "none"}
KIND = {"right_a": "right", "right_b": "right", "wrong_value": "wrong", "irrelevant": "wrong", "none": "none"}
N1 = len(A1)


def setting(sufficient):
    obs = ("right", "wrong_value", "irrelevant", "none") if sufficient else A1
    see = (lambda a: CONTENT[a]) if sufficient else (lambda a: a)
    return obs, see


def J_of(theta, sufficient):
    obs, see = setting(sufficient)
    p1 = softmax(theta[:N1])
    t2 = {o: theta[N1 + 3 * i: N1 + 3 * i + 3] for i, o in enumerate(obs)}
    return sum(p1[i] * softmax(t2[see(a)])[0] for i, a in enumerate(A1))


def grouped(p1, Q, score, key):
    """Local form with one value per group: sum over groups other than 'none' of (mean Q - Q_none) grad P(group)."""
    groups = {}
    for i, a in enumerate(A1):
        groups.setdefault(key[a], []).append(i)
    P = {g: sum(p1[i] for i in idx) for g, idx in groups.items()}
    Qm = {g: sum(p1[i] * Q[i] for i in idx) / P[g] for g, idx in groups.items()}
    local = sum((Qm[g] - Qm["none"]) * sum(p1[i] * score[i] for i in idx) for g, idx in groups.items() if g != "none")
    spread = {g: sum(p1[i] * (Q[i] - Qm[g]) * score[i] for i in idx) for g, idx in groups.items()}
    return local, spread, P, Qm


rng = np.random.default_rng(29)
for sufficient in (True, False):
    obs, see = setting(sufficient)
    theta = rng.normal(size=N1 + 3 * len(obs))
    p1 = softmax(theta[:N1])
    t2 = {o: theta[N1 + 3 * i: N1 + 3 * i + 3] for i, o in enumerate(obs)}
    Q = np.array([softmax(t2[see(a)])[0] for a in A1])
    grad = numgrad(lambda th: J_of(th, sufficient), theta)
    exact = grad[:N1]
    score = np.eye(N1) - p1
    by_content, spread_c, _, _ = grouped(p1, Q, score, CONTENT)
    by_kind, spread_k, P, Qm = grouped(p1, Q, score, KIND)
    name = "only checked content shown" if sufficient else "wording shown"
    print(f"   {name}: |exact - sum over contents| {np.abs(exact - by_content).max():.1e}; |exact - right/wrong form| {np.abs(exact - by_kind).max():.1e}; "
          f"spread inside the wrong class {np.linalg.norm(spread_k['wrong']):.4f}, inside the right class {np.linalg.norm(spread_k['right']):.4f}")
    check(f"{name}: exact = right/wrong form + spread inside each class", np.abs(exact - by_kind - spread_k["wrong"] - spread_k["right"]).max() < 1e-7)
    if sufficient:
        check("only checked content shown: the sum over contents is exact", np.abs(exact - by_content).max() < 1e-7)
        check("only checked content shown: no spread inside the right class (one right content)", np.linalg.norm(spread_k["right"]) < 1e-12)
        check("only checked content shown: the right/wrong form is not exact when wrong contents differ in value", np.abs(exact - by_kind).max() > 1e-4)
    else:
        idx = [i for i, a in enumerate(A1) if KIND[a] == "right"]
        sd = math.sqrt(sum(p1[i] * (Q[i] - Qm["right"]) ** 2 for i in idx) / P["right"])
        s2 = sum(p1[i] * float(score[i] @ score[i]) for i in idx) / P["right"]
        bound = P["right"] * sd * math.sqrt(s2)
        print(f"        spread inside the right class {np.linalg.norm(spread_k['right']):.4f} <= P(right) * sd(U | right) * sqrt(E|score|^2 | right) = {bound:.4f}")
        check("wording shown: the usability term is within its bound", np.linalg.norm(spread_k["right"]) <= bound + 1e-12)
    pred = []
    for o in obs:
        occ = sum(p1[i] for i, a in enumerate(A1) if see(a) == o)
        p2 = softmax(t2[o])
        pred.extend(occ * p2[0] * (np.eye(3)[0] - p2))
    check(f"{name}: gradient for reader 2 = (how often the state occurs) x (local gradient of writing the right card there)",
          np.abs(grad[N1:] - np.array(pred)).max() < 1e-7)

# --------------------------------------------------------------------------------------------------------------
print("S30  posting rule from the three values: post iff P(right) > dW / (dR + dW)")
for Qr, Qw, Qn in ((0.61, 0.30, 0.40), (0.9, 0.1, 0.5), (0.7, 0.65, 0.66)):
    dR, dW = Qr - Qn, Qn - Qw
    thr = dW / (dR + dW)
    ok = True
    for c in np.linspace(0, 1, 1001):
        ok &= ((c * Qr + (1 - c) * Qw) > Qn) == (c > thr) or abs(c - thr) < 1e-9
    check(f"values right {Qr}, wrong {Qw}, nothing {Qn}: threshold {thr:.3f}", ok)

# --------------------------------------------------------------------------------------------------------------
print("S31  the on-policy signal of a state is q(1-q) times a bounded vector")
rng = np.random.default_rng(31)
worst, worst_norm, used = 0.0, 0.0, 0
for trial in range(400):
    n = int(rng.integers(3, 9))
    theta = rng.normal(size=n) * rng.uniform(0.5, 4)
    pi = softmax(theta)
    right = rng.random(n) < 0.4
    if right.all() or not right.any():
        continue
    used += 1
    q = pi[right].sum()
    score = np.eye(n) - pi
    grad_q = sum(pi[a] * score[a] for a in range(n) if right[a])
    es_r = sum(pi[a] * score[a] for a in range(n) if right[a]) / q
    es_w = sum(pi[a] * score[a] for a in range(n) if not right[a]) / (1 - q)
    worst = max(worst, np.abs(grad_q - q * (1 - q) * (es_r - es_w)).max())
    worst_norm = max(worst_norm, np.linalg.norm(es_r - es_w))
check(f"grad q = q(1-q) (E[score | right] - E[score | wrong]) on {used} random softmax policies", worst < 1e-12)
check(f"|E[score | right] - E[score | wrong]| <= 2 * (bound on |score|): largest {worst_norm:.3f}, bound {2 * math.sqrt(2):.3f}", worst_norm <= 2 * math.sqrt(2) + 1e-9)

# --------------------------------------------------------------------------------------------------------------
print("S32  arithmetic on measured counts (A28, A29, A2)")


def r2(bins):
    n = sum(b[0] for b in bins)
    base = sum(b[1] for b in bins) / n
    between = sum(b[0] * (b[1] / b[0] - base) ** 2 for b in bins if b[0]) / n
    return between / (base * (1 - base)), base


for name, bins in (("reader cards, same reader and observation in 4 rollouts (A29)", [(100, 13), (90, 18), (105, 33), (132, 68)]),
                   ("one agent, multi-hop QA, 13 calls per question (A28)", [(63, 47), (42, 20), (25, 4), (70, 15)]),
                   ("one agent, multi-hop QA, 103 calls per question (A28)", [(29, 24), (29, 17), (28, 15), (114, 35)]),
                   ("one agent, mathematics, 4 samples (A28)", [(16, 8), (32, 13), (63, 13), (70, 8), (19, 0)]),
                   ("one agent, mathematics, 4 samples, without the unparsable bin", [(16, 8), (32, 13), (63, 13), (70, 8)])):
    v, base = r2(bins)
    print(f"   {name}: base rate {base:.3f}; share of variance explained by the agreement bin {v:.3f}")


def coverage(p, rho, m):
    a, b = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho
    miss = 1.0
    for i in range(m):
        miss *= (b + i) / (a + b + i)
    return 1 - miss


print("   16 slots, last-hop fact posted in the first wave: 16 shares x 1 attempt (measured) against 4 shares x 4 attempts")
print("   (4 x 4 = beta-binomial with the measured width-4 first-wave rate and an assumed same-state correlation; arithmetic, not a measurement)")
for model, p4, p16 in (("Qwen3.5-9B", 0.12, 0.30), ("Gemma-4-12B", 0.30, 0.40)):
    row = ", ".join(f"rho {rho}: {coverage(p4, rho, 4):.3f}" for rho in (0.5, 0.65, 0.8))
    print(f"        {model}: 16 x 1 measured {p16:.2f};  4 x 4 with {row};  independent {1 - (1 - p4) ** 4:.3f}")

print()
bad = [n_ for n_, ok in OK if not ok]
print(f"{len(OK) - len(bad)} of {len(OK)} checks passed" + ("" if not bad else "; FAILED: " + "; ".join(bad)))
