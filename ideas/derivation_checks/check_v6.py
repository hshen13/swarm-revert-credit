# -*- coding: utf-8 -*-
"""Exact checks for DERIVATION_v6 (the process layer: sample N, write a few).

Exhaustive enumeration on small toy games plus arithmetic on the engine time
model with example constants. The numbers are properties of the toy games and
of the example constants. They are not model results.
Run:  python -I check_v6.py
"""
import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

T = 3  # post types


def probs(th):
    e = np.exp(np.asarray(th, float) - np.max(th))
    return e / e.sum()


def psi(t, p):
    s = -p.copy()
    s[t] += 1.0
    return s


def show(name, got, want):
    got = np.atleast_1d(np.asarray(got, float))
    want = np.atleast_1d(np.asarray(want, float))
    err = float(np.max(np.abs(got - want)))
    print(f"  {name}: max abs diff = {err:.2e}")
    return err


# ---------------------------------------------------------------- toy games
def v_counts(types_in):
    g = sum(1 for t in types_in if t == 1)
    m = sum(1 for t in types_in if t == 2)
    return float(np.clip(0.05 + 0.55 * (1 - 0.5 ** g) - 0.12 * m, 0.01, 0.99))


def v_split(types_in):
    has_a = any(t == 0 for t in types_in)
    has_b = any(t == 1 for t in types_in)
    junk = sum(1 for t in types_in if t == 2)
    base = 0.9 if (has_a and has_b) else 0.2 if has_a else 0.1 if has_b else 0.02
    return float(np.clip(base - 0.05 * junk, 0.01, 0.99))


def v_crowd(types_in):
    g = sum(1 for t in types_in if t == 1)
    m = sum(1 for t in types_in if t == 2)
    return float(np.clip(0.05 + 0.5 * (g >= 1) - 0.15 * max(0, g - 1) - 0.12 * m, 0.01, 0.99))


C_ADD = (0.05, 0.15, -0.10)


def v_add(types_in):
    return 0.30 + sum(C_ADD[t] for t in types_in)


GAMES = {"counts": v_counts, "split": v_split, "crowd": v_crowd}


def expand(k):
    return tuple(t for t in range(T) for _ in range(k[t]))


# ---------------------------------------------------------------- gates on index lists
def gate_topm(a, idx, score, m):
    """write the m posts with the highest per-type score; ties go to the lower index"""
    order = sorted(idx, key=lambda j: (-score[a[j]], j))
    return tuple(sorted(order[:m]))


def gate_greedy(a, idx, g, m, lam=0.0):
    """board-aware gate: add the post with the largest marginal gain of g, stop when the gain <= lam"""
    S = []
    cur = g(())
    rest = list(idx)
    for _ in range(m):
        best, bj = lam, None
        for j in rest:
            gain = g(tuple(sorted(a[i] for i in S + [j]))) - cur
            if gain > best + 1e-12:
                best, bj = gain, j
        if bj is None:
            break
        S.append(bj)
        rest.remove(bj)
        cur = g(tuple(sorted(a[i] for i in S)))
    return tuple(sorted(S))


def J_tuple(N, th, gate, v):
    p = probs(th)
    tot = 0.0
    idx = tuple(range(N))
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        S = gate(a, idx)
        tot += pa * v(tuple(a[j] for j in S))
    return tot


def grad_fd(fn, th, h=1e-5):
    g = np.zeros(T)
    for k in range(T):
        e = np.zeros(T)
        e[k] = h
        g[k] = (fn(th + e) - fn(th - e)) / (2 * h)
    return g


# ---------------------------------------------------------------- P25: gradient under a gate
def check_gate_gradient(N, th, gate, v, label, f_bias=None):
    """grad J = E[ sum_{j written} psi_j (V(S) - V(gate without j)) ];
    removing an unwritten post leaves the board unchanged;
    centred version -> grad of the (N-1)-sample process;
    with a biased critic f: zeroing the unwritten posts is biased, scoring all posts is not."""
    p = probs(th)
    idx = tuple(range(N))
    g_written = np.zeros(T)
    g_cent = np.zeros(T)
    g_f_all = np.zeros(T)
    g_f_zero = np.zeros(T)
    unchanged = True
    frac_nonzero = 0.0
    mean_written = 0.0
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        S = gate(a, idx)
        VS = v(tuple(a[j] for j in S))
        mean_written += pa * len(S)
        D = []
        for j in idx:
            Sj = gate(a, tuple(i for i in idx if i != j))
            if j not in S and Sj != S:
                unchanged = False
            Vj = v(tuple(a[i] for i in Sj))
            D.append(VS - Vj)
            if j in S:
                g_written += pa * (VS - Vj) * psi(a[j], p)
            if f_bias is not None:
                fj = Vj + f_bias(tuple(a[i] for i in Sj))
                g_f_all += pa * (VS - fj) * psi(a[j], p)
                if j in S:
                    g_f_zero += pa * (VS - fj) * psi(a[j], p)
        Db = sum(D) / N
        frac_nonzero += pa * sum(1 for d in D if abs(d) > 1e-12) / N
        for j in idx:
            g_cent += pa * (D[j] - Db) * psi(a[j], p)
    fd = grad_fd(lambda t: J_tuple(N, t, gate, v), th)
    fd1 = grad_fd(lambda t: J_tuple(N - 1, t, gate, v), th)
    print(f" [{label}] N={N}, mean written = {mean_written:.3f}, share of posts with a nonzero contrast = {frac_nonzero:.3f}")
    print(f"  removing an unwritten post never changes the board: {unchanged}")
    e1 = show("written-only credit vs grad J", g_written, fd)
    e2 = show("centred credit vs grad of the (N-1)-sample process", g_cent, fd1)
    if f_bias is not None:
        e3 = show("biased critic, all posts scored vs grad J", g_f_all, fd)
        b = g_f_zero - fd
        print(f"  biased critic, unwritten zeroed: bias norm = {np.linalg.norm(b):.4f} (grad norm {np.linalg.norm(fd):.4f})")
        return max(e1, e2, e3)
    return max(e1, e2)


# ---------------------------------------------------------------- P27: selection gain identity
def check_selection_gain(N, m, th, score):
    p = probs(th)
    idx = tuple(range(N))
    gate = lambda a, ix: gate_topm(a, ix, score, m)
    Jg = J_tuple(N, th, gate, v_add)
    Ec = float(sum(p[t] * C_ADD[t] for t in range(T)))
    Jr = 0.30 + m * Ec
    # ties go to the lower index, so the covariance is summed over positions
    cov_all = 0.0
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        S = gate(a, idx)
        cov_all += pa * sum(((1.0 if j in S else 0.0) - m / N) * C_ADD[a[j]] for j in idx)
    show(f"additive game N={N}, m={m}: J_gate - J_random vs sum_j Cov(w_j, c_j)", Jg - Jr, cov_all)
    print(f"   gain = {Jg - Jr:.4f} over random writing ({Jr:.4f})")


# ---------------------------------------------------------------- counts-based process values
def count_vectors(N, C):
    if C == 1:
        yield (N,)
        return
    for i in range(N + 1):
        for rest in count_vectors(N - i, C - 1):
            yield (i,) + rest


def logcoef(c):
    return math.lgamma(sum(c) + 1) - sum(math.lgamma(x + 1) for x in c)


def greedy_counts(avail, g, m, lam=0.0):
    k = [0] * T
    cur = g(tuple(k))
    for _ in range(m):
        best, bq = lam, None
        for q in range(T):
            if k[q] < avail[q]:
                k[q] += 1
                gain = g(tuple(k)) - cur
                k[q] -= 1
                if gain > best + 1e-12:
                    best, bq = gain, q
        if bq is None:
            break
        k[bq] += 1
        cur = g(tuple(k))
    return tuple(k)


def table_clean(N, gate_counts, v):
    """gate_counts(counts) -> list of (written counts, prob)"""
    rows, lc, val, mw = [], [], [], []
    for c in count_vectors(N, T):
        out = gate_counts(c)
        rows.append(c)
        lc.append(logcoef(c))
        val.append(sum(pr * v(expand(k)) for k, pr in out))
        mw.append(sum(pr * sum(k) for k, pr in out))
    return np.array(rows, float), np.array(lc), np.array(val), np.array(mw)


def J_table(th, tab, cat_p=None):
    rows, lc, val, mw = tab
    p = probs(th) if cat_p is None else cat_p(th)
    lp = np.log(np.maximum(p, 1e-300))
    w = np.exp(lc + rows @ lp)
    return float(w @ val), float(w @ mw)


def best_policy(tab, cat_p=None, starts=None):
    best = (-1.0, None)
    if starts is None:
        starts = [np.zeros(T), np.array([2.0, 0, 0]), np.array([0, 2.0, 0]), np.array([0, 0, 2.0]),
                  np.array([1.0, 1.0, -2.0]), np.array([-1.0, 1.0, -1.0]), np.array([1.0, -1.0, -1.0]),
                  np.array([-2.0, 2.0, -3.0]), np.array([2.0, -2.0, -3.0])]
    for s in starts:
        r = minimize(lambda t: -J_table(t, tab, cat_p)[0], s, method="L-BFGS-B", bounds=[(-12, 12)] * T)
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    return best


def gate_keep_all(c):
    return [(c, 1.0)]


def gate_random(m):
    def f(c):
        N = sum(c)
        mm = min(m, N)
        out = []
        den = math.comb(N, mm)
        for k in count_vectors(mm, T):
            if all(k[t] <= c[t] for t in range(T)):
                out.append((k, math.prod(math.comb(c[t], k[t]) for t in range(T)) / den))
        return out
    return f


def gate_blind(order, m):
    def f(c):
        k = [0] * T
        left = m
        for t in order:
            take = min(left, c[t])
            k[t] = take
            left -= take
        return [(tuple(k), 1.0)]
    return f


def gate_aware(v, m, lam=0.0):
    g = lru_cache(maxsize=None)(lambda k: v(expand(k)))
    return lambda c: [(greedy_counts(c, g, m, lam), 1.0)]


# engine time model, example constants (same as v5)
W, KAPPA, B = 16e9, 128e3, 1.9e12
R, U, UY, LX = 3, 300, 100, 2000


def step_time(nseq, L):
    return (W + KAPPA * nseq * L) / B


def task_time(N, m_bar):
    t = 0.0
    for r in range(R):
        L = LX + r * m_bar * U + U / 2
        t += U * step_time(N, L)
    t += UY * step_time(1, LX + R * m_bar * U + UY / 2)
    return t


def speedup(N, L):
    return N * (W + KAPPA * L) / (W + N * KAPPA * L)


def n_min(s, L):
    den = W - (s - 1) * KAPPA * L
    return math.inf if den <= 0 else s * W / den


def check_engine():
    print("\nP22  width and speed (example constants W=16 GB, kappa=128 kB/token, B=1.9 TB/s)")
    for L in (2000, 4000, 8000):
        row = "  ".join(f"N={n}: {speedup(n, L):5.1f}x" for n in (4, 8, 16, 32, 64))
        print(f"  L={L}: {row} | ceiling {1 + W / (KAPPA * L):5.1f}x | width for 10x: {n_min(10, L):.1f}")
    print("  share of state traffic in a step, N*kappa*L/(W+N*kappa*L), at L=2000:",
          "  ".join(f"N={n}: {n * KAPPA * 2000 / (W + n * KAPPA * 2000):.2f}" for n in (4, 16, 32, 64)))
    t44 = task_time(4, 4)
    print("  task time relative to N=4 keep-all (R=3, 300-token posts, 100-token readout, 2K task context):")
    for (n, mb) in ((4, 4), (16, 16), (16, 4), (16, 2), (32, 4), (64, 4)):
        print(f"    N={n:2d}, written per round {mb:2d}: time x{task_time(n, mb) / t44:.2f}, generated tokens x{n / 4:.0f}")
    # price of one written post in round 1, as a share of the task time of (16, 4)
    d = task_time(16, 4 + 1 / R * 0) and (task_time(16, 5) - task_time(16, 4))
    print(f"  one more written post per round at N=16: +{100 * d / task_time(16, 4):.1f}% task time;"
          f" one more sampled post: +{100 * (task_time(17, 4) - task_time(16, 4)) / task_time(16, 4):.1f}%")


def check_shapes():
    print("\nProcess shapes: optimum of J over the policy, exact (toy games; time from the engine model)")
    t44 = task_time(4, 4)
    for name, v in GAMES.items():
        print(f" game '{name}'")
        shapes = [("N=1 (single agent)", 1, gate_keep_all),
                  ("N=4 keep-all", 4, gate_keep_all),
                  ("N=8 keep-all", 8, gate_keep_all),
                  ("N=16 keep-all", 16, gate_keep_all),
                  ("N=16 write 4 at random", 16, gate_random(4))]
        res = {}
        for lab, N, g in shapes:
            tab = table_clean(N, g, v)
            J, th = best_policy(tab)
            mb = J_table(th, tab)[1]
            res[lab] = (J, mb, N, probs(th))
        # board-blind gate: best strict order of the three types
        bestb = (-1, None)
        for order in itertools.permutations(range(T)):
            tab = table_clean(16, gate_blind(order, 4), v)
            J, th = best_policy(tab)
            if J > bestb[0]:
                bestb = (J, (order, J_table(th, tab)[1], probs(th)))
        res["N=16 write top 4 by a per-post score"] = (bestb[0], bestb[1][1], 16, bestb[1][2])
        for N in (8, 16):
            tab = table_clean(N, gate_aware(v, 4), v)
            J, th = best_policy(tab)
            res[f"N={N} board-aware gate (cap 4)"] = (J, J_table(th, tab)[1], N, probs(th))
        for lab, (J, mb, N, p) in res.items():
            tt = task_time(N, mb) / t44
            print(f"   {lab:38s} J = {J:.4f}  written/round = {mb:4.2f}  time x{tt:.2f}  J per time = {J / tt:.4f}"
                  f"  policy = ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")


# ---------------------------------------------------------------- noisy rubric, calibrated board-aware gate
def conf(eps):
    E = np.full((T, T), eps / T)
    for t in range(T):
        E[t, t] += 1 - eps
    return E


@lru_cache(maxsize=None)
def splits(cells, k):
    """choose k posts at random from cells (c0, c1, c2) -> list of (split, prob)"""
    tot = sum(cells)
    out = []
    den = math.comb(tot, k)
    for s in count_vectors(k, T):
        if all(s[t] <= cells[t] for t in range(T)):
            out.append((s, math.prod(math.comb(cells[t], s[t]) for t in range(T)) / den))
    return out


def g_cal(post, v):
    """calibrated value of a written multiset described by perceived counts k:
    E[v(true types)] with each written post's true type drawn from post[q]"""
    @lru_cache(maxsize=None)
    def g(k):
        dist = {(0,) * T: 1.0}
        for q in range(T):
            for _ in range(k[q]):
                nd = {}
                for cnt, pr in dist.items():
                    for t in range(T):
                        if post[q][t] > 0:
                            c2 = list(cnt)
                            c2[t] += 1
                            nd[tuple(c2)] = nd.get(tuple(c2), 0.0) + pr * post[q][t]
                dist = nd
        return sum(pr * v(expand(cnt)) for cnt, pr in dist.items())
    return g


def table_noisy(N, g, m, v):
    rows, lc, val, mw = [], [], [], []
    kcache = {}
    for c in count_vectors(N, T * T):
        cells = [[c[t * T + q] for t in range(T)] for q in range(T)]  # cells[q][t]
        Q = tuple(sum(cells[q]) for q in range(T))
        if Q not in kcache:
            kcache[Q] = greedy_counts(Q, g, m)
        k = kcache[Q]
        dist = {(0,) * T: 1.0}
        for q in range(T):
            if k[q] == 0:
                continue
            nd = {}
            for cnt, pr in dist.items():
                for s, ps in splits(tuple(cells[q]), k[q]):
                    c2 = tuple(cnt[t] + s[t] for t in range(T))
                    nd[c2] = nd.get(c2, 0.0) + pr * ps
            dist = nd
        rows.append(c)
        lc.append(logcoef(c))
        val.append(sum(pr * v(expand(cnt)) for cnt, pr in dist.items()))
        mw.append(sum(k))
    return np.array(rows, float), np.array(lc), np.array(val), np.array(mw, float)


def check_noisy(N=8, m=4):
    print(f"\nRubric with errors (N={N}, cap {m}): the gate reads a noisy label, is calibrated to true outcomes,"
          " and is refitted after each policy update")
    for name in ("split", "crowd"):
        v = GAMES[name]
        J4, _ = best_policy(table_clean(4, gate_keep_all, v))
        J8, _ = best_policy(table_clean(N, gate_keep_all, v))
        print(f" game '{name}': keep-all optimum N=4: {J4:.4f}, N={N}: {J8:.4f}")
        for eps in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
            E = conf(eps)
            cat_p = lambda th, E=E: (probs(th)[:, None] * E).reshape(-1)
            best = (-1, None)
            for th0 in (np.zeros(T), np.array([1.0, 1.0, -2.0]), np.array([-1.0, 1.0, -1.0])):
                th = th0.copy()
                hist = []
                for it in range(6):
                    p = probs(th)
                    joint = p[:, None] * E                      # [t, q]
                    post = (joint / joint.sum(axis=0, keepdims=True)).T  # post[q][t]
                    g = g_cal(tuple(map(tuple, post)), v)
                    tab = table_noisy(N, g, m, v)
                    J_before = J_table(th, tab, cat_p)[0]
                    J, th = best_policy(tab, cat_p, starts=[th, np.zeros(T), np.array([1.0, 1.0, -2.0])])
                    hist.append((J_before, J))
                if hist[-1][1] > best[0]:
                    best = (hist[-1][1], (J_table(th, tab, cat_p)[1], probs(th), hist))
            J, (mb, p, hist) = best
            mono = all(hist[i + 1][1] >= hist[i][1] - 1e-9 for i in range(len(hist) - 1))
            print(f"   label error {eps:.1f}: J = {J:.4f}  written/round = {mb:.2f}  policy = ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                  f"  rounds of (refit gate, update policy) never lowered J: {mono}")


# ---------------------------------------------------------------- gate order from the same contrasts
def check_gate_order(N=6, m=2):
    """for a per-post-score gate: the contrasts of written post vs runner-up, grouped by the two types,
    tell which pairs of types the gate ranks the wrong way round"""
    print(f"\nGate order read from the training contrasts (N={N}, m={m}, per-post-score gate)")
    idx = tuple(range(N))
    for name, v in GAMES.items():
        th = np.array([0.2, 0.0, -0.3])
        p = probs(th)
        Js = {}
        for order in itertools.permutations(range(T)):
            score = [0] * T
            for r, t in enumerate(order):
                score[t] = T - r
            gate = lambda a, ix, s=tuple(score): gate_topm(a, ix, s, m)
            Js[order] = J_tuple(N, th, gate, v)
        best = max(Js, key=Js.get)
        nofix = []
        for order in Js:
            score = [0] * T
            for r, t in enumerate(order):
                score[t] = T - r
            M = np.zeros((T, T))
            for a in itertools.product(range(T), repeat=N):
                pa = float(np.prod([p[t] for t in a]))
                S = gate_topm(a, idx, score, m)
                VS = v(tuple(a[j] for j in S))
                for j in S:
                    Sj = gate_topm(a, tuple(i for i in idx if i != j), score, m)
                    r = [i for i in Sj if i not in S]
                    if r:
                        M[a[j], a[r[0]]] += pa * (VS - v(tuple(a[i] for i in Sj)))
            wrong = [(k, l) for k in range(T) for l in range(T) if score[k] > score[l] and M[k, l] < -1e-12]
            if not wrong:
                nofix.append(order)
        print(f"  game '{name}': best order {best} (J = {Js[best]:.4f}, worst {min(Js.values()):.4f});"
              f" orders with no losing written-vs-runner-up pair: {nofix}")


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    errs = []
    print("P25  gradient under a write gate")
    th = np.array([0.3, -0.2, 0.1])
    for name, v in GAMES.items():
        errs.append(check_gate_gradient(5, th, lambda a, ix: gate_topm(a, ix, (1, 2, 0), 2), v,
                                        f"{name}, top-2 by per-post score",
                                        f_bias=lambda types: 0.08 * (len(types) - 1.0) + 0.05 * sum(1 for t in types if t == 1)))
        errs.append(check_gate_gradient(6, th, lambda a, ix: gate_topm(a, ix, (2, 2, 0), 3), v,
                                        f"{name}, top-3 with tied scores"))
        g = lru_cache(maxsize=None)(lambda types, v=v: v(types))
        errs.append(check_gate_gradient(5, th, lambda a, ix, g=g: gate_greedy(a, ix, g, 3), v,
                                        f"{name}, board-aware gate with the true value"))
    gw = lru_cache(maxsize=None)(lambda types: v_counts(types))
    errs.append(check_gate_gradient(5, th, lambda a, ix: gate_greedy(a, ix, gw, 3), v_split,
                                    "split, board-aware gate with a wrong value model"))
    print("\nP27  selection gain")
    check_selection_gain(6, 2, th, (1, 2, 0))
    check_selection_gain(6, 3, th, (2, 1, 0))
    check_gate_order()
    check_engine()
    check_shapes()
    check_noisy()
    print(f"\nlargest identity error: {max(errs):.2e}")
