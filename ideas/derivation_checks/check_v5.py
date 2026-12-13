# -*- coding: utf-8 -*-
"""Exact checks for DERIVATION_v5 (propositions added after v4).

Everything here is exhaustive enumeration or linear algebra on small toy games.
The numbers are properties of the toy games and of example constants. They are
not model results.
Run:  python -I check_v5.py
"""
import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

T = 3  # number of post types


def probs(th):
    e = np.exp(np.asarray(th, float) - np.max(th))
    return e / e.sum()


# --------------------------------------------------------------------------
# toy outcome functions on the list of post types that are on the board
# --------------------------------------------------------------------------
def v_counts(types_in):
    """type 1 helps (redundant), type 2 misleads, type 0 is neutral"""
    g = sum(1 for t in types_in if t == 1)
    m = sum(1 for t in types_in if t == 2)
    return float(np.clip(0.05 + 0.55 * (1 - 0.5 ** g) - 0.12 * m, 0.01, 0.99))


def v_split(types_in):
    """split evidence: needs one post of type 0 AND one of type 1; type 2 is junk"""
    has_a = any(t == 0 for t in types_in)
    has_b = any(t == 1 for t in types_in)
    junk = sum(1 for t in types_in if t == 2)
    base = 0.9 if (has_a and has_b) else 0.2 if has_a else 0.1 if has_b else 0.02
    return float(np.clip(base - 0.05 * junk, 0.01, 0.99))


def v_crowd(types_in):
    """first helpful post helps a lot, every further copy hurts"""
    g = sum(1 for t in types_in if t == 1)
    m = sum(1 for t in types_in if t == 2)
    return float(np.clip(0.05 + 0.5 * (g >= 1) - 0.15 * max(0, g - 1) - 0.12 * m, 0.01, 0.99))


@lru_cache(maxsize=None)
def F(a, piv, v):
    """E[Y | posts a], each post j written independently with probability piv[j]"""
    n = len(a)
    tot = 0.0
    for z in itertools.product((0, 1), repeat=n):
        pz = 1.0
        for j in range(n):
            pz *= piv[j] if z[j] else 1.0 - piv[j]
        if pz == 0.0:
            continue
        tot += pz * v(tuple(a[j] for j in range(n) if z[j]))
    return tot


def Fa(a, pit, v):
    return F(tuple(a), tuple(pit[t] for t in a), v)


def J_of(n, th, pit, v):
    p = probs(th)
    tot = 0.0
    for a in itertools.product(range(T), repeat=n):
        pa = 1.0
        for t in a:
            pa *= p[t]
        tot += pa * Fa(a, pit, v)
    return tot


def grad_fd(n, th, pit, v, h=1e-5):
    g = np.zeros(T)
    for k in range(T):
        e = np.zeros(T)
        e[k] = h
        g[k] = (J_of(n, th + e, pit, v) - J_of(n, th - e, pit, v)) / (2 * h)
    return g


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


# --------------------------------------------------------------------------
def check_centring(N, th, pit, v, label):
    """P13: uncentred removal credit -> grad J_N ; centred -> grad J_{N-1};
    mean credit = J_N - J_{N-1}; masked chain score with group mean -> (1-pi) grad J_{N-1}"""
    p = probs(th)
    g_unc = np.zeros(T)
    g_cen = np.zeros(T)
    g_mask = np.zeros(T)
    mean_d = 0.0
    JN, JN1 = J_of(N, th, pit, v), J_of(N - 1, th, pit, v)
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        FN = Fa(a, pit, v)
        D = [FN - Fa(a[:j] + a[j + 1:], pit, v) for j in range(N)]
        Db = sum(D) / N
        mean_d += pa * Db
        for j in range(N):
            g_unc += pa * D[j] * psi(a[j], p)
            g_cen += pa * (D[j] - Db) * psi(a[j], p)
        # masked chain score u_j = z_j (Y - mu_out), mu_out = J_{N-1}
        for z in itertools.product((0, 1), repeat=N):
            pz = float(np.prod([pit[a[j]] if z[j] else 1 - pit[a[j]] for j in range(N)]))
            if pz == 0:
                continue
            y = v(tuple(a[j] for j in range(N) if z[j]))
            u = [z[j] * (y - JN1) for j in range(N)]
            ub = sum(u) / N
            for j in range(N):
                g_mask += pa * pz * (u[j] - ub) * psi(a[j], p)
    print(f" [{label}]  J_N = {JN:.6f}, J_(N-1) = {JN1:.6f}")
    show("uncentred removal credit  vs grad J_N      ", g_unc, grad_fd(N, th, pit, v))
    show("centred removal credit    vs grad J_(N-1)  ", g_cen, grad_fd(N - 1, th, pit, v))
    show("mean removal credit       vs J_N - J_(N-1) ", mean_d, JN - JN1)
    if len(set(pit)) == 1:
        show("masked chain score, group mean vs (1-pi)*grad J_(N-1)", g_mask,
             (1 - pit[0]) * grad_fd(N - 1, th, pit, v))
    gN = grad_fd(N, th, pit, v)
    gN1 = grad_fd(N - 1, th, pit, v)
    if np.linalg.norm(gN) > 1e-12 and np.linalg.norm(gN1) > 1e-12:
        cos = float(gN @ gN1 / (np.linalg.norm(gN) * np.linalg.norm(gN1)))
        print(f"  cos(grad J_N, grad J_(N-1)) = {cos:.4f}")


def check_removal_vs_substitution(N, th, pit, v):
    """P14: E[D_rem | a_j] = f_1(a_j) + (J_N - J_{N-1}); noise of removal vs substitution"""
    p = probs(th)
    JN, JN1 = J_of(N, th, pit, v), J_of(N - 1, th, pit, v)
    f1 = np.zeros(T)
    cond_rem = np.zeros(T)
    var_G = 0.0
    var_inter = 0.0
    var_sub1 = 0.0
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        FN = Fa(a, pit, v)
        f1[a[0]] += pa / p[a[0]] * FN
        cond_rem[a[0]] += pa / p[a[0]] * (FN - Fa(a[1:], pit, v))
    f1 -= JN
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        rest = a[1:]
        FN = Fa(a, pit, v)
        Esub = sum(p[t] * Fa((t,) + rest, pit, v) for t in range(T))
        G = Esub - Fa(rest, pit, v) - (JN - JN1)
        inter = FN - Esub - f1[a[0]]
        var_G += pa * G * G
        var_inter += pa * inter * inter
        var_sub1 += pa * sum(p[t] * (Fa((t,) + rest, pit, v) - Esub) ** 2 for t in range(T))
    show("E[removal credit | a_j] - f_1(a_j)  vs  J_N - J_(N-1)", cond_rem - f1, (JN - JN1) * np.ones(T))
    a2 = float((p * f1 ** 2).sum())
    print(f"  Var f_1 = {a2:.6f}; noise of the credit around f_1 (before readout noise):")
    print(f"    interactions with the other posts (both)      {var_inter:.6f}")
    print(f"    removal: Var over the others of G(a_-j)       {var_G:.6f}")
    print(f"    substitution: Var over one substitute         {var_sub1:.6f}  (divided by the number of substitutes)")


# --------------------------------------------------------------------------
def w_other(z, j, pi):
    w = 1.0
    for k in range(len(z)):
        if k == j:
            continue
        w *= pi[k] if z[k] else 1.0 - pi[k]
    return w


def check_optimal_design(rng):
    """P15: p*(z) ~ tau(z) sqrt(sum_j lam_j w_j(z_-j)^2); minimum (sum_z tau sqrt(G))^2"""
    N = 4
    Z = list(itertools.product((0, 1), repeat=N))
    vt = {z: float(rng.uniform(0.1, 0.9)) for z in Z}
    c = float(np.mean(list(vt.values())))
    for name, pi in [("pi = 1/2", (0.5,) * N), ("pi = 0.9", (0.9,) * N), ("pi = 1 (keep all)", (1.0,) * N),
                     ("deterministic gate (1,1,0,1)", (1.0, 1.0, 0.0, 1.0)), ("mixed (1, 0.7, 0.2, 0.5)", (1.0, 0.7, 0.2, 0.5))]:
        for tau_name, tau in [("tau = 1", {z: 1.0 for z in Z}),
                              ("Bernoulli", {z: math.sqrt(vt[z] * (1 - vt[z]) + (vt[z] - c) ** 2) for z in Z})]:
            G = {z: sum(w_other(z, j, pi) ** 2 for j in range(N)) for z in Z}
            supp = [z for z in Z if G[z] > 0]
            raw = np.array([tau[z] * math.sqrt(G[z]) for z in supp])
            pstar = raw / raw.sum()
            closed = float(raw.sum() ** 2)
            S = lambda q: float(sum(tau[z] ** 2 * G[z] / q[i] for i, z in enumerate(supp)))
            worst = min(S(rng.dirichlet(np.ones(len(supp)))) for _ in range(3000))
            # unbiasedness of the weighted estimator under p*
            beta = [sum((1 if z[j] else -1) * w_other(z, j, pi) * vt[z] for z in Z) for j in range(N)]
            est = [sum(pstar[i] * ((vt[z] - c) * (1 if z[j] else -1) * w_other(z, j, pi) / pstar[i])
                       for i, z in enumerate(supp)) for j in range(N)]
            line = (f"  {name:30s} {tau_name:9s}: support {len(supp):2d} boards, S(p*) = {S(pstar):.4f}, "
                    f"closed form = {closed:.4f}, best of 3000 random designs = {worst:.4f}, "
                    f"bias = {max(abs(e - b) for e, b in zip(est, beta)):.1e}")
            print(line)
            assert S(pstar) <= worst + 1e-9 and abs(S(pstar) - closed) < 1e-9
    print("  special cases with tau = 1 (total over the N posts, per board):")
    for N in (4, 8, 16):
        row = []
        for pi in (0.5, 0.7, 0.9, 0.99):
            opt = sum(math.comb(N, k) * pi ** k * (1 - pi) ** (N - k) * math.sqrt(k / pi ** 2 + (N - k) / (1 - pi) ** 2)
                      for k in range(N + 1)) ** 2
            nat = N / (pi * (1 - pi))
            row.append(f"pi={pi}: optimal {opt / N:.2f}, natural {nat / N:.2f}")
        print(f"    N={N:2d}  per post: " + "; ".join(row) + f"; pi=1: one-flip design {(math.sqrt(N) + 1) ** 2:.2f}")
    # full factorial with cell means: Var_j = sum_z w_j^2 sigma^2 / n_z
    N = 4
    for pi in (0.5, 0.9, 1.0):
        piv = (pi,) * N
        var_equal = sum(w_other(z, 0, piv) ** 2 for z in Z)  # per unit sigma^2 / K
        print(f"    full factorial, K readouts per cell, pi={pi}: Var(beta_hat) = {var_equal:.4f} * nu_o / K "
              f"(formula 2*(pi^2+(1-pi)^2)^(N-1) = {2 * (pi ** 2 + (1 - pi) ** 2) ** (N - 1):.4f})")
    # corner: second-order regression on the 16-run factorial versus the one-flip design
    X = []
    for z in Z:
        x = [1.0] + [2.0 * b - 1 for b in z]
        x += [x[1 + i] * x[1 + k] for i in range(N) for k in range(i + 1, N)]
        X.append(x)
    X = np.array(X)
    xi = lambda z: np.array([1.0] + [2.0 * b - 1 for b in z] +
                            [(2.0 * z[i] - 1) * (2.0 * z[k] - 1) for i in range(N) for k in range(i + 1, N)])
    cvec = xi((1, 1, 1, 1)) - xi((0, 1, 1, 1))
    var_reg = float(cvec @ np.linalg.inv(X.T @ X) @ cvec)
    print(f"    keep-all rule, 16 boards: second-order regression Var = {var_reg:.4f} sigma^2; "
          f"one-flip design with sqrt(N):1 split Var = {(math.sqrt(N) + 1) ** 2 / 16:.4f} sigma^2")


# --------------------------------------------------------------------------
def pava_alloc(C, c):
    blocks = []
    for Ci, ci in zip(C, c):
        blocks.append([Ci, ci])
        while len(blocks) >= 2 and blocks[-1][0] / blocks[-1][1] < blocks[-2][0] / blocks[-2][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
    return sum(math.sqrt(b[0] * b[1]) for b in blocks) ** 2, len(blocks)


def check_allocation(rng):
    """P16: min over n_0<=n_1<=...<=n_L of (sum C_l/n_l)(sum c_l n_l) = (sum_blocks sqrt(C_B c_B))^2"""
    worst = 0.0
    pooled_cases = 0
    for _ in range(40):
        L = int(rng.integers(3, 7))
        C = rng.uniform(0.05, 2.0, L)
        c = rng.uniform(0.05, 2.0, L)
        closed, nb = pava_alloc(C, c)
        pooled_cases += nb < L
        f = lambda d: float((C * np.exp(-np.cumsum(d))).sum() * (c * np.exp(np.cumsum(d))).sum())
        best = math.inf
        for _s in range(6):
            x0 = np.concatenate([[0.0], rng.uniform(0, 2, L - 1)])
            r = minimize(f, x0, bounds=[(None, None)] + [(0, None)] * (L - 1), method="L-BFGS-B")
            best = min(best, r.fun)
        worst = max(worst, abs(best - closed) / closed)
        unconstrained = float(np.sqrt(C * c).sum() ** 2)
        assert closed >= unconstrained - 1e-9
    print(f"  40 random instances (3 to 6 levels, {pooled_cases} needed pooling): "
          f"max relative gap between the pooled closed form and numerical minimisation = {worst:.2e}")


# --------------------------------------------------------------------------
def check_gate(N, th):
    """P17: first-order condition of the write rule; interior values only where the contrast is zero"""
    p = probs(th)

    def contrast(pit, v):
        m = np.zeros(T)
        for a in itertools.product(range(T), repeat=N):
            pa = float(np.prod([p[t] for t in a]))
            rest = a[1:]
            piv_rest = tuple(pit[t] for t in rest)
            m[a[0]] += pa / p[a[0]] * (F(a, (1.0,) + piv_rest, v) - F(rest, piv_rest, v))
        return m

    for name, v in [("redundant help (v_counts)", v_counts), ("crowding (v_crowd)", v_crowd)]:
        grid = np.linspace(0, 1, 11)
        best = (-1, None)
        for pit in itertools.product(grid, repeat=T):
            val = J_of(N, th, pit, v)
            if val > best[0] + 1e-12:
                best = (val, pit)
        pit = list(best[1])
        # refine the helpful type's write probability
        lo, hi = 0.0, 1.0
        for _ in range(60):
            a1, a2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            f1 = J_of(N, th, (pit[0], a1, pit[2]), v)
            f2 = J_of(N, th, (pit[0], a2, pit[2]), v)
            if f1 < f2:
                lo = a1
            else:
                hi = a2
        pit[1] = (lo + hi) / 2
        m = contrast(tuple(pit), v)
        keep_all = J_of(N, th, (1.0, 1.0, 1.0), v)
        print(f"  {name}: best write rule by type = ({pit[0]:.2f}, {pit[1]:.3f}, {pit[2]:.2f}), "
              f"J = {J_of(N, th, tuple(pit), v):.4f} (keep all: {keep_all:.4f})")
        print(f"     E[contrast | type] at that rule = ({m[0]:+.4f}, {m[1]:+.4f}, {m[2]:+.4f})"
              f"   -> 1 where positive, 0 where negative, interior only where zero")
        # first-order value of the gate over keep-all, and the exact gain
        m1 = contrast((1.0, 1.0, 1.0), v)
        evsi = N * float((p * np.maximum(0.0, -m1)).sum())
        print(f"     first-order gain predicted from keep-all contrasts N*E[max(0,-m)] = {evsi:.4f}; "
              f"exact gain = {J_of(N, th, tuple(pit), v) - keep_all:.4f}")


# --------------------------------------------------------------------------
def check_crn():
    """P18: common seeds across boards: Var of a balanced contrast = 4 nu_o (1 - rho_c)/(M K)"""
    M, K, nu, rho = 8, 4, 0.2, 0.3
    s = np.array([1, -1] * (M // 2), float)
    n = M * K
    Sig = np.zeros((n, n))
    wv = np.zeros(n)
    for b in range(M):
        for k in range(K):
            i = b * K + k
            wv[i] = s[b] * 2.0 / (M * K)
            for b2 in range(M):
                i2 = b2 * K + k
                Sig[i, i2] = nu if b2 == b else rho * nu
    show("contrast variance with shared seeds vs 4 nu_o (1-rho)/(M K)", wv @ Sig @ wv, 4 * nu * (1 - rho) / (M * K))


# --------------------------------------------------------------------------
def check_centred_flip_noise():
    """P15: readout noise of the one-flip score, uncentred with sqrt(N):1 split versus centred"""
    for N in (4, 8):
        K = 180 if N == 4 else 240
        k1 = K / (N + math.sqrt(N))
        unc = 1 / (math.sqrt(N) * k1) + 1 / k1
        # centred: K/N readouts on each one-removed board, score = mean_k Y(b-k) - Y(b-j)
        n = N
        cov = np.eye(n) * (N / K)
        w = -np.eye(n)[0] + np.ones(n) / n
        cen = float(w @ cov @ w)
        show(f"N={N}: uncentred noise x K vs (sqrt(N)+1)^2", unc * K, (math.sqrt(N) + 1) ** 2)
        show(f"N={N}: centred noise x K vs N-1", cen * K, N - 1)


def check_stationary(N):
    """P19: at a stationary point of J_N the conditional outcome Q(t) is equal on the support"""
    v, pit = v_split, (1.0, 1.0, 1.0)

    def train(n):
        best = None
        for start in ([0.3, 0.0, 0.1], [0.0, 0.3, 0.1], [0.1, 0.1, 0.0]):
            r = minimize(lambda th: -J_of(n, th, pit, v), np.array(start), method="L-BFGS-B",
                         bounds=[(-14, 14)] * T, options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
        return best.x

    def Q(n, th):
        p = probs(th)
        q = np.zeros(T)
        for a in itertools.product(range(T), repeat=n):
            pa = float(np.prod([p[t] for t in a]))
            q[a[0]] += pa / p[a[0]] * Fa(a, pit, v)
        return q

    th_s = train(N)
    th_1 = train(1)
    th_m = train(N - 1)
    for name, th in [(f"trained on J_{N} (swarm)", th_s), (f"trained on J_{N - 1} (centred GRPO)", th_m),
                     ("trained on J_1 (each agent alone)", th_1)]:
        p = probs(th)
        q = Q(N, th)
        print(f"  {name:36s}: policy = ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), J_{N} = {J_of(N, th, pit, v):.4f}, "
              f"Q_{N}(type) = ({q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f})")


# --------------------------------------------------------------------------
def check_two_rounds():
    """Two rounds, N = 3, policy depends on the board. Removal credit at each round."""
    N = 3
    v = v_split
    pit = (0.8, 0.6, 0.5)
    par0 = np.array([0.2, -0.1, 0.0, -0.7])  # theta_0..2, eta (repeat penalty for types already on the board)

    def pol(board, par):
        phi = np.array([1.0 if t in board else 0.0 for t in range(T)])
        e = np.exp(par[:T] + par[T] * phi - np.max(par[:T] + par[T] * phi))
        p = e / e.sum()
        return p, phi

    def score(t, p, phi):
        s = np.zeros(T + 1)
        s[:T] = -p
        s[t] += 1.0
        s[T] = phi[t] - float(p @ phi)
        return s

    def F2(board, a, par):  # round-2 posts a written on top of board
        tot = 0.0
        for z in itertools.product((0, 1), repeat=len(a)):
            pz = float(np.prod([pit[a[j]] if z[j] else 1 - pit[a[j]] for j in range(len(a))])) if a else 1.0
            tot += pz * v(tuple(board) + tuple(a[j] for j in range(len(a)) if z[j]))
        return tot

    def V2(board, n2, par):
        p, _ = pol(board, par)
        tot = 0.0
        for a in itertools.product(range(T), repeat=n2):
            tot += float(np.prod([p[t] for t in a])) * F2(board, a, par)
        return tot

    def F1(a, n2, par):
        tot = 0.0
        for z in itertools.product((0, 1), repeat=len(a)):
            pz = float(np.prod([pit[a[j]] if z[j] else 1 - pit[a[j]] for j in range(len(a))])) if a else 1.0
            board = tuple(sorted(a[j] for j in range(len(a)) if z[j]))
            tot += pz * V2(board, n2, par)
        return tot

    def Jfull(n1, n2, par):
        p, _ = pol((), par)
        return sum(float(np.prod([p[t] for t in a])) * F1(a, n2, par) for a in itertools.product(range(T), repeat=n1))

    def gfd(n1, n2, par, h=1e-5):
        g = np.zeros(T + 1)
        for k in range(T + 1):
            e = np.zeros(T + 1)
            e[k] = h
            g[k] = (Jfull(n1, n2, par + e) - Jfull(n1, n2, par - e)) / (2 * h)
        return g

    par = par0
    p0, phi0 = pol((), par)
    g1_unc = np.zeros(T + 1)
    g1_cen = np.zeros(T + 1)
    g2_unc = np.zeros(T + 1)
    g2_cen = np.zeros(T + 1)
    boards = {}
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p0[t] for t in a]))
        FN = F1(a, N, par)
        D = [FN - F1(a[:j] + a[j + 1:], N, par) for j in range(N)]
        Db = sum(D) / N
        for j in range(N):
            g1_unc += pa * D[j] * score(a[j], p0, phi0)
            g1_cen += pa * (D[j] - Db) * score(a[j], p0, phi0)
        for z in itertools.product((0, 1), repeat=N):
            pz = float(np.prod([pit[a[j]] if z[j] else 1 - pit[a[j]] for j in range(N)]))
            board = tuple(sorted(a[j] for j in range(N) if z[j]))
            boards[board] = boards.get(board, 0.0) + pa * pz
    for board, pb in boards.items():
        p, phi = pol(board, par)
        for a in itertools.product(range(T), repeat=N):
            pa = float(np.prod([p[t] for t in a]))
            FN = F2(board, a, par)
            D = [FN - F2(board, a[:j] + a[j + 1:], par) for j in range(N)]
            Db = sum(D) / N
            for j in range(N):
                g2_unc += pb * pa * D[j] * score(a[j], p, phi)
                g2_cen += pb * pa * (D[j] - Db) * score(a[j], p, phi)
    show("two rounds: uncentred removal credit, both rounds  vs grad J", g1_unc + g2_unc, gfd(N, N, par))
    # centred round-1 term = round-1 score term of the swarm with N-1 agents in round 1
    t1 = np.zeros(T + 1)
    for a in itertools.product(range(T), repeat=N - 1):
        pa = float(np.prod([p0[t] for t in a]))
        for j in range(N - 1):
            t1 += pa * F1(a, N, par) * score(a[j], p0, phi0)
    show("two rounds: centred round-1 credit vs round-1 gradient term with N-1 agents in round 1", g1_cen, t1)
    t2 = np.zeros(T + 1)
    for board, pb in boards.items():
        p, phi = pol(board, par)
        for a in itertools.product(range(T), repeat=N - 1):
            pa = float(np.prod([p[t] for t in a]))
            for j in range(N - 1):
                t2 += pb * pa * F2(board, a, par) * score(a[j], p, phi)
    show("two rounds: centred round-2 credit vs round-2 gradient term with N-1 agents in round 2", g2_cen, t2)
    # martingale decomposition of Var(Y)
    J = Jfull(N, N, par)
    e1 = sum(pb * (V2(b, N, par) - J) ** 2 for b, pb in boards.items())
    e2 = 0.0
    nu_o = 0.0
    for board, pb in boards.items():
        p, _ = pol(board, par)
        V = V2(board, N, par)
        for a in itertools.product(range(T), repeat=N):
            pa = float(np.prod([p[t] for t in a]))
            for z in itertools.product((0, 1), repeat=N):
                pz = float(np.prod([pit[a[j]] if z[j] else 1 - pit[a[j]] for j in range(N)]))
                pv = v(tuple(board) + tuple(a[j] for j in range(N) if z[j]))
                e2 += pb * pa * pz * (pv - V) ** 2
                nu_o += pb * pa * pz * pv * (1 - pv)
    show("two rounds: Var(Y) vs round-1 + round-2 + readout components", J * (1 - J), e1 + e2 + nu_o)
    print(f"     components: round 1 {e1:.5f}, round 2 {e2:.5f}, readout {nu_o:.5f}, total {J * (1 - J):.5f}")


# --------------------------------------------------------------------------
def check_flip_allocation():
    """P15/P16 on the last round with a deterministic rule, and a comparison with the random rule.
    Example constants (same as v4): not results."""
    W, kappa, Bw = 16e9, 128e3, 1.9e12
    R, L_post, L_out, ctx = 3, 300, 100, 2000
    sY2, nu_o, nu_b = 0.21, 0.084, 0.04
    for Nag in (4, 8, 16):
        c_chain = R * L_post * (W + Nag * kappa * ctx) / Bw + L_out * (W + kappa * ctx) / Bw
        c_b = 0.0612 * (ctx / 2000)
        c_o = L_out * kappa * ctx / Bw
        var_delta = 0.016  # Var of the in/out contrast across posts (example)
        # deterministic rule: runtime board + N one-flip boards, K_0 : K_1 = sqrt(N) : 1
        A_det = var_delta
        c0 = c_chain + Nag * c_b
        closed = (math.sqrt(A_det * c0) + (math.sqrt(Nag) + 1) * math.sqrt(nu_o * c_o)) ** 2
        best = min(((A_det + nu_o / k0 + nu_o / k1) * (c0 + (k0 + Nag * k1) * c_o), k0, k1)
                   for k0 in range(1, 200) for k1 in range(1, 100))
        # random rule pi = 1/2 with M balanced boards and K readouts (v4, P9)
        A_sto = var_delta / 4
        sto = (math.sqrt(A_sto * c_chain) + math.sqrt(nu_b * c_b) + math.sqrt(nu_o * c_o)) ** 2
        team = (A_det + sY2) * c_chain
        print(f"  N={Nag:2d}: one-flip design: closed form {closed:.4f}, integer search {best[0]:.4f} at K_0={best[1]}, K_1={best[2]} "
              f"(sqrt(N) = {math.sqrt(Nag):.2f}); extra time {100 * (Nag * c_b + (best[1] + Nag * best[2]) * c_o) / c_chain:.0f}%")
        print(f"        signal per unit of variance-time: one-flip {A_det / closed:.4f}, random write {A_sto / sto:.4f}, "
              f"team outcome {A_det / team:.4f}; ceilings 1/c_chain = {1 / c_chain:.4f}")


def check_counterfactual_baseline(N, th, pit, v):
    """P13b: u_j = Y - f(board without j) is unbiased for ANY f; subtracting the group mean
    removes Y and leaves the gradient of E[f] over swarms with one agent fewer;
    zeroing the score of unwritten posts needs E[f] = mu_out when the rule depends on content"""
    p = probs(th)

    def f_any(types_in):  # a deliberately wrong critic: distorted and shifted
        return 0.6 * v(types_in) ** 1.7 + 0.07 * len(types_in) + 0.11

    g_unc = np.zeros(T)
    g_cen = np.zeros(T)
    g_zero = np.zeros(T)
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        for z in itertools.product((0, 1), repeat=N):
            pz = float(np.prod([pit[a[j]] if z[j] else 1 - pit[a[j]] for j in range(N)]))
            if pz == 0:
                continue
            y = v(tuple(a[j] for j in range(N) if z[j]))
            u = [y - f_any(tuple(a[k] for k in range(N) if z[k] and k != j)) for j in range(N)]
            ub = sum(u) / N
            for j in range(N):
                g_unc += pa * pz * u[j] * psi(a[j], p)
                g_cen += pa * pz * (u[j] - ub) * psi(a[j], p)
                g_zero += pa * pz * (u[j] if z[j] else 0.0) * psi(a[j], p)
    gN = grad_fd(N, th, pit, v)
    show("Y - f(board without j), wrong f, uncentred  vs grad J_N", g_unc, gN)
    show("same, group mean subtracted  vs grad of E[f] on the (N-1)-swarm", g_cen, grad_fd(N - 1, th, pit, f_any))
    grad_pi = sum(pit[t] * p[t] * psi(t, p) for t in range(T))
    bias = N * (J_of(N - 1, th, pit, v) - J_of(N - 1, th, pit, f_any)) * grad_pi
    show("same, unwritten posts set to zero: bias vs N (mu_out - E f) grad E[pi(a)]", g_zero - gN, bias)
    cos = float(g_cen @ gN / (np.linalg.norm(g_cen) * np.linalg.norm(gN)))
    print(f"  cos(centred update with the wrong critic, grad J_N) = {cos:.4f}")


def check_expansion(N, th, pit, v):
    """P20: J(theta') = sum_t C(N,t) E[F prod_{j<=t} delta_j]; first term is the GRPO surrogate"""
    p = probs(th)
    rng = np.random.default_rng(3)
    d = rng.normal(size=T)
    for eps in (0.1, 0.4):
        p2 = probs(th + eps * d)
        delta = p2 / p - 1.0
        terms = np.zeros(N + 1)
        for a in itertools.product(range(T), repeat=N):
            pa = float(np.prod([p[t] for t in a]))
            Fv = Fa(a, pit, v)
            prod = 1.0
            terms[0] += pa * Fv
            for t in range(1, N + 1):
                prod *= delta[a[t - 1]]
                terms[t] += math.comb(N, t) * pa * Fv * prod
        J2 = J_of(N, th + eps * d, pit, v)
        chi2 = float((p * delta ** 2).sum())
        err = show(f"step {eps}: sum of the N+1 terms vs J(theta')", terms.sum(), J2)
        print(f"     J' - J = {J2 - terms[0]:+.6f}; order 1 (the surrogate) {terms[1]:+.6f}, order 2 {terms[2]:+.6f}, "
              f"order 3 {terms[3]:+.6f}, order 4 {terms[4]:+.6f}; chi^2 = {chi2:.4f}")


def check_leave_two_out(N, th, pit, v, label):
    """P7b: baseline built from the other posts only (leave-two-out) is unbiased for any coefficient
    and removes part of the removal noise G"""
    p = probs(th)
    JN = J_of(N, th, pit, v)
    f1 = np.zeros(T)
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        f1[a[0]] += pa / p[a[0]] * Fa(a, pit, v)
    f1 -= JN
    rows = []
    g1 = np.zeros(T)
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        FN = Fa(a, pit, v)
        for j in range(N):
            rest = a[:j] + a[j + 1:]
            D = FN - Fa(rest, pit, v)
            L = sum(Fa(rest, pit, v) - Fa(rest[:k] + rest[k + 1:], pit, v) for k in range(N - 1)) / (N - 1)
            g1 += pa * (D - L) * psi(a[j], p)
            if j == 0:
                rows.append((pa, D - f1[a[0]], L))
    show(f"[{label}] removal credit minus leave-two-out baseline (c = 1) vs grad J_N", g1, grad_fd(N, th, pit, v))
    w = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows]); L = np.array([r[2] for r in rows])
    em, Lm = (w * e).sum(), (w * L).sum()
    var_e = (w * (e - em) ** 2).sum(); var_L = (w * (L - Lm) ** 2).sum(); cov = (w * (e - em) * (L - Lm)).sum()
    cstar = cov / var_L
    print(f"     noise of the score around f_1: no extra baseline {var_e:.6f}; c = 1: {var_e - 2 * cov + var_L:.6f}; "
          f"best c = {cstar:.2f}: {var_e - cov ** 2 / var_L:.6f}")


def check_semivalue_objectives(N, th, v, label):
    """P5b: every semivalue credit is the exact gradient of a mixture of keep-all swarm objectives:
    Shapley -> sum_k J_k / k ; Banzhaf -> sum_k C(N,k) 2^-(N-1) J_k ; leave-one-out -> J_N"""
    p = probs(th)
    pit = (1.0,) * T
    g_shap = np.zeros(T)
    g_banz = np.zeros(T)
    idx = list(range(N))
    for a in itertools.product(range(T), repeat=N):
        pa = float(np.prod([p[t] for t in a]))
        for j in range(N):
            others = [k for k in idx if k != j]
            phi = 0.0
            bz = 0.0
            for r in range(N):
                for S in itertools.combinations(others, r):
                    mc = v(tuple(a[k] for k in sorted(S + (j,)))) - v(tuple(a[k] for k in S))
                    phi += math.factorial(r) * math.factorial(N - 1 - r) / math.factorial(N) * mc
                    bz += mc / 2 ** (N - 1)
            g_shap += pa * phi * psi(a[j], p)
            g_banz += pa * bz * psi(a[j], p)
    grads = {k: grad_fd(k, th, pit, v) for k in range(1, N + 1)}
    show(f"[{label}] Shapley credit vs grad of sum_k J_k / k", g_shap, sum(grads[k] / k for k in grads))
    show(f"[{label}] Banzhaf credit vs grad of sum_k C(N,k) 2^-(N-1) J_k", g_banz,
         sum(math.comb(N, k) / 2 ** (N - 1) * grads[k] for k in grads))
    gN = grads[N]
    for name, g in (("Shapley", g_shap), ("Banzhaf", g_banz)):
        print(f"     cos({name} update, grad J_N) = {float(g @ gN / (np.linalg.norm(g) * np.linalg.norm(gN))):.4f}")


def check_shapley_optimum(N):
    """what training on the Shapley objective converges to in the split-evidence game"""
    v, pit = v_split, (1.0, 1.0, 1.0)
    obj = lambda th: -sum(J_of(k, th, pit, v) / k for k in range(1, N + 1))
    best = None
    for start in ([0.3, 0.0, 0.1], [0.0, 0.3, 0.1], [0.1, 0.1, 0.0]):
        r = minimize(obj, np.array(start), method="L-BFGS-B", bounds=[(-14, 14)] * T,
                     options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    p = probs(best.x)
    print(f"  trained on sum_k J_k/k (Shapley credit): policy = ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), "
          f"J_{N} = {J_of(N, best.x, pit, v):.4f}")


def main():
    rng = np.random.default_rng(7)
    th = np.array([-1.0, 0.6, -0.4])
    print("P13b counterfactual baseline with an arbitrary critic")
    check_counterfactual_baseline(4, th, (0.9, 0.5, 0.3), v_counts)
    check_counterfactual_baseline(4, th, (1.0, 1.0, 0.0), v_counts)
    print("P20  exact expansion of the objective around the sampling policy")
    check_expansion(4, th, (1.0, 1.0, 1.0), v_counts)
    check_expansion(4, np.array([0.3, 0.0, 0.1]), (1.0, 1.0, 1.0), v_split)
    print("P13  group mean on removal credit = gradient of the swarm with one agent fewer")
    check_centring(4, th, (0.5, 0.5, 0.5), v_counts, "counts game, pi = 1/2")
    check_centring(4, th, (1.0, 1.0, 1.0), v_counts, "counts game, keep all")
    check_centring(4, th, (0.9, 0.5, 0.3), v_counts, "counts game, content-dependent rule")
    check_centring(4, np.array([0.3, 0.0, 0.1]), (1.0, 1.0, 1.0), v_split, "split-evidence game, keep all")
    print("P14  removal versus substitution")
    check_removal_vs_substitution(4, th, (1.0, 1.0, 1.0), v_counts)
    check_removal_vs_substitution(4, np.array([0.3, 0.0, 0.1]), (1.0, 1.0, 1.0), v_split)
    print("P5b  what each classical credit optimises")
    check_semivalue_objectives(4, th, v_counts, "counts game")
    check_semivalue_objectives(4, np.array([0.3, 0.0, 0.1]), v_split, "split-evidence game")
    check_shapley_optimum(4)
    print("P7b  leave-two-out baseline")
    check_leave_two_out(4, th, (1.0, 1.0, 1.0), v_counts, "counts game")
    check_leave_two_out(4, np.array([0.3, 0.0, 0.1]), (1.0, 1.0, 1.0), v_split, "split-evidence game")
    print("P15  optimal design of the boards for a given run-time write rule")
    check_optimal_design(rng)
    print("P16  allocation over nested levels with the ordering constraint")
    check_allocation(rng)
    print("P17  write rule: first-order condition and the value of a gate")
    check_gate(4, th)
    print("P18  shared seeds across boards")
    check_crn()
    check_centred_flip_noise()
    print("P19  what the swarm gradient converges to (split-evidence game, N = 4)")
    check_stationary(4)
    print("Two rounds (N = 3, board-dependent policy, content-dependent rule)")
    check_two_rounds()
    print("Last-round allocation under a deterministic rule (example constants)")
    check_flip_allocation()


if __name__ == "__main__":
    main()
