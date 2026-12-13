"""Exact checks of the identities in DERIVATION_v4 on a toy swarm round.

Toy round: N posts, each post has a type drawn i.i.d. from a softmax policy
(0 = helpful, 1 = neutral, 2 = misleading). A post enters the board with a
probability that may depend on its own type (the write rule). The outcome is
Bernoulli(v(board)), with a non-additive v (helpful posts are redundant).
All expectations are computed by enumeration, so the comparisons are exact up
to floating point. These are checks of the mathematics, not model results.
"""
import itertools
from math import factorial, sqrt

import numpy as np

T = 3
THETA = np.array([-1.0, 0.6, -0.4])


def probs(th):
    e = np.exp(th - th.max())
    return e / e.sum()


def v_counts(g, m):
    return float(np.clip(0.05 + 0.55 * (1 - 0.5 ** g) - 0.12 * m, 0.01, 0.99))


def v(types, S):
    g = sum(1 for j in S if types[j] == 0)
    m = sum(1 for j in S if types[j] == 2)
    return v_counts(g, m)


def pz_of(t, z, pi_type):
    out = 1.0
    for j, zj in enumerate(z):
        out *= pi_type[t[j]] if zj else 1 - pi_type[t[j]]
    return out


def J_of(theta, pi_type, N):
    p = probs(theta)
    tot = 0.0
    for t in itertools.product(range(T), repeat=N):
        pt = float(np.prod([p[a] for a in t]))
        for z in itertools.product((0, 1), repeat=N):
            pz = pz_of(t, z, pi_type)
            if pz == 0:
                continue
            tot += pt * pz * v(t, [j for j in range(N) if z[j]])
    return tot


def grad_fd(theta, pi_type, N, h=1e-5):
    g = np.zeros(T)
    for k in range(T):
        d = np.zeros(T)
        d[k] = h
        g[k] = (J_of(theta + d, pi_type, N) - J_of(theta - d, pi_type, N)) / (2 * h)
    return g


def expect_grad(score_fn, theta, pi_type, N):
    """E[ sum_j u_j * psi_j ] with u_j = score_fn(t, z, y, j)."""
    p = probs(theta)
    g = np.zeros(T)
    for t in itertools.product(range(T), repeat=N):
        pt = float(np.prod([p[a] for a in t]))
        for z in itertools.product((0, 1), repeat=N):
            pz = pz_of(t, z, pi_type)
            if pz == 0:
                continue
            pv = v(t, [j for j in range(N) if z[j]])
            for y, py in ((1, pv), (0, 1 - pv)):
                w = pt * pz * py
                if w == 0:
                    continue
                for j in range(N):
                    psi = -p.copy()
                    psi[t[j]] += 1
                    g += w * score_fn(t, z, y, j) * psi
    return g


def mu_out(theta, pi_type, N):
    return J_of(theta, pi_type, N - 1)


def mu_in(a, theta, pi_type, N):
    p = probs(theta)
    tot = 0.0
    for t in itertools.product(range(T), repeat=N - 1):
        pt = float(np.prod([p[b] for b in t]))
        for z in itertools.product((0, 1), repeat=N - 1):
            pz = pz_of(t, z, pi_type)
            if pz == 0:
                continue
            full = (a,) + t
            S = [0] + [j + 1 for j in range(N - 1) if z[j]]
            tot += pt * pz * v(full, S)
    return tot


def semivalue(t, j, q, N):
    others = [i for i in range(N) if i != j]
    tot = 0.0
    for r in range(len(others) + 1):
        for S in itertools.combinations(others, r):
            w = q ** r * (1 - q) ** (len(others) - r)
            tot += w * (v(t, list(S) + [j]) - v(t, list(S)))
    return tot


def shapley(t, j, N):
    others = [i for i in range(N) if i != j]
    tot = 0.0
    for r in range(len(others) + 1):
        w = factorial(r) * factorial(N - r - 1) / factorial(N)
        for S in itertools.combinations(others, r):
            tot += w * (v(t, list(S) + [j]) - v(t, list(S)))
    return tot


def show(name, got, want):
    err = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
    print(f"  {name:<58s} max|diff| = {err:.2e}")
    return err


def main():
    N = 4
    np.set_printoptions(precision=5, suppress=True)
    p = probs(THETA)

    for label, pi_type in (("constant write rule pi = 0.5", np.array([0.5, 0.5, 0.5])),
                           ("content-dependent write rule (0.8, 0.5, 0.3)", np.array([0.8, 0.5, 0.3]))):
        print(f"\n=== {label} ===")
        J = J_of(THETA, pi_type, N)
        g_true = grad_fd(THETA, pi_type, N)
        m_out = mu_out(THETA, pi_type, N)
        m_in = np.array([mu_in(a, THETA, pi_type, N) for a in range(T)])
        delta = m_in - m_out
        print(f"  J = {J:.5f}   mu_out = {m_out:.5f}   Delta(type) = {delta}")
        print(f"  true gradient (finite differences) = {g_true}")

        # Proposition 1: round group with the team outcome
        print("  [P1] round group + team outcome: every score equals Y, so score - group mean = 0")

        # Proposition 2/4: exact advantage
        Q = m_out + pi_type * delta
        show("[P4] J = sum_a p(a) Q(a),  Q = mu_out + pi*Delta", (p * Q).sum(), J)
        g_adv = N * sum(p[a] * (pi_type[a] * delta[a]) * (np.eye(T)[a] - p) for a in range(T))
        show("[P4] gradient = N E[pi(a) Delta(a) psi(a)]", g_adv, g_true)

        # Proposition 3: dilution bound
        alpha2 = float((p * (Q - J) ** 2).sum())
        nu_o = 0.0
        for t in itertools.product(range(T), repeat=N):
            pt = float(np.prod([p[a] for a in t]))
            for z in itertools.product((0, 1), repeat=N):
                pv = v(t, [j for j in range(N) if z[j]])
                nu_o += pt * pz_of(t, z, pi_type) * pv * (1 - pv)
        sY2 = J * (1 - J)
        print(f"  [P3] N*alpha^2 = {N * alpha2:.5f}  <=  sigma_Y^2 - nu_o = {sY2 - nu_o:.5f}   "
              f"(sigma_Y^2 = {sY2:.5f}, nu_o = {nu_o:.5f}); reliability alpha^2/sigma_Y^2 = {alpha2 / sY2:.4f}")

        # Episode group, team outcome (unbiased)
        show("[P3] E[sum_j Y psi_j] (team outcome, episode group)",
             expect_grad(lambda t, z, y, j: y, THETA, pi_type, N), g_true)

        # Proposition 6: masked score with the pinned baseline
        show("[P6] E[sum_j z_j (Y - mu_out) psi_j]",
             expect_grad(lambda t, z, y, j: z[j] * (y - m_out), THETA, pi_type, N), g_true)
        g_wrong = expect_grad(lambda t, z, y, j: z[j] * (y - J), THETA, pi_type, N)
        grad_Epi = sum(p[a] * pi_type[a] * (np.eye(T)[a] - p) for a in range(T))
        show("[P6] baseline J instead of mu_out: bias vs N(mu_out-J) grad E[pi]",
             g_wrong - g_true, N * (m_out - J) * grad_Epi)
        print(f"       size of that bias = {np.abs(g_wrong - g_true).max():.5f}")

        # Proposition 7: in/out contrast (Horvitz-Thompson form), one row; linear in rows
        show("[P7] E[sum_j pi_j Y (z_j/pi_j - (1-z_j)/(1-pi_j)) psi_j]",
             expect_grad(lambda t, z, y, j: pi_type[t[j]] * y *
                         (z[j] / pi_type[t[j]] - (1 - z[j]) / (1 - pi_type[t[j]])),
                         THETA, pi_type, N), g_true)

        # Additive rubric reward
        lam = 0.5
        g_add = expect_grad(lambda t, z, y, j: y + lam * pi_type[t[j]], THETA, pi_type, N)
        show("[P4] additive rubric reward: bias vs lam*N*grad E[pi]", g_add - g_true, lam * N * grad_Epi)
        print(f"       size of that bias = {np.abs(g_add - g_true).max():.5f}")

        # Proposition 12: functional derivative of J with respect to the write rule
        h = 1e-5
        fd = []
        for a in range(T):
            d = np.zeros(T)
            d[a] = h
            fd.append((J_of(THETA, pi_type + d, N) - J_of(THETA, pi_type - d, N)) / (2 * h))
        show("[P12] dJ/dpi(a) = N p(a) Delta(a)", fd, N * p * delta)

        # per-post score variance: team outcome vs masked
        var_team = sum(p[a] * (Q[a] * (1 - Q[a])) for a in range(T))
        var_mask = 0.0
        for a in range(T):
            m2 = pi_type[a] * (m_in[a] * (1 - m_out) ** 2 + (1 - m_in[a]) * m_out ** 2)
            var_mask += p[a] * (m2 - (pi_type[a] * delta[a]) ** 2)
        print(f"  [P6] per-post score variance: team outcome {var_team:.5f}, masked {var_mask:.5f}, "
              f"ratio {var_mask / var_team:.3f} (mean pi = {(p * pi_type).sum():.3f})")

    # Proposition 5: which counterfactual
    print("\n=== Proposition 5: the credit rule is tied to the write rule ===")
    for q in (0.3, 0.5, 0.8):
        piq = np.array([q, q, q])
        gq = grad_fd(THETA, piq, N)
        got = expect_grad(lambda t, z, y, j, q=q: q * semivalue(t, j, q, N), THETA, piq, N)
        show(f"E[sum_j q*beta_j(q) psi_j] = grad J_q, q = {q}", got, gq)
    g_keep = grad_fd(THETA, np.array([1.0, 1.0, 1.0]), N)
    g_loo = expect_grad(lambda t, z, y, j: v(t, list(range(N))) - v(t, [i for i in range(N) if i != j]),
                        THETA, np.array([1.0, 1.0, 1.0]), N)
    show("leave-one-out credit gives grad J of the keep-all board", g_loo, g_keep)
    g_half = grad_fd(THETA, np.array([0.5, 0.5, 0.5]), N)
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    g_sh = expect_grad(lambda t, z, y, j: shapley(t, j, N), THETA, np.array([1.0, 1.0, 1.0]), N)
    print(f"  board with pi = 0.5: true gradient          {g_half}")
    print(f"  0.5 * leave-one-out credit                  {0.5 * g_loo}   cos = {cos(g_loo, g_half):.4f}")
    print(f"  0.5 * Shapley credit                        {0.5 * g_sh}   cos = {cos(g_sh, g_half):.4f}")

    # dividend identity on a random game
    rng = np.random.default_rng(1)
    n = 5
    val = {S: rng.normal() for r in range(n + 1) for S in itertools.combinations(range(n), r)}
    val[()] = 0.0
    div = {}
    for r in range(n + 1):
        for S in itertools.combinations(range(n), r):
            div[S] = sum((-1) ** (len(S) - k) * val[U] for k in range(len(S) + 1)
                         for U in itertools.combinations(S, k))
    q = 0.37
    j = 2
    others = [i for i in range(n) if i != j]
    beta = sum(q ** r * (1 - q) ** (n - 1 - r) *
               (val[tuple(sorted(S + (j,)))] - val[S])
               for r in range(n) for S in itertools.combinations(others, r))
    beta_div = sum(d * q ** (len(S) - 1) for S, d in div.items() if j in S)
    show("beta_j(q) = sum_{T ni j} d_T q^(|T|-1) on a random game", beta, beta_div)
    sh = sum(factorial(r) * factorial(n - r - 1) / factorial(n) *
             (val[tuple(sorted(S + (j,)))] - val[S])
             for r in range(n) for S in itertools.combinations(others, r))
    show("Shapley_j = sum_{T ni j} d_T / |T|", sh, sum(d / len(S) for S, d in div.items() if j in S))

    # Proposition 7': balanced rows (randomised Hadamard) vs independent rows
    print("\n=== Proposition 7': independent rows vs balanced rows (N = 7, M = 8, pi = 1/2) ===")
    H2 = np.array([[1, 1], [1, -1]])
    H8 = np.kron(np.kron(H2, H2), H2)[:, 1:]
    t7 = (0, 1, 2, 1, 0, 1, 2)
    Nn, M = 7, 8
    for K in (1, 4):
        c = 0.0
        beta = np.zeros(Nn)
        second = np.zeros(Nn)
        for z in itertools.product((0, 1), repeat=Nn):
            pv = v(t7, [j for j in range(Nn) if z[j]])
            c += pv / 2 ** Nn
        for z in itertools.product((0, 1), repeat=Nn):
            pv = v(t7, [j for j in range(Nn) if z[j]])
            s = 2 * np.array(z) - 1
            beta += 2 * s * pv / 2 ** Nn
            second += 4 * ((pv - c) ** 2 + pv * (1 - pv) / K) / 2 ** Nn
        var_iid = (second - beta ** 2) / M
        mean_h = np.zeros(Nn)
        sq_h = np.zeros(Nn)
        noise_h = 0.0
        for eps in itertools.product((-1, 1), repeat=Nn):
            S_rows = H8 * np.array(eps)
            vals = np.array([v(t7, [j for j in range(Nn) if S_rows[m, j] == 1]) for m in range(M)])
            est = 2 * (S_rows * vals[:, None]).mean(axis=0)
            mean_h += est / 2 ** Nn
            sq_h += est ** 2 / 2 ** Nn
            noise_h += (4 / M ** 2) * (vals * (1 - vals)).sum() / K / 2 ** Nn
        var_h = sq_h - mean_h ** 2 + noise_h
        show(f"K = {K}: balanced rows are unbiased for beta_j(1/2)", mean_h, beta)
        print(f"       mean variance of the contrast: independent rows {var_iid.mean():.5f}, "
              f"balanced rows {var_h.mean():.5f}, ratio {var_h.mean() / var_iid.mean():.3f}")

    # Proposition 9: allocation
    print("\n=== Proposition 9: allocation (example constants, not measurements) ===")
    W, kappa, Bw, tc = 16e9, 128e3, 1.9e12, 51e-6
    L_post, L_out, ctx, Nag, R = 300, 100, 2000, 8, 3
    c_chain = R * L_post * (W + Nag * kappa * ctx) / Bw + L_out * (W + kappa * ctx) / Bw
    c_b = 4 * L_post * tc
    c_o = L_out * kappa * ctx / Bw
    sY2, nu_o, nu_b, Aprime, pi = 0.21, 0.084, 0.04, 0.004, 0.5
    odds = pi / (1 - pi)  # in/out contrast with both means estimated from the same rows
    A, Bc, D = Aprime, odds * nu_b, odds * nu_o
    print(f"  time: chain {c_chain:.3f} s, one more board {c_b:.4f} s, one more readout {c_o:.4f} s")
    Mstar = sqrt(Bc * c_chain / (A * c_b))
    Kstar = sqrt(nu_o * c_b / (nu_b * c_o))
    closed = (sqrt(A * c_chain) + sqrt(Bc * c_b) + sqrt(D * c_o)) ** 2
    best = min(((A + Bc / m + D / (m * k)) * (c_chain + m * c_b + m * k * c_o), m, k)
               for m in range(1, 200) for k in range(1, 40))
    print(f"  closed form: M* = {Mstar:.1f}, K* = {Kstar:.1f}, min variance x time = {closed:.5f}")
    print(f"  integer search: M = {best[1]}, K = {best[2]}, variance x time = {best[0]:.5f}")
    team = (A + sY2) * c_chain
    mask = (A + pi * (sY2 - A)) * c_chain
    print(f"  team outcome, chain: {team:.4f}  -> gain {team / best[0]:.1f}x")
    print(f"  masked, chain:       {mask:.4f}  -> gain {mask / best[0]:.1f}x")
    print(f"  exact scores (limit): {A * c_chain:.4f} -> gain {team / (A * c_chain):.1f}x")
    Mi, Ki = best[1], best[2]
    extra = (Mi * c_b + Mi * Ki * c_o) / c_chain
    print(f"  extra time for {Mi} boards x {Ki} readouts: {100 * extra:.0f}% of one chain "
          f"(one board {100 * c_b / c_chain:.2f}%, one readout {100 * c_o / c_chain:.2f}%)")
    for m_, k_ in ((8, 4), (16, 4)):
        val = (A + Bc / m_ + D / (m_ * k_)) * (c_chain + m_ * c_b + m_ * k_ * c_o)
        print(f"  M = {m_}, K = {k_}: variance x time = {val:.4f} -> gain {team / val:.1f}x, "
              f"extra time {100 * (m_ * c_b + m_ * k_ * c_o) / c_chain:.0f}%")
    for name, up in (("round 2 posts", 0.03 + 0.03), ("round 1 posts", 0.086)):
        before = pi * (up + nu_b + nu_o)
        after = pi * (up + nu_b / Mi + nu_o / (Mi * Ki))
        print(f"  {name}: score noise {before:.4f} -> {after:.4f}  ({before / after:.1f}x)")


if __name__ == "__main__":
    main()
