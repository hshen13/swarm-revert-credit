# -*- coding: utf-8 -*-
"""Numerical checks for the concurrency, KV-cache, budget and baseline chapters of the derivation (v10).

Sections continue the numbering of check_v11.py.  Exact enumeration wherever possible; the two places that
use a random toy network say so.  Toy numbers are illustrations, not results.  Run:  python check_v12.py
"""
import itertools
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


# --------------------------------------------------------------------------------------------------------------
print("S21  time under concurrency: wave time = W*max(len) + w*sum(len); credit for the time of the current wave")
W, w = 10.91, 0.882  # ms, fitted on the Qwen3.5-9B waves (measurement A22b)
LEN = np.arange(1, 6)
THETA = np.array([0.3, -0.2, 0.1, 0.4, -0.5])  # one length policy for every width


def wave_time(ls):
    return W * max(ls) + w * sum(ls)


def time_checks(K, theta):
    pi = softmax(theta)
    score = np.eye(len(LEN)) - pi  # row l: d log pi(l) / d theta
    rows = []
    mean_T = 0.0
    for idx in itertools.product(range(len(LEN)), repeat=K):
        ls = [LEN[i] for i in idx]
        p = float(np.prod([pi[i] for i in idx]))
        T = wave_time(ls)
        mean_T += p * T
        rows.append((idx, ls, p, T))
    exact = np.zeros(len(LEN))
    g_max = np.zeros(len(LEN))
    g_sum = np.zeros(len(LEN))
    mean_D = sum(p * (T - wave_time(ls[1:])) for _, ls, p, T in rows)  # the same for every output by symmetry
    first = {"team, no baseline": np.zeros(len(LEN)), "team, constant baseline": np.zeros(len(LEN)), "difference": np.zeros(len(LEN)),
             "difference, constant baseline": np.zeros(len(LEN))}
    second = {k: 0.0 for k in first}
    for idx, ls, p, T in rows:
        scores = [score[i] for i in idx]
        total = sum(scores)
        exact += p * T * total
        g_max += p * max(ls) * total
        g_sum += p * sum(ls) * total
        diff = np.zeros(len(LEN))
        for a in range(K):
            rest = ls[:a] + ls[a + 1:]
            diff += (T - wave_time(rest)) * scores[a]
        for k, g in (("team, no baseline", T * total), ("team, constant baseline", (T - mean_T) * total), ("difference", diff),
                     ("difference, constant baseline", diff - mean_D * total)):
            first[k] += p * g
            second[k] += p * float(g @ g)
    var = {k: second[k] - float(first[k] @ first[k]) for k in first}
    F = np.cumsum(pi)
    emax = sum(1 - (F[t - 1] if t else 0.0) ** K for t in range(len(LEN)))
    emax_enum = sum(p * max(ls) for _, ls, p, _ in rows)
    cos = float(g_sum @ exact / np.linalg.norm(g_sum) / np.linalg.norm(exact))
    return exact, first, var, emax, emax_enum, cos, g_max, g_sum


for K in (2, 4, 6):
    exact, first, var, emax, emax_enum, cos, g_max, g_sum = time_checks(K, THETA)
    err = max(np.abs(first[k] - exact).max() for k in first)
    print(f"   K={K}: largest error of the four estimators' means {err:.1e}; variance: team without baseline {var['team, no baseline']:.1f}, "
          f"team with constant baseline {var['team, constant baseline']:.1f}, difference {var['difference']:.1f}, "
          f"difference with constant baseline {var['difference, constant baseline']:.1f} "
          f"(team / difference, both with constant baselines: {var['team, constant baseline'] / var['difference, constant baseline']:.2f}); "
          f"cos(grad E[sum], grad E[T]) {cos:.3f}")
    check(f"K={K}: team time and difference credit (with or without a constant baseline) all give the exact gradient of E[T]", err < 1e-9)
    check(f"K={K}: grad E[T] = W grad E[max] + w grad E[sum]", np.abs(exact - (W * g_max + w * g_sum)).max() < 1e-9)
    check(f"K={K}: E[max] = sum_t (1 - F(t-1)^K)", abs(emax - emax_enum) < 1e-12)
print(f"   marginal wall time of one more token under the fit: {w:.3f} ms while another output is still running, {W + w:.2f} ms after all others ended (ratio {(W + w) / w:.1f})")
print("   toy only: lengths 1..5 from one softmax; the cosine says how close a per-token penalty is to the time gradient in this toy, nothing about a language model")

# --------------------------------------------------------------------------------------------------------------
print("S22  rollouts per task under a budget: two-stage sampling with a shared-prefix cost")


def best_real(f, lo, hi):
    grid = np.linspace(lo, hi, 400001)
    return grid[int(np.argmin(f(grid)))]


for A, V, c0, c1 in ((1.0, 5.4, 0.74, 1.0), (1.0, 21.6, 0.74, 1.0), (1.0, 100.0, 1.78, 1.0), (0.3, 40.0, 4.0, 1.0)):
    g_free = best_real(lambda G: (A + V / G) * (c0 + G * c1), 0.05, 200)
    closed = math.sqrt(V * c0 / (A * c1))
    check(f"A={A}, V={V}, c0/c1={c0 / c1:.2f}: optimum without a group baseline sqrt(V c0/(A c1)) = {closed:.3f} (grid {g_free:.3f})", abs(g_free - closed) < 2e-3)
    g_grp = best_real(lambda G: (A + V / (G - 1)) * (c0 + G * c1), 1.0005, 400)
    closed_g = 1 + math.sqrt(V * (c0 + c1) / (A * c1))
    check(f"      approximate leave-one-out objective (A + V/(G-1))(c0 + G c1): optimum 1 + sqrt(V(c0+c1)/(A c1)) = {closed_g:.3f} (grid {g_grp:.3f})", abs(g_grp - closed_g) < 3e-3)
f0 = [(1.0 + 30.0 / G) * (0.0 + G * 1.0) for G in (1, 2, 4, 8)]
check("no shared cost (c0 = 0): the variance-times-budget product only grows with G, so G = 1", all(f0[i] < f0[i + 1] for i in range(3)))

# exact within-task variance of the leave-one-out estimator on a small softmax policy
theta = np.array([0.2, -0.4, 0.9])
pi = softmax(theta)
score = np.eye(3) - pi
p = pi[0]  # action 0 succeeds
grad_J = p * score[0]
E_s2 = sum(pi[a] * float(score[a] @ score[a]) for a in range(3))
V_true = sum(pi[a] * ((a == 0) - p) ** 2 * float(score[a] @ score[a]) for a in range(3)) - float(grad_J @ grad_J)
for G in (2, 3, 4):
    m1 = np.zeros(3)
    m2 = 0.0
    for acts in itertools.product(range(3), repeat=G):
        pr = float(np.prod([pi[a] for a in acts]))
        ys = [float(a == 0) for a in acts]
        g = sum((ys[i] - (sum(ys) - ys[i]) / (G - 1)) * score[acts[i]] for i in range(G)) / G
        m1 += pr * g
        m2 += pr * float(g @ g)
    var = m2 - float(m1 @ m1)
    formula = V_true / G + (p * (1 - p) * E_s2 + float(grad_J @ grad_J)) / (G * (G - 1))
    approx = V_true / (G - 1)
    print(f"   G={G}: leave-one-out estimator, exact variance {var:.6f}; formula V/G + [p(1-p)E|s|^2 + |grad J|^2]/(G(G-1)) = {formula:.6f}; V/(G-1) = {approx:.6f}")
    check(f"G={G}: the leave-one-out estimator is unbiased for grad J", np.abs(m1 - grad_J).max() < 1e-12)
    check(f"G={G}: exact variance of the leave-one-out estimator matches the formula", abs(var - formula) < 1e-12)

# seeded simulation of the two-stage variance formula
rng = np.random.default_rng(5)
M, G, reps = 40, 4, 40000
m = rng.normal(size=(reps, M)) * 0.5
noise = rng.normal(size=(reps, M, G)) * 2.0
est_mean = (m[:, :, None] + noise).mean(axis=(1, 2))
print(f"   simulated variance {est_mean.var():.5f}; formula (A + V/G)/M = {(0.25 + 4.0 / G) / M:.5f}")
check("two-stage variance formula matches a seeded simulation within 3%", abs(est_mean.var() - (0.25 + 4.0 / G) / M) / ((0.25 + 4.0 / G) / M) < 0.03)
c0, c1 = 0.74, 1.0
for G in (2, 4, 8):
    print(f"   measured cost ratio c0/c1 = {c0 / c1:.2f}: G* >= {G} without a group baseline needs V/A >= {G * G * c1 / c0:.1f}")

# --------------------------------------------------------------------------------------------------------------
print("S23  replay on a prefix tree gives the same loss and gradient (toy causal network, random weights, no dropout)")
V_, d = 7, 6


def init(seed):
    r = np.random.default_rng(seed)
    return {"E": r.normal(size=(V_, d)) * 0.5, "P": r.normal(size=(16, d)) * 0.5,
            "Wq": r.normal(size=(2, d, d)) * 0.4, "Wk": r.normal(size=(2, d, d)) * 0.4, "Wv": r.normal(size=(2, d, d)) * 0.4,
            "Wo": r.normal(size=(2, d, d)) * 0.4, "W1": r.normal(size=(2, d, 4 * d)) * 0.3, "W2": r.normal(size=(2, 4 * d, d)) * 0.3,
            "U": r.normal(size=(d, V_)) * 0.5}


def forward(par, tokens, pos, mask, gate=None, dq=None, dv=None, gate_prompt=None, dq_p=None, dv_p=None):
    """Causal network on any ancestor-or-self mask.  gate marks generated positions that use the adapter (dq, dv);
    gate_prompt marks prompt positions that use a second adapter copy (dq_p, dv_p)."""
    h = par["E"][tokens] + par["P"][pos]
    states = []
    for layer in range(2):
        Wq = np.broadcast_to(par["Wq"][layer], (len(tokens), d, d)).copy()
        Wv = np.broadcast_to(par["Wv"][layer], (len(tokens), d, d)).copy()
        if gate is not None:
            Wq[gate] += dq[layer]
            Wv[gate] += dv[layer]
        if gate_prompt is not None:
            Wq[gate_prompt] += dq_p[layer]
            Wv[gate_prompt] += dv_p[layer]
        q = np.einsum("nd,nde->ne", h, Wq)
        k = h @ par["Wk"][layer]
        v = np.einsum("nd,nde->ne", h, Wv)
        states.append((k.copy(), v.copy()))
        a = q @ k.T / math.sqrt(d)
        a = np.where(mask, a, -1e30)
        a = np.exp(a - a.max(axis=1, keepdims=True))
        a = a / a.sum(axis=1, keepdims=True)
        h = h + (a @ v) @ par["Wo"][layer]
        h = h + np.tanh(h @ par["W1"][layer]) @ par["W2"][layer]
    logits = h @ par["U"]
    logits = logits - logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)), states


def loss_separate(par, seqs):
    total = 0.0
    for prompt, comp, wt in seqs:
        x = np.asarray(prompt + comp)
        n = len(x)
        lp, _ = forward(par, x, np.arange(n), np.tril(np.ones((n, n), bool)))
        for t in range(len(prompt), n):
            total -= wt * lp[t - 1, x[t]]
    return total


def build_tree(seqs):
    tokens, parent, depth, child = [], [], [], [{}]
    terms = []
    for prompt, comp, wt in seqs:
        node = 0  # 0 is the virtual root
        for t, tok in enumerate(prompt + comp):
            nxt = child[node].get(tok)
            if nxt is None:
                tokens.append(tok)
                parent.append(node)
                depth.append(t)
                child.append({})
                nxt = len(tokens)
                child[node][tok] = nxt
            if t >= len(prompt):
                terms.append((node, tok, wt))  # predicted from the parent node
            node = nxt
    n = len(tokens)
    mask = np.zeros((n, n), bool)
    for i in range(n):
        j = i + 1
        while j:
            mask[i, j - 1] = True
            j = parent[j - 1]
    return np.asarray(tokens), np.asarray(depth), mask, terms


def loss_tree(par, seqs):
    tokens, depth, mask, terms = build_tree(seqs)
    lp, _ = forward(par, tokens, depth, mask)
    return -sum(wt * lp[node - 1, tok] for node, tok, wt in terms), len(tokens)


SEQS = [([1, 2, 3, 4], [5, 6], 1.0), ([1, 2, 3, 4], [5, 2, 0], 0.5), ([1, 2, 3, 4], [6], 2.0),
        ([1, 2, 3, 4, 5, 6, 1], [3, 3], 1.5), ([1, 2, 0, 4], [1, 5], 0.7), ([1, 2, 0, 4, 1, 5, 2], [6, 0], 1.0)]
total_tokens = sum(len(p_) + len(c_) for p_, c_, _ in SEQS)
worst = 0.0
for seed in range(3):
    par = init(seed)
    a = loss_separate(par, SEQS)
    b, nodes = loss_tree(par, SEQS)
    worst = max(worst, abs(a - b))
    r = np.random.default_rng(100 + seed)
    for _ in range(3):
        direction = {k: r.normal(size=v.shape) for k, v in par.items()}
        eps = 1e-5
        plus = {k: par[k] + eps * direction[k] for k in par}
        minus = {k: par[k] - eps * direction[k] for k in par}
        ga = (loss_separate(plus, SEQS) - loss_separate(minus, SEQS)) / (2 * eps)
        gb = (loss_tree(plus, SEQS)[0] - loss_tree(minus, SEQS)[0]) / (2 * eps)
        worst = max(worst, abs(ga - gb))
print(f"   tokens replayed one sequence at a time {total_tokens}; nodes of the prefix tree {nodes}; largest difference in loss or directional derivative {worst:.1e}")
check("prefix-tree replay equals sequence-by-sequence replay (loss and directional derivatives)", worst < 1e-7)

# --------------------------------------------------------------------------------------------------------------
print("S24  adapter applied on generated positions only: prompt keys and values do not depend on the adapter (toy)")
prompt, comp = [1, 2, 3, 4, 5, 0, 2], [6, 1, 3]
x = np.asarray(prompt + comp)
n = len(x)
mask = np.tril(np.ones((n, n), bool))
gen = np.arange(n) >= len(prompt)
pro = ~gen
par = init(7)
r = np.random.default_rng(8)


def delta(scale=0.3):
    return r.normal(size=(2, d, d)) * scale, r.normal(size=(2, d, d)) * scale


def loss_two(dq_g, dv_g, dq_p, dv_p):
    lp, st = forward(par, x, np.arange(n), mask, gate=gen, dq=dq_g, dv=dv_g, gate_prompt=pro, dq_p=dq_p, dv_p=dv_p)
    return -sum(lp[t - 1, x[t]] for t in range(len(prompt), n)), st


zq, zv = np.zeros((2, d, d)), np.zeros((2, d, d))
d1, d2 = delta(), delta()
_, s1 = loss_two(*d1, zq, zv)
_, s2 = loss_two(*d2, zq, zv)
gated_diff = max(np.abs(a_[0][pro] - b_[0][pro]).max() + np.abs(a_[1][pro] - b_[1][pro]).max() for a_, b_ in zip(s1, s2))
_, u1 = loss_two(*d1, *d1)
_, u2 = loss_two(*d2, *d2)
plain_diff = max(np.abs(a_[0][pro] - b_[0][pro]).max() + np.abs(a_[1][pro] - b_[1][pro]).max() for a_, b_ in zip(u1, u2))
print(f"   change of prompt keys/values between two adapters: gated {gated_diff:.1e}, ordinary adapter {plain_diff:.2f}")
check("gated adapter: prompt keys and values are identical for any adapter value", gated_diff == 0.0)
check("ordinary adapter: prompt keys and values change with the adapter", plain_diff > 1e-3)
cosines = []
for trial in range(5):
    dq0, dv0 = delta(0.2)
    full, cut = [], []
    eps = 1e-5
    for which in (0, 1):
        for idx in np.ndindex(2, d, d):
            e = np.zeros((2, d, d))
            e[idx] = eps
            eq, ev = (e, zq) if which == 0 else (zq, e)
            f_full = (loss_two(dq0 + eq, dv0 + ev, dq0 + eq, dv0 + ev)[0] - loss_two(dq0 - eq, dv0 - ev, dq0 - eq, dv0 - ev)[0]) / (2 * eps)
            f_cut = (loss_two(dq0 + eq, dv0 + ev, dq0, dv0)[0] - loss_two(dq0 - eq, dv0 - ev, dq0, dv0)[0]) / (2 * eps)
            full.append(f_full)
            cut.append(f_cut)
    full, cut = np.asarray(full), np.asarray(cut)
    cosines.append(float(full @ cut / np.linalg.norm(full) / np.linalg.norm(cut)))
print("   toy only, not a result: cosine between the exact gradient and the gradient with the prompt path cut, 5 random adapters: "
      + ", ".join(f"{c:.2f}" for c in cosines))
check("cutting the prompt path of an ordinary adapter changes the gradient (it is a different estimator)", min(abs(1 - c) for c in cosines) > 1e-4)

# --------------------------------------------------------------------------------------------------------------
print("S25  what goes first in the prompt: new nodes a later wave adds to an ideal prefix tree (no cache blocks)")


def count_new(order, K, share, board_old, board_new, instr):
    def prompt_of(reader, board, tag):
        q = [("q", i) for i in range(5)]
        s = [("s", reader, i) for i in range(share)]
        b = [("b", i) for i in range(board)]
        ins = [("i", tag, reader, i) for i in range(instr)]
        return q + (s + b if order == "share-first" else b + s) + ins
    seen = set()
    for reader in range(K):
        pr = prompt_of(reader, board_old, "old")
        for t in range(1, len(pr) + 1):
            seen.add(tuple(pr[:t]))
    new = set()
    for reader in range(K):
        pr = prompt_of(reader, board_old + board_new, "new")
        for t in range(1, len(pr) + 1):
            if tuple(pr[:t]) not in seen:
                new.add(tuple(pr[:t]))
    return len(new)


for K, share, dB, instr in ((16, 20, 6, 3), (16, 20, 30, 3), (4, 50, 6, 3), (32, 10, 12, 3)):
    a = count_new("share-first", K, share, 10, dB, instr)
    b = count_new("board-first", K, share, 10, dB, instr)
    check(f"K={K}, share {share}, new board tokens {dB}: share-first {a} = K(dB+I) = {K * (dB + instr)}; board-first {b} = dB + K(share+I) = {dB + K * (share + instr)}",
          a == K * (dB + instr) and b == dB + K * (share + instr))
    check(f"      share-first is cheaper exactly when (K-1) dB < K share: {(K - 1) * dB} vs {K * share}", (a < b) == ((K - 1) * dB < K * share))

# --------------------------------------------------------------------------------------------------------------
print("S26  one update on one GPU: arithmetic from the measured constants (not a measurement)")
swap = 55.6 + 77.0
gen = 265.5
replay_rate = 967.2 / 1584474
variants = {"padded replay as run": 1584474 * replay_rate,
            "prefix-tree replay": 452000 * replay_rate,
            "prefix tree, backward on completions only": 373257 * 0.0001402 + 78743 * replay_rate}
for name, rep in variants.items():
    total = swap + gen + rep
    print(f"   {name:<44} replay {rep:6.0f} s, sum of the parts {total:6.0f} s, updates per GPU-hour {3600 / total:.1f}, share of time in replay {rep / total:.2f},"
          f" share saved by reusing the batch for one more step {(swap + gen) / total:.2f}")
check("as run, the replay is the largest part of an update", variants["padded replay as run"] / (swap + gen + variants["padded replay as run"]) > 0.5)

# --------------------------------------------------------------------------------------------------------------
print("S27  two identities for an output the team did not use (two outputs, the team reads only the first)")
pi2 = np.array([0.3, 0.7])  # action 1 is right
grad2 = np.eye(2) - pi2
m_out = np.zeros(2)
v_out = 0.0
m_role = np.zeros(2)
for a1 in (0, 1):
    for a2 in (0, 1):
        pr = pi2[a1] * pi2[a2]
        Y = float(a1 == 1)
        g_out = (Y - pi2[1]) * grad2[a2]
        m_out += pr * g_out
        v_out += pr * float(g_out @ g_out)
        m_role += pr * float(a2 == 1) * grad2[a2]
check("outcome credit on the unused output has mean zero and positive variance", np.abs(m_out).max() < 1e-12 and v_out > 1e-3)
check("the indicator 'right for its role' on the unused output has mean equal to the gradient of that output's success rate", np.abs(m_role - pi2[1] * grad2[1]).max() < 1e-12)

# --------------------------------------------------------------------------------------------------------------
print("S28  expected update of the outcome-based rules on one task, by enumeration over G rollouts of a 3-action policy")


def lbinom(G, k, p):
    return math.exp(math.lgamma(G + 1) - math.lgamma(k + 1) - math.lgamma(G - k + 1) + k * math.log(p) + (G - k) * math.log(1 - p))


def closed(G, p):
    return {"mean baseline": (G - 1) / G,
            "leave-one-out": 1.0,
            "std-normalised": sum(lbinom(G, k, p) * math.sqrt(k * (G - k)) for k in range(1, G)) / (G * p * (1 - p)),
            "success-normalised": (1 - (1 - p) ** G) / p,
            "success only (SFT)": 1.0}


def weights(ys, G):
    k = sum(ys)
    mean = k / G
    out = {"mean baseline": [y - mean for y in ys],
           "leave-one-out": [y - (k - y) / (G - 1) for y in ys],
           "success only (SFT)": list(ys),
           "success-normalised": [G * y / k if k else 0.0 for y in ys]}
    sd = math.sqrt(mean * (1 - mean))
    out["std-normalised"] = [(y - mean) / sd if sd > 0 else 0.0 for y in ys]
    return out


theta = np.array([0.2, -0.4, 0.9])
pi = softmax(theta)
score = np.eye(3) - pi
p = pi[0]
grad_J = p * score[0]
for G in (2, 3, 4, 5):
    acc = {k: np.zeros(3) for k in closed(G, p)}
    for acts in itertools.product(range(3), repeat=G):
        pr = float(np.prod([pi[a] for a in acts]))
        ys = [float(a == 0) for a in acts]
        for name, u in weights(ys, G).items():
            acc[name] += pr * sum(u[i] * score[acts[i]] for i in range(G)) / G
    target = closed(G, p)
    worst = max(np.abs(acc[name] - target[name] * grad_J).max() for name in acc)
    check(f"G={G}, p={p:.3f}: all five rules give w(p) * grad J with the closed-form w (largest error {worst:.1e})", worst < 1e-12)
print("   closed-form weights w(p):")
print("   p      G   mean baseline   std-normalised   1/sqrt(p(1-p))   success-normalised   1/p")
for p_ in (0.05, 0.2, 0.5):
    for G in (4, 8, 64):
        o = closed(G, p_)
        print(f"   {p_:<5} {G:>3}   {o['mean baseline']:.4f}          {o['std-normalised']:.4f}           {1 / math.sqrt(p_ * (1 - p_)):.4f}           "
              f"{o['success-normalised']:.4f}               {1 / p_:.1f}")
check("std-normalised weight tends to 1/sqrt(p(1-p)) for large groups", abs(closed(4096, 0.2)["std-normalised"] - 1 / math.sqrt(0.16)) < 2e-3)
al, be = 0.214, 0.669
for G in (2, 4, 8, 16):
    tied = math.exp(math.lgamma(al + G) + math.lgamma(al + be) - math.lgamma(al) - math.lgamma(al + be + G)) + \
           math.exp(math.lgamma(be + G) + math.lgamma(al + be) - math.lgamma(be) - math.lgamma(al + be + G))
    print(f"   G={G:<2}: groups with all outcomes equal (fitted Beta({al}, {be}) of S2) {tied:.3f}")

print()
bad = [n_ for n_, ok in OK if not ok]
print(f"{len(OK) - len(bad)} of {len(OK)} checks passed" + ("" if not bad else "; FAILED: " + "; ".join(bad)))
