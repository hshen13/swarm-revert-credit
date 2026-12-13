# -*- coding: utf-8 -*-
"""Checks for DERIVATION_v7, part 2: credit with several attempts per part, and the speed ladder.

Exact enumeration on a toy (four output types) and arithmetic on the engine time model with example constants.
Not model results.
Run:  python -I check_v7b.py
"""
import itertools
import math

import numpy as np

A = 4


def softmax(th):
    e = np.exp(th - np.max(th))
    return e / e.sum()


# ------------------------------------------------------------------ credit with selection inside each part
def process_stats(K, n, pi, tau, s, critic=None):
    """K parts, n attempts per part, the attempt with the highest rubric score is kept (ties: lower index);
    Y = product over parts of the truth of the kept attempt.
    Returns J and, for several advantage rules, the exact mean and total variance of sum_i A_i psi_i."""
    if critic is None:
        critic = s
    slots = K * n
    tup = np.array(list(itertools.product(range(A), repeat=slots)), dtype=int)
    Pa = np.prod(pi[tup], axis=1)
    sc = s[tup].reshape(-1, K, n)
    cr = critic[tup].reshape(-1, K, n)
    ta = tau[tup].reshape(-1, K, n)
    order = np.argsort(-sc, axis=2, kind="stable")           # stable: ties go to the lower index
    first, second = order[:, :, 0], order[:, :, 1]
    idx = np.arange(len(tup))[:, None], np.arange(K)[None, :]
    t_sel = ta[idx[0], idx[1], first]
    c_sel = cr[idx[0], idx[1], first]
    c_run = cr[idx[0], idx[1], second]
    T = np.prod(t_sel, axis=1)                                # P(Y = 1 | attempts)
    C = np.prod(c_sel, axis=1)                                # critic's prediction for the kept set
    C_minus = C[:, None] / c_sel                              # product over the other parts
    J = float(Pa @ T)
    onehot = np.eye(A)[tup].reshape(-1, K, n, A)
    psi = onehot - pi[None, None, None, :]
    sel = np.zeros((len(tup), K, n), dtype=bool)
    sel[idx[0], idx[1], first] = True
    # baseline for attempt (k, i): critic's prediction for the swarm without that attempt
    base = np.where(sel, (C_minus * c_run)[:, :, None], C[:, None, None])

    def stat(w1, w0):
        e1 = np.einsum("nki,nkia->na", w1, psi)
        e0 = np.einsum("nki,nkia->na", w0, psi)
        mean = (Pa * T) @ e1 + (Pa * (1 - T)) @ e0
        second_m = (Pa * T) @ np.sum(e1 ** 2, axis=1) + (Pa * (1 - T)) @ np.sum(e0 ** 2, axis=1)
        return mean, second_m - mean @ mean

    ones = np.ones((len(tup), K, n))
    out = {
        "team outcome": stat(ones * (1 - J), ones * (0 - J)),
        "outcome minus critic without me (all attempts)": stat(1 - base, 0 - base),
        "same, attempts that were not kept set to zero": stat(np.where(sel, 1 - base, 0.0), np.where(sel, 0 - base, 0.0)),
        "critic difference only (no outcome)": stat(np.where(sel, (C_minus * (c_sel - c_run))[:, :, None], 0.0),
                                                    np.where(sel, (C_minus * (c_sel - c_run))[:, :, None], 0.0)),
    }
    return J, out


def grad_fd(K, n, th, tau, s_fn, h=1e-5):
    g = np.zeros(A)
    for a in range(A):
        e = np.zeros(A)
        e[a] = h
        jp = process_stats(K, n, softmax(th + e), tau, s_fn(softmax(th)))[0]
        jm = process_stats(K, n, softmax(th - e), tau, s_fn(softmax(th)))[0]
        g[a] = (jp - jm) / (2 * h)
    return g


def check_credit():
    print("1. Credit when each part has n attempts and the rubric keeps one (exact; rubric held fixed while the policy moves)")
    th = np.log(np.array([0.35, 0.25, 0.25, 0.15]))
    pi = softmax(th)
    tau = np.array([1.0, 1.0, 0.0, 0.0])
    rubrics = {
        "exact": lambda p: np.array([0.98, 0.97, 0.03, 0.02]),
        "coarse (clear / unclear)": lambda p: np.array([0.7, 0.5, 0.5, 0.7]) + np.array([1e-3, 0, 0, 0]),
        "fooled by type 3": lambda p: np.array([0.8, 0.4, 0.1, 0.9]),
    }
    for (K, n) in ((2, 2), (3, 2)):
        print(f"  K = {K} parts, n = {n} attempts each")
        for name, s_fn in rubrics.items():
            s = s_fn(pi)
            J, res = process_stats(K, n, pi, tau, s)
            true = grad_fd(K, n, th, tau, s_fn)
            v_team = res["team outcome"][1]
            print(f"   rubric {name}: J = {J:.4f}")
            for est, (mean, var) in res.items():
                bias = np.linalg.norm(mean - true) / np.linalg.norm(true)
                print(f"     {est:52s} relative bias {bias:6.3f}   variance / team variance {var / v_team:7.4f}")


# ------------------------------------------------------------------ speed ladder
# Engine constants measured on the server (WIDTH_REPORT.md, qwen35_9b, vLLM plain batching, 2026-11-28):
# seconds per decode step = 0.01048 + 3.323e-7 * width * context tokens; prefill 0.167 s for 2000 tokens.
# Written as W/B, kappa/B with B = 1. Everything else in the ladder is the time model's prediction.
W, KAPPA, B = 0.01048, 3.323e-7, 1.0
PREFILL = 0.167 / 2000


def step(b, L_shared, L_private, shared_attention):
    if shared_attention:
        return (W + KAPPA * L_shared + b * KAPPA * L_private) / B
    return (W + b * KAPPA * (L_shared + L_private)) / B


def emax_geom(q, K):
    tot, j = 0.0, 0
    while True:
        term = 1 - (1 - (1 - q) ** j) ** K
        tot += term
        j += 1
        if term < 1e-12:
            return tot


def single_agent(K, Lx, U_part, U_ans):
    n_tok = K * U_part + U_ans
    t = PREFILL * Lx
    # context grows with the agent's own output
    t += sum((W + KAPPA * (Lx + u)) / B for u in range(0, n_tok, 50)) * 50
    return t, n_tok


def swarm(K, Lx, U_part, U_ans, U_plan=250, L_suffix=100, U_card=150, q=0.7, n=1,
          shared_attention=False, probe=False, kv_merge=False, lookup=False):
    t = PREFILL * Lx
    t += U_plan * step(1, Lx, U_plan / 2, False)
    Ls = Lx + U_plan
    q_part = 1 - (1 - q) ** n
    rounds = emax_geom(q_part, K)
    b = K * n
    t += PREFILL * b * L_suffix
    t_round = sum(step(b, Ls, L_suffix + u, shared_attention) for u in range(0, U_part, 50)) * 50
    t += t_round * rounds
    if probe:
        t += rounds * 4 * step(b, Ls, L_suffix + U_part, shared_attention)
    else:
        t += rounds * (PREFILL * b * (U_card + 100) + 40 * step(b, Ls, U_card + 100, shared_attention))
    if not kv_merge:
        t += PREFILL * K * U_card
    merge_steps = U_ans * (0.5 if lookup else 1.0)
    t += merge_steps * step(1, Ls + K * U_card, U_ans / 2, False)
    gen = U_plan + b * U_part * rounds + U_ans
    return t, gen, rounds


def check_speed():
    print("\n2. Speed ladder from the time model (example constants; 3K-token task, 600-token parts, 300-token answer)")
    Lx, U_part, U_ans = 3000, 600, 300
    ladder = [
        ("parts in parallel, judge calls, merge re-reads", dict()),
        ("+ shared-prefix attention", dict(shared_attention=True)),
        ("+ rubric read from a probe on the part's own states", dict(shared_attention=True, probe=True)),
        ("+ merge reuses the parts' states", dict(shared_attention=True, probe=True, kv_merge=True)),
        ("+ two attempts per part", dict(shared_attention=True, probe=True, kv_merge=True, n=2)),
        ("+ copy-lookup drafting in the merge", dict(shared_attention=True, probe=True, kv_merge=True, n=2, lookup=True)),
    ]
    for K in (4, 8, 16, 32):
        t1, n1 = single_agent(K, Lx, U_part, U_ans)
        print(f"  K = {K}: single agent {t1:6.1f} s for {n1} tokens ({n1 / t1:5.1f} tok/s)")
        for name, kw in ladder:
            t, gen, rounds = swarm(K, Lx, U_part, U_ans, **kw)
            print(f"    {name:52s} time {t:5.1f} s  x{t1 / t:5.2f} faster   {gen / t:7.1f} tok/s (x{(gen / t) / (n1 / t1):5.2f})"
                  f"   rounds {rounds:4.2f}")
    print("  serial share: with K parts of equal length the speed-up is K / (g (1 + r) + sigma);")
    for K in (8, 16, 32):
        for sigma in (0.05, 0.2, 0.5):
            print(f"    K = {K:2d}, g(1+r) = 1.3, sigma = {sigma:.2f}: x{K / (1.3 + sigma):5.2f}")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    check_credit()
    check_speed()
