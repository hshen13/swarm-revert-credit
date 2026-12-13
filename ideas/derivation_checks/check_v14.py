# -*- coding: utf-8 -*-
"""Numerical checks for the speed chapter of the derivation (v12).  Sections continue check_v13.py.

Exact enumeration of small Markov chains; the time tables are arithmetic on measured constants, not measurements.
Run: python check_v14.py
"""
import itertools

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print(f"   [{'pass' if cond else 'FAIL'}] {name}")


# --------------------------------------------------------------------------------------------------------------
print("S33  how many waves a relay needs")


def single_attempt(beta, q):
    """Each hop is posted blind in wave 1 with prob beta[h]; otherwise it gets one guided attempt (prob q[h]) in the wave
    after its predecessor is posted.  Returns {wave at which the last hop is posted: probability} (missing mass = never)."""
    H = len(beta)
    dist = {}
    for blind in itertools.product((0, 1), repeat=H):
        for guided in itertools.product((0, 1), repeat=H):
            pr = 1.0
            for h in range(H):
                pr *= beta[h] if blind[h] else 1 - beta[h]
                pr *= q[h] if guided[h] else 1 - q[h]
            wave = [None] * H
            for h in range(H):
                if blind[h]:
                    wave[h] = 1
                elif h > 0 and wave[h - 1] is not None and guided[h]:
                    wave[h] = wave[h - 1] + 1
            if wave[-1] is not None:
                dist[wave[-1]] = dist.get(wave[-1], 0.0) + pr
    return dist


def closed(beta, q):
    H = len(beta)
    out = {1: beta[-1]}
    for j in range(1, H):
        pr = beta[H - 1 - j]
        for i in range(H - j, H):
            pr *= (1 - beta[i]) * q[i]
        out[1 + j] = pr
    return out


for beta, q in (((0.38, 0.30), (0.5, 0.5)), ((0.38, 0.24, 0.30), (0.8, 0.8, 0.8)), ((0.2, 0.42, 0.42, 0.40), (0.6, 0.7, 0.5, 0.9))):
    a, b = single_attempt(beta, q), closed(beta, q)
    err = max(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
    check(f"blind rates {beta}: P(last hop posted in wave 1+j) = beta_(H-j) * prod (1-beta_i) q_i  (largest error {err:.1e})", err < 1e-12)


def relay_run(beta, q, max_waves=4):
    """Chain with retries: every wave after the first, each unposted hop whose predecessor is posted succeeds with prob q[h].
    The run stops when the last hop is posted, when a wave adds no card, or after max_waves.  Exact over the Markov chain.
    Returns (P(last hop posted), expected reader waves, P(run ends after wave 1))."""
    H = len(beta)
    states = {}
    for blind in itertools.product((0, 1), repeat=H):
        pr = 1.0
        for h in range(H):
            pr *= beta[h] if blind[h] else 1 - beta[h]
        states[blind] = states.get(blind, 0.0) + pr
    done, waves, first = 0.0, 0.0, 0.0
    live = {}
    for s, pr in states.items():
        if s[-1]:
            done += pr
            waves += pr * 1
            first += pr
        else:
            live[s] = pr
    for w in range(2, max_waves + 1):
        nxt = {}
        for s, pr in live.items():
            can = [h for h in range(1, H) if not s[h] and s[h - 1]]
            if not can:  # the wave runs and adds nothing: the run stops after it
                waves += pr * w
                continue
            for outcome in itertools.product((0, 1), repeat=len(can)):
                p2 = pr
                t = list(s)
                for h, o in zip(can, outcome):
                    p2 *= q[h] if o else 1 - q[h]
                    t[h] = t[h] or o
                t = tuple(t)
                if t[-1]:
                    done += p2
                    waves += p2 * w
                elif t == s or w == max_waves:
                    waves += p2 * w
                else:
                    nxt[t] = nxt.get(t, 0.0) + p2
        live = nxt
    return done, waves, first


print("   blind first-wave rates measured at width 16 (A2); the guided rate q is not measured, two values are tried")
ROWS = []
for model, b2, b3 in (("Qwen3.5-9B", (0.38, 0.30), (0.38, 0.24, 0.30)), ("Gemma-4-12B", (0.20, 0.40), (0.20, 0.42, 0.40))):
    for name, beta in (("2 hops", b2), ("3 hops", b3)):
        for qv in (0.5, 0.8):
            done, waves, first = relay_run(beta, (qv,) * len(beta))
            ROWS.append((model, name, qv, done, waves))
            print(f"        {model:<12} {name}: q = {qv}: last hop on the board {done:.3f} (blind only {beta[-1]:.2f}); reader waves per task {waves:.2f}; ends after wave 1 {first:.2f}")
d, w, f = relay_run((0.38, 0.30), (0.0, 0.0))
check("with q = 0 the relay reduces to blind writing: P = beta_H, and every unfinished run stops after one empty wave", abs(d - 0.30) < 1e-12 and abs(w - (0.30 * 1 + 0.70 * 2)) < 1e-12)

# --------------------------------------------------------------------------------------------------------------
print("S34  answerer submitted together with the next wave, or alone first")
# measured (A30): answerer call that answered inside a reader batch / call made alone after the last wave / P(answers) at wave 2
for model, t_alone, t_batch, a2 in (("Qwen3.5-9B", 0.314, 0.802, 26 / 50), ("Gemma-4-12B", 0.466, 0.713, 24 / 50)):
    thr = t_alone / t_batch
    ok = True
    for i in range(1001):
        a = i / 1000
        ok &= ((a * t_batch) < t_alone) == (a < thr) or abs(a - thr) < 1e-9
    check(f"{model}: together is faster iff P(answers) < {thr:.2f}; measured at wave 2: {a2:.2f} -> {'together' if a2 < thr else 'alone'},"
          f" expected difference {abs(a2 * t_batch - t_alone):.3f} s per decision", ok)

# --------------------------------------------------------------------------------------------------------------
print("S35  time of a task: arithmetic on measured constants (A30, A22b); the 'lean' rows are not measurements")
CONST = {
    "Qwen3.5-9B": dict(W=0.01091, w=0.000882, first1=0.467, tok1=4685, first2=0.548, tok2=6246, wave1=1.503, later=1.637, ans=0.675, ans_dec=0.066,
                       one_mean=8.217, one_median=4.818, now_mean=4.428, now_median=2.934),
    "Gemma-4-12B": dict(W=0.01907, w=0.000769, first1=0.346, tok1=4567, first2=0.308, tok2=1993, wave1=1.567, later=1.172, ans=0.703, ans_dec=0.321,
                        one_mean=9.463, one_median=5.785, now_mean=4.023, now_median=3.504),
}
CARD, NONE, POSTED, K, NEW_CARDS = 8, 2, 3, 16, 3
LEAN = {}
for model, c in CONST.items():
    floor_now = c["wave1"] + c["ans"]
    print(f"   {model}: now, a task that ends right after wave 1 takes {floor_now:.2f} s -> at most {c['one_mean'] / floor_now:.1f}x (mean) / {c['one_median'] / floor_now:.1f}x (median) of one agent;"
          f" each further wave adds {c['later']:.2f} s")
    slope = (c["first2"] - c["first1"]) / (c["tok2"] - c["tok1"])
    fixed = c["first1"] - slope * c["tok1"]
    print(f"        time before the first token against prompt tokens not served from cache, line through the two measured points: {fixed:.3f} s + {1000 * slope:.4f} ms per token")
    dec = c["W"] * CARD + c["w"] * (POSTED * CARD + (K - POSTED) * NONE)
    later_first = fixed + slope * K * NEW_CARDS * CARD
    ans = later_first + c["ans_dec"]
    lean1 = c["first1"] + dec
    lean_more = later_first + dec
    LEAN[model] = (lean1, lean_more, ans)
    print(f"        lean wave (cards of {CARD} tokens, later waves prefill only new cards, answerer in the batch): decoding {dec:.3f} s, later wave before first token {later_first:.3f} s,"
          f" final answerer call {ans:.3f} s")
    for waves in (1, 2, 3, 4):
        t = lean1 + (waves - 1) * lean_more + ans
        print(f"        lean, {waves} reader wave(s): {t:.2f} s -> {c['one_mean'] / t:.1f}x (mean), {c['one_median'] / t:.1f}x (median)")
    print(f"        5x needs a task time of {c['one_mean'] / 5:.2f} s (mean) or {c['one_median'] / 5:.2f} s (median); now {c['now_mean']:.2f} / {c['now_median']:.2f}")
check("with today's wave cost even a one-wave task is slower than one fifth of one agent's median time (both models)",
      all(c["wave1"] + c["ans"] > c["one_median"] / 5 for c in CONST.values()))
for model, name, qv, done, waves in ROWS:
    lean1, lean_more, ans = LEAN[model]
    c = CONST[model]
    t = lean1 + (waves - 1) * lean_more + ans
    print(f"   {model:<12} {name}, q = {qv}: {waves:.2f} reader waves -> lean {t:.2f} s = {c['one_mean'] / t:.1f}x (mean), {c['one_median'] / t:.1f}x (median)")
runs = {"Qwen3.5-9B": (26, 4, 1, 19), "Gemma-4-12B": (24, 4, 0, 22)}
for model, (e2, e3, e4, e5) in runs.items():
    c = CONST[model]
    times = [c["wave1"] + c["ans"], c["wave1"] + c["later"] + c["ans"], c["wave1"] + 2 * c["later"] + c["ans"], c["wave1"] + 3 * c["later"] + c["ans"]]
    tot = e2 * times[0] + e3 * times[1] + e4 * times[2] + e5 * times[3]
    print(f"   {model}: runs ending at the answerer call of wave 2/3/4/5: {e2}/{e3}/{e4}/{e5}; modelled mean {tot / 50:.2f} s (measured {c['now_mean']:.2f}); "
          f"share of the time in runs that go to the end {e5 * times[3] / tot:.2f}")

print()
bad = [n_ for n_, ok in OK if not ok]
print(f"{len(OK) - len(bad)} of {len(OK)} checks passed" + ("" if not bad else "; FAILED: " + "; ".join(bad)))
