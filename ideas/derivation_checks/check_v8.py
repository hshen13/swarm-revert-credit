# -*- coding: utf-8 -*-
"""Checks for DERIVATION_v8 (waves with a board; time as a shared step).

Inputs marked MEASURED come from SMOKE_V2_REPORT.md / WIDTH_REPORT.md / PILOT_REPORT.md
(Qwen3.5-9B) and from the read-only analysis of the saved smoke_v2 rollouts.
Everything printed under "model" is a prediction of the formulas, not a result.
"""
import itertools
import math

# ---------------------------------------------------------------- MEASURED constants
W = 0.01048            # seconds per decode step, engine floor (WIDTH_REPORT)
KAPPA = 3.323e-7       # seconds per decode step per token of live context in the batch
PREFILL = 0.167 / 2000  # seconds per prompt token read


def wall_time(waves, cached=0.0):
    """waves: list of waves; a wave is a list of (context_tokens, written_tokens).
    Every decode step costs W + KAPPA * (live context of all sequences still writing).
    Reading the context costs PREFILL per token (a share `cached` of it is free)."""
    total = 0.0
    for wave in waves:
        total += (1 - cached) * PREFILL * sum(c for c, _ in wave)
        longest = max(n for _, n in wave)
        for t in range(1, longest + 1):
            live = sum(c + t for c, n in wave if n >= t)
            total += W + KAPPA * live
    return total


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------- 1. the step is shared
section("1. One decode step is shared by everyone (model, measured constants)")
print("tokens per second, 16 sequences vs 1, as a function of private context per sequence")
for ctx in (500, 1000, 2000, 4000, 8000, 16000):
    one = 1 / (W + KAPPA * ctx)
    many = 16 / (W + KAPPA * 16 * ctx)
    print(f"  context {ctx:>6}: one {one:6.1f} tok/s, sixteen {many:7.1f} tok/s, ratio {many / one:5.2f}")
print("the ratio falls from 16 towards 1 as the private contexts grow: width is paid for in context")
print(f"context budget at which the context term equals the floor: W/kappa = {W / KAPPA:,.0f} tokens in the whole batch")

# ---------------------------------------------------------------- 2. T1, what was run and what is proposed
section("2. Multi-hop QA (T1): time of the structures (model) against measured seconds")
SHARE = 963     # MEASURED prompt tokens per part attempt
FULL = 2577     # MEASURED prompt tokens of the one-agent reference
one_fast = wall_time([[(FULL, 11)]])
one_ref = wall_time([[(FULL, 498)]])
one_long = wall_time([[(FULL, 3926)]])
print(f"one agent, no thinking (11 tokens):   {one_fast:6.2f} s   accuracy 39.5% (pilot, 200 items)")
print(f"one agent, reference (498 tokens):    {one_ref:6.2f} s   accuracy 44-46% (smoke v2, 50 items)")
print(f"one agent, long thinking (3926 tok):  {one_long:6.2f} s   accuracy 62.0% (pilot, 200 items)")

v2 = wall_time([[(SHARE, 128)] * 16, [(SHARE, 128)] * 16], cached=0.6)
v2_check = 2 * 16 * 2 * (SHARE + 100) * PREFILL * 0.32      # two questions per attempt, 32% not cached
v2_total = v2 + v2_check + wall_time([[(640, 32)]])
print(f"smoke v2 structure (2 blind rounds x 16, probe checks, merge): model {v2_total:5.2f} s; MEASURED 6.79 s")

for width, label in ((4, "one attempt per share"), (16, "four attempts per share")):
    for waves in (2, 3):
        cap = 96
        seqs = []
        for w in range(waves):
            board = 4 * 40 * w              # cards already on the board
            seqs.append([(SHARE + board, cap)] * width)
        t = wall_time(seqs, cached=0.5) + wall_time([[(300 + 4 * 40 * waves, 16)]])
        print(f"waves with board, {label}, {waves} waves, cap {cap}: {t:5.2f} s  "
              f"-> x{one_ref / t:4.1f} vs reference, x{one_long / t:4.1f} vs long thinking")

# ---------------------------------------------------------------- 3. T1 accuracy: series system, measured factors
section("3. T1 accuracy as a series system (MEASURED factors, smoke v2, 16 slots)")
HOPS = {2: 37, 3: 10, 4: 3}     # MEASURED: shares holding a hop per task
for base, first, middle, last, merge_ok, observed in (
        ("Qwen3.5-9B", 0.680, 0.381, 0.556, 5 / 19, 0.22),
        ("Gemma-4-12B", 0.860, 0.571, 0.711, 16 / 27, 0.36)):
    total = sum(HOPS.values())
    all_right = sum(n * first * last * middle ** (h - 2) for h, n in HOPS.items()) / total
    print(f"{base}: kept card right by hop position: first {first:.2f}, middle {middle:.2f}, last {last:.2f}")
    print(f"   product model: all hop cards right in {all_right:.2f} of tasks "
          f"(observed {19 / 50 if base.startswith('Q') else 27 / 50:.2f})")
    print(f"   merge right given all cards right {merge_ok:.2f}; observed EM {observed:.2f}")
    for lift, merge in ((first, merge_ok), (first, 0.90), (0.90, 0.90)):
        j = sum(n * lift ** h for h, n in HOPS.items()) / total * merge
        print(f"   if every hop reaches {lift:.2f} and the merge {merge:.2f}: EM {j:.2f}")

# ---------------------------------------------------------------- 4. same-prompt samples do not double accuracy
section("4. MEASURED: samples of the same prompt (Qwen, MuSiQue, WIDTH_REPORT)")
any_at = {1: 40.8, 4: 50.2, 16: 58.4, 64: 67.1}
vote_at = {1: 40.8, 4: 42.7, 16: 44.5, 64: 45.3}
for k in any_at:
    print(f"  k={k:>2}: any correct {any_at[k]:.1f}% (x{any_at[k] / any_at[1]:.2f}), vote {vote_at[k]:.1f}% (x{vote_at[k] / vote_at[1]:.2f})")
print("even a perfect selector over 64 samples gives x1.64; doubling needs new information, not more samples")

# ---------------------------------------------------------------- 5. what 5x needs
section("5. What a five-fold speed-up needs (model): work / span / g")
print("one agent writes N tokens; the swarm writes D waves of at most d tokens; speed-up = N*tau1 / (D*d*tauB + reading)")
for name, N, ctx in (("T1 reference", 498, FULL), ("T1 long thinking", 3926, FULL), ("math, one agent", 7016, 450),
                     ("code, one agent", 4360, 1100)):
    t1 = wall_time([[(ctx, N)]])
    for B, share_ctx in ((16, max(300, ctx // 4)),):
        best = None
        for D in (1, 2, 3, 4):
            # largest per-wave cap d that still gives 5x
            d = 0
            for cand in range(16, 4097, 16):
                t = wall_time([[(share_ctx + 160 * w, cand)] * B for w in range(D)], cached=0.5)
                if t1 / t >= 5:
                    d = cand
            best = (D, d) if best is None else best
            print(f"  {name:<18} N={N:>5}: with {D} wave(s) of 16 sequences, 5x needs every sequence <= {d:>4} tokens"
                  f" (span {D * d:>5} tokens, {100 * D * d / N:4.0f}% of N)")

# ---------------------------------------------------------------- 6. time credit: exact difference reward
section("6. Time credit of one sequence under the shared step (exact enumeration)")


def wave_time(lengths, ctx):
    longest = max(lengths)
    total = 0.0
    for t in range(1, longest + 1):
        total += W + KAPPA * sum(c + t for c, n in zip(ctx, lengths) if n >= t)
    return total


def closed_form(i, lengths, ctx):
    own = KAPPA * sum(ctx[i] + t for t in range(1, lengths[i] + 1))
    others = max((n for j, n in enumerate(lengths) if j != i), default=0)
    return own + W * max(0, lengths[i] - others)


worst = 0.0
for lengths in itertools.product((1, 5, 40, 300), repeat=3):
    ctx = (800, 2500, 12000)
    for i in range(3):
        without = [n for j, n in enumerate(lengths) if j != i]
        ctx_wo = [c for j, c in enumerate(ctx) if j != i]
        diff = wave_time(lengths, ctx) - wave_time(without, ctx_wo)
        worst = max(worst, abs(diff - closed_form(i, lengths, ctx)))
print(f"T - T(without i) = kappa * sum_t (c_i + t)  +  W * (len_i - longest other)^+ ; max abs error {worst:.2e} s")

# policy gradient of E[T] with respect to one sequence's length distribution
LENS = (20, 80, 320)
CTX = (900, 900, 6000)


def probs(theta):
    z = [math.exp(x) for x in theta]
    s = sum(z)
    return [x / s for x in z]


thetas = [(0.3, 0.0, -0.4), (-0.2, 0.5, 0.1), (0.0, 0.2, -0.1)]
P = [probs(t) for t in thetas]


def expect(fn):
    out = 0.0
    for idx in itertools.product(range(3), repeat=3):
        p = P[0][idx[0]] * P[1][idx[1]] * P[2][idx[2]]
        out += p * fn(idx)
    return out


for i in range(3):
    # exact gradient wrt theta_i (three logits), and two estimators' means and second moments
    exact, est_t, est_d, var_t, var_d = [], [], [], 0.0, 0.0
    for a in range(3):
        def score(idx, a=a, i=i):
            return (1.0 if idx[i] == a else 0.0) - P[i][a]

        def T(idx):
            return wave_time([LENS[j] for j in idx], CTX)

        def D(idx, i=i):
            return closed_form(i, [LENS[j] for j in idx], CTX)

        eps = 1e-6
        saved = thetas[i]
        up = list(saved)
        up[a] += eps
        P[i] = probs(up)
        plus = expect(T)
        dn = list(saved)
        dn[a] -= eps
        P[i] = probs(dn)
        minus = expect(T)
        P[i] = probs(saved)
        exact.append((plus - minus) / (2 * eps))
        est_t.append(expect(lambda idx: T(idx) * score(idx)))
        est_d.append(expect(lambda idx: D(idx) * score(idx)))
        var_t += expect(lambda idx: (T(idx) * score(idx)) ** 2) - est_t[-1] ** 2
        var_d += expect(lambda idx: (D(idx) * score(idx)) ** 2) - est_d[-1] ** 2
    bias = max(abs(x - y) for x, y in zip(exact, est_d))
    bias_t = max(abs(x - y) for x, y in zip(exact, est_t))
    print(f"  sequence {i}: bias of the difference credit {bias:.1e}, of the whole time {bias_t:.1e}; "
          f"variance ratio (difference / whole time) {var_d / var_t:.3f}")

# ---------------------------------------------------------------- 7. success credit for AND-of-OR plans
section("7. Success credit when a plan mixes required parts and alternatives (exact enumeration)")
# structure: (a OR b) AND c ; each part right with prob p_k(theta_k); rubric score s_k in {hi, lo} given right/wrong
STRUCT = lambda x: (1 - (1 - x[0]) * (1 - x[1])) * x[2]   # multilinear
RUBRICS = {"sharp": (0.95, 0.05), "vague": (0.8, 0.25), "fooled": (0.3, 0.7)}
PR = (0.35, 0.5, 0.7)
MERGE = 0.9
for name, (pass_right, pass_wrong) in RUBRICS.items():
    hi, lo = 0.9, 0.2      # two score levels the rubric can output
    sbar = [p * (pass_right * hi + (1 - pass_right) * lo) + (1 - p) * (pass_wrong * hi + (1 - pass_wrong) * lo) for p in PR]
    imp = []
    for k in range(3):
        up = list(sbar); up[k] = 1.0
        dn = list(sbar); dn[k] = 0.0
        imp.append(MERGE * (STRUCT(up) - STRUCT(dn)))
    out = []
    ybar = MERGE * STRUCT(PR)          # mean team outcome (parts independent, structure multilinear)
    for k in range(3):
        g_exact = g_est = m2_est = m2_team = 0.0
        for right in itertools.product((0, 1), repeat=3):
            for passed in itertools.product((0, 1), repeat=3):
                p = 1.0
                for j in range(3):
                    p *= PR[j] if right[j] else 1 - PR[j]
                    q = pass_right if right[j] else pass_wrong
                    p *= q if passed[j] else 1 - q
                s = [hi if x else lo for x in passed]
                ey = MERGE * STRUCT(right)                      # E[Y | parts]
                score = (1 - PR[k]) if right[k] else -PR[k]     # d log P(right_k) / d logit
                adv_mean = (ey - MERGE * STRUCT(s)) + imp[k] * (s[k] - sbar[k])
                g_exact += p * ey * score
                g_est += p * adv_mean * score
                for y, py in ((1, ey), (0, 1 - ey)):
                    a = (y - MERGE * STRUCT(s)) + imp[k] * (s[k] - sbar[k])
                    m2_est += p * py * (a * score) ** 2
                    m2_team += p * py * ((y - ybar) * score) ** 2
        out.append((abs(g_exact - g_est), (m2_est - g_est ** 2) / (m2_team - g_exact ** 2)))
    print(f"  rubric {name:<6}: bias " + ", ".join(f"{b:.1e}" for b, _ in out)
          + " ; variance vs (team outcome - its mean) " + ", ".join(f"{v:.2f}" for _, v in out))
