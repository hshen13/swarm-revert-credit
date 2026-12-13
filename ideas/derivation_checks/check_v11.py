# -*- coding: utf-8 -*-
"""Numerical checks for DERIVATION_v9 (how to do RL for an agent swarm).

Every section verifies one statement of the derivation by exact enumeration, by a closed form against a
direct computation, or (S14 only) by a seeded simulation of a toy model.  Inputs marked MEASURED are copied
from server_analysis/*.out.txt (read-only measurements on saved rollouts); everything printed under
"model prediction" or "toy" is not an experimental result.
"""
import itertools
import math
import random

odds = lambda x: x / (1 - x)


def section(title):
    print("\n" + "=" * 100 + "\n" + title + "\n" + "=" * 100)


# ---------------------------------------------------------------------------------------------------------
section("S1  One-factor law J = a*s on the six saved cells (MEASURED inputs) and what outcome credit sees there")
cells = [("Qwen3.5-9B", 2, 4, 8, 4, 50), ("Qwen3.5-9B", 4, 0, 8, 0, 50), ("Qwen3.5-9B", 8, 7, 11, 5, 50),
         ("Qwen3.5-9B", 16, 11, 18, 11, 50), ("Gemma-4-12B", 4, 11, 17, 11, 50), ("Gemma-4-12B", 16, 12, 20, 12, 50)]
print("base           B   EM      a=last-hop on board   s=EM|on board   a*s     EM without last hop")
for base, B, em, on, em_on, n in cells:
    a, s = on / n, (em_on / on if on else float("nan"))
    print(f"{base:<13} {B:>2}   {em / n:.2f}    {a:.2f}                  {s:.2f}            {a * s:.3f}   {(em - em_on)}/{n - on}")
print("R2 between the outcome Y and 'the last-hop owner posted its fact' when Y = s * t_H:  s(1-p)/(1-sp)")
for base, p, s in (("Qwen3.5-9B B=16", 0.36, 11 / 18), ("Gemma-4-12B B=16", 0.40, 12 / 20)):
    print(f"   {base:<18} p={p:.2f} s={s:.2f}  R2 = {s * (1 - p) / (1 - s * p):.3f}   (= odds(sp)/odds(p) = {odds(s * p) / odds(p):.3f})")


# ---------------------------------------------------------------------------------------------------------
section("S2  Rollouts of one task are dependent: beta-binomial fit by moments (MEASURED inputs), pooled coverage")


def beta_from(mean, icc):
    total = 1 / icc - 1
    return mean * total, (1 - mean) * total


def bb_pmf(k, n, a, b):
    lg = math.lgamma
    return math.exp(lg(n + 1) - lg(k + 1) - lg(n - k + 1) + lg(k + a) + lg(n - k + b) - lg(n + a + b)
                    - (lg(a) + lg(b) - lg(a + b)))


def pooled(a, b, G):
    return 1 - math.prod((b + i) / (a + b + i) for i in range(G))


def icc_from_hist(hist, n):
    groups = sum(hist.values())
    p = sum(k * c for k, c in hist.items()) / (groups * n)
    between = sum(c * (k / n - p) ** 2 for k, c in hist.items()) / groups
    return p, (between - p * (1 - p) / n) / (p * (1 - p) * (1 - 1 / n))


data = {
    "EM (groups of 4: 19 all wrong, 10 mixed, 3 all right)": None,
    "last-hop fact posted": {0: 14, 2: 6, 3: 3, 4: 9},
    "earlier-hop fact posted": {0: 12, 1: 5, 2: 3, 3: 4, 4: 18},
}
# EM: mean 0.242, mean within-group variance (population form) 0.0645 -> ICC = 1 - (n/(n-1)) * within / (p(1-p))
p_em, within = 0.242, 0.0645
icc_em = 1 - (4 / 3) * within / (p_em * (1 - p_em))
a, b = beta_from(p_em, icc_em)
print(f"EM per rollout {p_em:.3f}, intraclass correlation {icc_em:.2f}, Beta({a:.3f}, {b:.3f})")
print(f"   groups of 4 predicted: all wrong {bb_pmf(0, 4, a, b):.3f} (measured {19 / 32:.3f}), mixed {1 - bb_pmf(0, 4, a, b) - bb_pmf(4, 4, a, b):.3f} "
      f"(measured {10 / 32:.3f}), all right {bb_pmf(4, 4, a, b):.3f} (measured {3 / 32:.3f})")
print(f"   share of the outcome variance that lies inside a task (what a group baseline can use): {1 - icc_em:.2f}")
for G in (2, 8, 16):
    wrong = math.prod((b + i) / (a + b + i) for i in range(G))
    right = math.prod((a + i) / (a + b + i) for i in range(G))
    print(f"   groups of {G:>2} (model prediction): all wrong {wrong:.3f}, mixed {1 - wrong - right:.3f}, all right {right:.3f}")
for name, hist in list(data.items())[1:]:
    p, icc = icc_from_hist(hist, 4)
    a, b = beta_from(p, icc)
    groups = sum(hist.values())
    print(f"{name}: per rollout {p:.3f}, intraclass correlation {icc:.2f}, Beta({a:.3f}, {b:.3f})")
    print("   k of 4:    " + "  ".join(f"{k}: fit {bb_pmf(k, 4, a, b) * groups:5.1f} / measured {hist.get(k, 0):>2}" for k in range(5)))
    print("   at least one of G rollouts posts it:   " + "   ".join(
        f"G={G}: frailty {pooled(a, b, G):.3f}, independence {1 - (1 - p) ** G:.3f}" for G in (1, 2, 4, 8, 16)))
print("   measured pooled coverage, last hop: G=2 0.531, G=4 0.562;  earlier hops: G=2 0.643, G=4 0.714")
print("   (G = 8 and 16 are model predictions)")
# identity: E[theta(1-theta)] / (p(1-p)) = 1 - ICC for any distribution of theta
random.seed(11)
worst = 0.0
for _ in range(200):
    thetas = [random.random() ** random.choice((0.3, 1, 3)) for _ in range(6)]
    w = [random.random() for _ in thetas]
    tot = sum(w)
    w = [x / tot for x in w]
    p = sum(x * t for x, t in zip(w, thetas))
    icc = sum(x * (t - p) ** 2 for x, t in zip(w, thetas)) / (p * (1 - p))
    worst = max(worst, abs(sum(x * t * (1 - t) for x, t in zip(w, thetas)) / (p * (1 - p)) - (1 - icc)))
print(f"identity  E[theta(1-theta)] = (1 - ICC) p(1-p):  max abs gap over 200 random mixtures {worst:.1e}")


# ---------------------------------------------------------------------------------------------------------
section("S3  Information about 'role h was right' in three signals (exact enumeration, parallel structure)")


def r2(pairs):
    """pairs: (probability, t, signal) -> Var(E[t | signal]) / Var(t)."""
    p = sum(w * t for w, t, _ in pairs)
    groups = {}
    for w, t, sig in pairs:
        a0, b0 = groups.get(sig, (0.0, 0.0))
        groups[sig] = (a0 + w, b0 + w * t)
    return sum(tot * (num / tot - p) ** 2 for tot, num in groups.values() if tot > 0) / (p * (1 - p))


def signals(ps, s, h):
    out, binary, ternary = [], [], []
    H = len(ps)
    for ts in itertools.product((0, 1), repeat=H):
        w = math.prod(p if t else 1 - p for p, t in zip(ps, ts))
        suffix = all(ts[h + 1:])
        for y in (0, 1):
            py = s * all(ts) if y else 1 - s * all(ts)
            if py > 0:
                out.append((w * py, ts[h], y))
        binary.append((w, ts[h], int(ts[h] and suffix)))
        ternary.append((w, ts[h], (int(suffix), int(ts[h] and suffix))))
    return r2(out), r2(binary), r2(ternary)


print(" H  h   p     s    | outcome   closed form        | verified-right bit   closed form      | verified (right/wrong/unknown)  closed form")
worst = 0.0
for H, p, s in ((2, 0.5, 0.6), (3, 0.5, 0.6), (4, 0.5, 0.6), (4, 0.75, 0.6), (4, 0.9, 1.0)):
    for h in range(H):
        ps = [p] * H
        o, bn, tn = signals(ps, s, h)
        J, Q = s * p ** H, p ** (H - 1 - h)
        co, cb, ct = odds(J) / odds(p), odds(p * Q) / odds(p), Q
        worst = max(worst, abs(o - co), abs(bn - cb), abs(tn - ct))
        print(f" {H}  {h + 1}  {p:.2f}  {s:.1f}  | {o:.4f}    odds(J)/odds(p)={co:.4f} | {bn:.4f}   odds(pQ)/odds(p)={cb:.4f} | {tn:.4f}   Q={ct:.4f}")
print(f"max abs difference between enumeration and closed forms: {worst:.1e}")
random.seed(3)
worst = 0.0
for _ in range(300):
    H = random.choice((2, 3, 4, 5))
    ps = [random.uniform(0.05, 0.95) for _ in range(H)]
    s = random.uniform(0.2, 1.0)
    h = random.randrange(H)
    o, bn, tn = signals(ps, s, h)
    J, Q = s * math.prod(ps), math.prod(ps[h + 1:])
    worst = max(worst, abs(o - odds(J) / odds(ps[h])), abs(bn - odds(ps[h] * Q) / odds(ps[h])), abs(tn - Q))
print(f"same check with unequal success rates, 300 random instances: max abs difference {worst:.1e}")


# ---------------------------------------------------------------------------------------------------------
section("S4  Episodes needed for a per-role gradient estimate with signal-to-noise 1 (exact, logit parametrisation)")


def snr2(ps, s, h, kind):
    H = len(ps)
    m1 = m2 = 0.0
    J = s * math.prod(ps)
    for ts in itertools.product((0, 1), repeat=H):
        w = math.prod(p if t else 1 - p for p, t in zip(ps, ts))
        score = ts[h] - ps[h]
        if kind == "outcome":
            for y in (0, 1):
                py = s * all(ts) if y else 1 - s * all(ts)
                g = (y - J) * score
                m1 += w * py * g
                m2 += w * py * g * g
            continue
        gate = 1.0 if kind == "local" else float(all(ts[h + 1:]))
        g = gate * (ts[h] - ps[h]) * score
        m1 += w * g
        m2 += w * g * g
    var = m2 - m1 * m1
    return m1 * m1 / var if var > 1e-15 else float("inf")   # (t-p)^2 is constant at p = 0.5: no noise at all


print(" H   p     role | outcome credit   verified through the later roles   local (hindsight) credit")
for H in (2, 3, 4):
    for p in (0.3, 0.5, 0.7):
        for h in (0, H - 1):
            ps = [p] * H
            vals = [1 / snr2(ps, 1.0, h, k) for k in ("outcome", "verified", "local")]
            print(f" {H}  {p:.1f}   {'first' if h == 0 else 'last ':<5}| {vals[0]:>12.1f}   {vals[1]:>12.1f}                       {vals[2]:>10.1f}")
print("(the three estimators target different objectives: J, and sums of role success rates; the table compares how many"
      " episodes each needs before its own mean exceeds its own noise)")


# ---------------------------------------------------------------------------------------------------------
section("S5  Share of episodes that carry usable credit for role h:  reach x verify")
print(" structure                                  | H=2 first  last | H=3 first  mid   last | H=4 first  last   (p = 0.5 each)")
rows = {"relay, outcome only (acts if earlier right, known if later right)": lambda H, h, p: p ** h * p ** (H - 1 - h),
        "all roles act every episode, verified through later roles": lambda H, h, p: p ** (H - 1 - h),
        "all roles act, pooled over G=4 independent rollouts": lambda H, h, p: (1 - (1 - p) ** 4) ** (H - 1 - h),
        "right output built in hindsight": lambda H, h, p: 1.0}
for name, f in rows.items():
    print(f" {name:<66} | " + " | ".join("  ".join(f"{f(H, h, 0.5):.3f}" for h in hs) for H, hs in ((2, (0, 1)), (3, (0, 1, 2)), (4, (0, 3)))))


# ---------------------------------------------------------------------------------------------------------
section("S6  Pooled verification with dependent rollouts (frailty) against the independence formula")
a_l, b_l = beta_from(*icc_from_hist(data["last-hop fact posted"], 4))
p_l = a_l / (a_l + b_l)
print("pass probability of the check for the role just before the last one = P(some pooled rollout has the last-hop fact)")
for G in (1, 2, 4, 8, 16):
    print(f"   G={G:>2}: frailty model {pooled(a_l, b_l, G):.3f}   independence 1-(1-p)^G = {1 - (1 - p_l) ** G:.3f}")
print("   (frailty parameters fitted on the MEASURED histogram of S2; G = 8, 16 are model predictions)")


# ---------------------------------------------------------------------------------------------------------
section("S7  The success posterior factorises over roles when the set of right outputs is a product set")
random.seed(5)


def rand_dist(n):
    x = [random.random() + 0.05 for _ in range(n)]
    t = sum(x)
    return [v / t for v in x]


worst = 0.0
for _ in range(200):
    H, A = 3, 4
    pis = [rand_dist(A) for _ in range(H)]
    right = [set(random.sample(range(A), random.choice((1, 2)))) for _ in range(H)]
    s = random.uniform(0.3, 1.0)
    J = s * math.prod(sum(pi[a] for a in Z) for pi, Z in zip(pis, right))
    for h in range(H):
        for a in range(A):
            joint = sum(math.prod(pis[k][acts[k]] for k in range(H)) * s
                        for acts in itertools.product(range(A), repeat=H)
                        if acts[h] == a and all(acts[k] in right[k] for k in range(H)))
            target = pis[h][a] / sum(pis[h][x] for x in right[h]) if a in right[h] else 0.0
            worst = max(worst, abs(joint / J - target))
print(f"product set: max abs difference between P(a_h | success) and pi(a_h | a_h right), 200 random instances: {worst:.1e}")
pis = [[0.5, 0.5], [0.5, 0.5]]
Zset = {(0, 0), (1, 1)}
J = sum(pis[0][x] * pis[1][y] for x, y in Zset)
post = sum(pis[0][x] * pis[1][y] for x, y in Zset if x == 0) / J
print(f"counter-example (right set {{(0,0),(1,1)}}, not a product): P(a_1 = 0 | success) = {post:.2f}, no role-wise right set exists;"
      " role-wise fitting cannot represent the dependence")


# ---------------------------------------------------------------------------------------------------------
section("S8  EM lower bound for log J, role by role, and its gradient (softmax policies, random instances)")


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    t = sum(e)
    return [v / t for v in e]


def logJ(thetas, right, s):
    return math.log(s) + sum(math.log(sum(softmax(th)[a] for a in Z)) for th, Z in zip(thetas, right))


random.seed(7)
min_slack, max_grad_gap = float("inf"), 0.0
for _ in range(300):
    H, A = 3, 4
    th0 = [[random.gauss(0, 1) for _ in range(A)] for _ in range(H)]
    th1 = [[v + random.gauss(0, 0.7) for v in row] for row in th0]
    right = [set(random.sample(range(A), random.choice((1, 2)))) for _ in range(H)]
    bound = logJ(th0, right, 0.8)
    for h in range(H):
        p0, p1 = softmax(th0[h]), softmax(th1[h])
        ph = sum(p0[a] for a in right[h])
        bound += sum(p0[a] / ph * math.log(p1[a] / p0[a]) for a in right[h])
    min_slack = min(min_slack, logJ(th1, right, 0.8) - bound)
    # gradient of log J wrt logits of role h equals E[(1{a right}/p_h - 1) * (onehot - pi)] = posterior - prior
    for h in range(H):
        p0 = softmax(th0[h])
        ph = sum(p0[a] for a in right[h])
        for a in range(A):
            eps = 1e-6
            up = [row[:] for row in th0]
            up[h][a] += eps
            fd = (logJ(up, right, 0.8) - logJ(th0, right, 0.8)) / eps
            analytic = (p0[a] / ph if a in right[h] else 0.0) - p0[a]
            max_grad_gap = max(max_grad_gap, abs(fd - analytic))
print(f"log J(new) - [log J(old) + sum_h E_(old | right)[log new/old]]: minimum over 300 instances {min_slack:.3e} (never negative)")
print(f"gradient of log J wrt logits = (posterior given right) - (prior): max abs gap to finite differences {max_grad_gap:.1e}")


# ---------------------------------------------------------------------------------------------------------
section("S9  Role weights: grad log J = sum_h grad p_h / p_h;  the unweighted sum points elsewhere")
print(" p_1   p_2   p_3  | weights 1/p_h (normalised)       | cosine( sum_h grad p_h , grad log J ) in logit coordinates")
for ps in ((0.9, 0.9, 0.9), (0.9, 0.9, 0.3), (0.9, 0.5, 0.1), (0.6, 0.4, 0.2)):
    glog = [1 - p for p in ps]                      # d log J / d logit_h
    gsum = [p * (1 - p) for p in ps]                # d (sum p) / d logit_h
    cos = sum(x * y for x, y in zip(glog, gsum)) / math.sqrt(sum(x * x for x in glog) * sum(y * y for y in gsum))
    wts = [1 / p for p in ps]
    print(f" {ps[0]:.1f}   {ps[1]:.1f}   {ps[2]:.1f}  | " + "  ".join(f"{w / sum(wts):.2f}" for w in wts) + f"                 | {cos:.3f}")


# ---------------------------------------------------------------------------------------------------------
section("S10  Posterior-mean credit: same mean as the oracle credit, less variance; cost of miscalibration; fused R2")


def credit_stats(pi, rho, Q, alpha, beta):
    """One role.  The task hides which action z is right (prior rho over actions); the agent draws a ~ pi.
    t = 1{a = z}.  A feature phi is observed: P(phi=1 | t=1) = alpha, P(phi=1 | t=0) = beta.  With probability Q
    the output is verified (t revealed).  Estimators g = credit * score(a), score(a) = e_a - pi (softmax logits).
      oracle      credit t
      posterior   credit t if verified, else P(t=1 | a, phi)       (conditions on everything the score depends on)
      rubric-only credit t if verified, else P(t=1 | phi)          (the rubric ignores which action it was)
    Returns mean vectors, total variances (trace), and the R2 between t and the posterior credit."""
    A = len(pi)
    p = sum(pi[a] * rho[a] for a in range(A))

    def lik(phi, t):
        return (alpha if phi else 1 - alpha) if t else (beta if phi else 1 - beta)

    post_a = {(a, phi): rho[a] * lik(phi, 1) / (rho[a] * lik(phi, 1) + (1 - rho[a]) * lik(phi, 0))
              for a in range(A) for phi in (0, 1)}
    post_phi = {phi: p * lik(phi, 1) / (p * lik(phi, 1) + (1 - p) * lik(phi, 0)) for phi in (0, 1)}
    names = ("oracle", "posterior", "rubric-only")
    mean = {k: [0.0] * A for k in names}
    second = {k: 0.0 for k in names}
    var_post = 0.0
    for z in range(A):
        for a in range(A):
            t = int(a == z)
            for phi in (0, 1):
                for e in (0, 1):
                    w = rho[z] * pi[a] * lik(phi, t) * (Q if e else 1 - Q)
                    credit = {"oracle": t, "posterior": t if e else post_a[a, phi], "rubric-only": t if e else post_phi[phi]}
                    score = [(1.0 if i == a else 0.0) - pi[i] for i in range(A)]
                    for k in names:
                        for i in range(A):
                            mean[k][i] += w * credit[k] * score[i]
                        second[k] += w * credit[k] ** 2 * sum(x * x for x in score)
                    var_post += w * (credit["posterior"] - p) ** 2
    var = {k: second[k] - sum(x * x for x in mean[k]) for k in names}
    r2_a_phi = sum(pi[a] * (rho[a] * lik(phi, 1) + (1 - rho[a]) * lik(phi, 0)) * (post_a[a, phi] - p) ** 2
                   for a in range(A) for phi in (0, 1)) / (p * (1 - p))
    return mean, var, var_post / (p * (1 - p)), r2_a_phi


print(" Q    | |mean(posterior) - mean(oracle)|   |mean(rubric-only) - mean(oracle)|  | variance: oracle  posterior  | R2(posterior credit, t)   Q+(1-Q)R2_(a,phi)")
worst_mean = worst_r2 = 0.0
never_more = True
pi, rho = [0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]
for Q in (0.0, 0.3, 0.6, 1.0):
    mean, var, fused, r2_a_phi = credit_stats(pi, rho, Q, 0.9, 0.3)
    gap_post = max(abs(x - y) for x, y in zip(mean["posterior"], mean["oracle"]))
    gap_rub = max(abs(x - y) for x, y in zip(mean["rubric-only"], mean["oracle"]))
    worst_mean = max(worst_mean, gap_post)
    worst_r2 = max(worst_r2, abs(fused - (Q + (1 - Q) * r2_a_phi)))
    never_more = never_more and var["posterior"] <= var["oracle"] + 1e-12
    print(f" {Q:.1f}  | {gap_post:.1e}                          {gap_rub:.4f}                             | {var['oracle']:.4f}            {var['posterior']:.4f}     "
          f"| {fused:.4f}                    {Q + (1 - Q) * r2_a_phi:.4f}")
random.seed(13)
for _ in range(200):
    A = random.choice((3, 4, 5))
    pi, rho = rand_dist(A), rand_dist(A)
    Q, al, be = random.random(), random.uniform(0.5, 1.0), random.uniform(0.0, 0.5)
    mean, var, fused, r2_a_phi = credit_stats(pi, rho, Q, al, be)
    worst_mean = max(worst_mean, max(abs(x - y) for x, y in zip(mean["posterior"], mean["oracle"])))
    worst_r2 = max(worst_r2, abs(fused - (Q + (1 - Q) * r2_a_phi)))
    never_more = never_more and var["posterior"] <= var["oracle"] + 1e-12
print(f"over the rows above and 200 random instances: max |mean(posterior) - mean(oracle)| = {worst_mean:.1e};  "
      f"max gap of the R2 formula {worst_r2:.1e};  posterior variance never above oracle variance: {never_more}")
print("the rubric-only credit is biased whenever the chance of being right differs between actions that share a feature value")


# ---------------------------------------------------------------------------------------------------------
section("S11  Calibrating the rubric on verified outputs: unbiased if erasure is independent of the role, biased otherwise")


def calib(dep):
    """Two task types (easy/hard, half each).  Role h right w.p. p_type, later role right w.p. q_type (verification
    passes iff later role right).  dep=0: q the same for both types (independent); dep=1: q differs with the type."""
    p_type = {"easy": 0.7, "hard": 0.2}
    q_type = {"easy": 0.7 if dep else 0.45, "hard": 0.2 if dep else 0.45}
    alpha, beta = 0.9, 0.3
    num_all = den_all = num_ver = den_ver = 0.0
    for ty in ("easy", "hard"):
        for t in (0, 1):
            w = 0.5 * (p_type[ty] if t else 1 - p_type[ty]) * (alpha if t else beta)   # phi = 1
            num_all += w * t
            den_all += w
            num_ver += w * q_type[ty] * t
            den_ver += w * q_type[ty]
    return num_all / den_all, num_ver / den_ver


for dep in (0, 1):
    true, est = calib(dep)
    print(f"   erasure {'depends on' if dep else 'independent of'} task difficulty: P(right | phi=1) = {true:.3f}, estimated on verified outputs {est:.3f}")
print("   (toy numbers; the measured dependence between the first-hop and last-hop facts of one task is phi = -0.01 to +0.14)")


# ---------------------------------------------------------------------------------------------------------
section("S12  Where positive samples for one role can come from on T1 (MEASURED rates, 2-hop train pool and B=16 groups)")
print("   policy's own rollout, last hop posted per rollout                         0.445")
print("   same, at least one of 4 rollouts of the task                              0.562")
print("   policy's own rollout, earlier hop posted per rollout                      0.565")
print("   same, at least one of 4 rollouts                                          0.714")
print("   whole-trajectory filter: task has at least one fully correct rollout      0.41   (13/32)")
print("   built from the gold answer: last-hop gold paragraph contains the answer   0.97   (4826/5000)")
print("   ... and it is the only paragraph that contains the answer                 0.78   (3923/5000)")
print("   ... and the answer sentence in it is unique                               0.91   (4375/4826)")
print("   built from the gold answer by title links: first-hop paragraph found      0.31   (1545/5000), unique 0.17")
print("   key of a dependent hop appears in its gold paragraph (needs the key)      0.91   (4538/5000)")


# ---------------------------------------------------------------------------------------------------------
section("S13  Abstention: selection among rivals (identity), and the posting threshold")


def luce_sum(n, f, omega):
    return sum(math.comb(n, r) * f ** r * (1 - f) ** (n - r) / (1 + omega * r) for r in range(n + 1))


def luce_integral(n, f, omega, steps=200000):
    h = 1.0 / steps
    return sum((1 - f + f * ((i + 0.5) * h) ** omega) ** n for i in range(steps)) * h


worst = 0.0
for n, f, omega in ((15, 0.083, 0.5), (15, 0.041, 0.5), (15, 0.119, 1.0), (3, 0.154, 0.25), (7, 0.104, 2.0)):
    x, y = luce_sum(n, f, omega), luce_integral(n, f, omega)
    worst = max(worst, abs(x - y))
    print(f"   n={n:>2} f={f:.3f} omega={omega:.2f}:  E[1/(1+omega R)] = {x:.5f}   integral form {y:.5f}")
print(f"   max abs gap {worst:.1e}")
print("   posting threshold c* = loss / (gain + loss): post a card only if its probability of being needed exceeds c*")
for G_gain, L_loss in ((0.30, 0.05), (0.30, 0.15), (0.10, 0.15)):
    print(f"      gain if needed {G_gain:.2f}, loss if not {L_loss:.2f}:  c* = {L_loss / (G_gain + L_loss):.2f}")


# ---------------------------------------------------------------------------------------------------------
section("S14  Toy simulation: updates needed to reach J >= 0.5 from p = 0.3 per role (seeded; a toy, not a result)")


def simulate(H, kind, seed, n=32, eta=0.3, cap=3000):
    rng = random.Random(seed)
    theta = [math.log(0.3 / 0.7)] * H
    for step in range(1, cap + 1):
        ps = [1 / (1 + math.exp(-t)) for t in theta]
        if math.prod(ps) >= 0.5:
            return step - 1
        sums, sq = [0.0] * H, [0.0] * H
        J = math.prod(ps)
        for _ in range(n):
            ts = [1 if rng.random() < p else 0 for p in ps]
            y = int(all(ts))
            for h in range(H):
                score = ts[h] - ps[h]
                if kind == "outcome":
                    g = (y - J) * score
                elif kind == "verified":
                    g = float(all(ts[h + 1:])) * (ts[h] - ps[h]) * score
                else:
                    g = (ts[h] - ps[h]) * score
                sums[h] += g
                sq[h] += g * g
        for h in range(H):
            mean = sums[h] / n
            var = max(sq[h] / n - mean * mean, 1e-12)
            theta[h] += eta * math.tanh(0.5 * mean / math.sqrt(var / n))
    return cap


print(" H | outcome credit | verified through later roles | local (hindsight) credit      (median of 15 seeds; 32 episodes per update)")
for H in (2, 3, 4, 6, 8):
    row = []
    for kind in ("outcome", "verified", "local"):
        runs = sorted(simulate(H, kind, 100 + s) for s in range(15))
        row.append(runs[7])
    print(f" {H} | {row[0]:>8}       | {row[1]:>8}                     | {row[2]:>8}")
print("(step rule: logit += 0.3 * tanh(0.5 * z), z = batch mean / its standard error; 3000 = not reached)")


# ---------------------------------------------------------------------------------------------------------
section("S15  Relay as a Markov chain: P(all H hops within W waves) = P(Bin(W, v) >= H), and how often a guided state occurs")


def relay_dp(H, W, v):
    state = [1.0] + [0.0] * H
    for _ in range(W):
        new = state[:]
        for m in range(H):
            new[m] -= state[m] * v
            new[m + 1] += state[m] * v
        state = new
    return state[H]


worst = 0.0
for H, W, v in ((2, 4, 0.5), (3, 4, 0.6), (4, 4, 0.8), (4, 8, 0.5)):
    closed = sum(math.comb(W, k) * v ** k * (1 - v) ** (W - k) for k in range(H, W + 1))
    worst = max(worst, abs(relay_dp(H, W, v) - closed))
    print(f"   H={H} W={W} v={v:.1f}:  {relay_dp(H, W, v):.4f}   binomial tail {closed:.4f}")
print(f"   max abs gap {worst:.1e}")
print("   MEASURED: outputs of a last-hop owner written with the previous hop's fact visible: 14 (Qwen B=16), 0 (Gemma B=16)")


# ---------------------------------------------------------------------------------------------------------
section("S16  Backward verification when later roles read this role's output (erasure depends on the role's correctness)")


def r2_dependent(p, q1, q0):
    """t ~ Bern(p); the later pieces are in place with probability q1 if t = 1 and q0 if t = 0.
    Signal: verified right / verified wrong / unknown.  Returns enumerated R2 and the closed form."""
    pairs = []
    for t in (0, 1):
        for e in (0, 1):
            q = q1 if t else q0
            w = (p if t else 1 - p) * (q if e else 1 - q)
            pairs.append((w, t, (e, t * e)))
    u = 1 - p * q1 - (1 - p) * q0
    closed = (1 - p) * q1 + p * q0 + p * (1 - p) * (q1 - q0) ** 2 / u
    return r2(pairs), closed, p * (1 - q1) / u


print(" p     q1    q0   | R2 enumerated   closed form   | P(right | unknown)   prior p")
worst = 0.0
for p, q1, q0 in ((0.5, 0.5, 0.5), (0.5, 0.72, 0.30), (0.5, 0.72, 0.0), (0.3, 0.6, 0.2), (0.7, 0.9, 0.5)):
    en, cl, post = r2_dependent(p, q1, q0)
    worst = max(worst, abs(en - cl))
    print(f" {p:.2f}  {q1:.2f}  {q0:.2f}  | {en:.4f}          {cl:.4f}        | {post:.3f}               {p:.2f}")
random.seed(17)
for _ in range(300):
    p, q1, q0 = random.uniform(0.05, 0.95), random.uniform(0.05, 0.95), random.uniform(0.0, 0.95)
    en, cl, _ = r2_dependent(p, q1, q0)
    worst = max(worst, abs(en - cl))
print(f"max abs gap between enumeration and (1-p)q1 + p q0 + p(1-p)(q1-q0)^2/u over the rows and 300 random instances: {worst:.1e}")
print("q0 = q1 gives the erasure value Q; q0 = 0 (strict relay) gives odds(p q1)/odds(p); otherwise 'unknown' is itself evidence")


# ---------------------------------------------------------------------------------------------------------
section("S17  Recombination through a machine join: what one candidate learns from 'it occurs in a successful recombination'")


def recombination(H, G, p):
    """H roles, G candidates per role, each right with probability p, independent.  Candidate 1 of role 0.
    bit    : it occurs in a successful recombination (it is right and every other role has a right candidate)
    ternary: verified right / verified wrong (a successful recombination exists and it is not in one) / unknown."""
    bit, ternary = [], []
    for cand in itertools.product((0, 1), repeat=H * G):
        w = math.prod(p if c else 1 - p for c in cand)
        t = cand[0]
        covered = [any(cand[j * G:(j + 1) * G]) for j in range(H)]
        others = all(covered[1:])
        success_exists = others and covered[0]
        bit.append((w, t, int(t and others)))
        ternary.append((w, t, (int(success_exists), int(t and others))))
    c = 1 - (1 - p) ** G
    A = c ** (H - 1)
    rr = 1 - (1 - p) ** (G - 1)
    u = 1 - p * A - (1 - p) * A * rr
    closed_bit = odds(p * A) / odds(p)
    closed_ternary = A * ((1 - p) + rr * p) + p * (1 - p) * A * A * (1 - rr) ** 2 / u
    return r2(bit), closed_bit, r2(ternary), closed_ternary, A


print(" H  G  p    | bit: enumerated  odds(pA)/odds(p) | ternary: enumerated  closed form | A = P(every other role covered)")
worst = 0.0
for H, G, p in ((2, 1, 0.5), (2, 2, 0.5), (3, 1, 0.5), (3, 2, 0.5), (3, 4, 0.5), (3, 3, 0.3), (2, 4, 0.3)):
    eb, cb, et, ct, A = recombination(H, G, p)
    worst = max(worst, abs(eb - cb), abs(et - ct))
    print(f" {H}  {G}  {p:.1f}  | {eb:.4f}           {cb:.4f}           | {et:.4f}               {ct:.4f}      | {A:.4f}")
print(f"max abs gap between enumeration and closed forms: {worst:.1e}")
print("the ternary value is below A unless every wrong candidate has a right sibling; A itself is not attained")


# ---------------------------------------------------------------------------------------------------------
section("S18  Raising L = sum_h log p_h does not always raise J when roles are correlated across tasks (two-task example)")


def two_task(rates):
    """rates: list of (p_1x, p_2x) for equally likely tasks, s = 1."""
    p1 = sum(a for a, _ in rates) / len(rates)
    p2 = sum(b for _, b in rates) / len(rates)
    J = sum(a * b for a, b in rates) / len(rates)
    return p1, p2, math.log(p1) + math.log(p2), J


before, after = [(0.9, 0.9), (0.1, 0.1)], [(0.8, 0.8), (0.3, 0.3)]
for name, rates in (("before", before), ("after ", after)):
    p1, p2, L, J = two_task(rates)
    print(f"   {name}: per-task rates {rates}   p_1 = p_2 = {p1:.3f}   L = {L:+.3f}   J = {J:.3f}   prod p_h = {p1 * p2:.4f}")
print("   L rises (-1.386 -> -1.196) while J falls (0.410 -> 0.365): the role-wise objective and J part ways when the same tasks"
      " are easy for every role")


# ---------------------------------------------------------------------------------------------------------
section("S19  Role-normalised estimate at finite N: where its bias comes from (exact enumeration, Bernoulli role, logit)")


def firstorder_bias(p, N):
    """Estimator (1/N) sum_i ((t_i - phat)/phat) * (t_i - p), conditional on at least one right output.
    Target: d log p / d logit = 1 - p.  Returns enumerated bias of the full estimator, of the weighted term alone,
    and the closed form -(1-p)^(N-1) * p(1-p) / (1 - (1-p)^N)."""
    tot = full = weighted = 0.0
    for ts in itertools.product((0, 1), repeat=N):
        k = sum(ts)
        if k == 0:
            continue
        w = p ** k * (1 - p) ** (N - k)
        phat = k / N
        tot += w
        weighted += w * sum(t * (t - p) for t in ts) / (N * phat)
        full += w * sum((t - phat) / phat * (t - p) for t in ts) / N
    target = 1 - p
    closed = -(1 - p) ** (N - 1) * p * (1 - p) / (1 - (1 - p) ** N)
    return full / tot - target, weighted / tot - target, closed


print("  p     N  | bias of the full estimate   closed form   | bias of the weighted term alone")
worst = 0.0
for p in (0.2, 0.445, 0.7):
    for N in (2, 4, 8, 12):
        full, weighted, closed = firstorder_bias(p, N)
        worst = max(worst, abs(full - closed), abs(weighted))
        print(f"  {p:.3f} {N:>2}  | {full:+.6f}                  {closed:+.6f}     | {weighted:+.1e}")
print(f"max abs gap (full bias against the closed form; weighted term against zero): {worst:.1e}")


# ---------------------------------------------------------------------------------------------------------
section("S20  When does the role-mean baseline help?  One right output against M equally likely wrong ones (softmax)")


def baseline_threshold(M):
    """Largest p for which b = p beats b = 0, i.e. p < 2 b*, with b* = E[t |score|^2] / E[|score|^2]."""
    def gap(p):
        probs = [p] + [(1 - p) / M] * M
        sq = []
        for a in range(M + 1):
            score = [(1.0 if i == a else 0.0) - probs[i] for i in range(M + 1)]
            sq.append(sum(x * x for x in score))
        num = probs[0] * sq[0]
        den = sum(pr * s2 for pr, s2 in zip(probs, sq))
        return 2 * num / den - p
    lo, hi = 1e-6, 1 - 1e-6
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return lo


print("   M (number of wrong outputs)   threshold on p below which b = p_h has less variance than b = 0")
for M in (1, 3, 10, 50, 1000):
    print(f"   {M:>5}                         {baseline_threshold(M):.3f}")
print("   M = 1 is the two-output model (2/3); the threshold falls toward 1/3 as the wrong outputs spread out")
