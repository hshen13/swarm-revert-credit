# -*- coding: utf-8 -*-
"""How much one episode can tell about whether ONE part was right (credit ceiling).

Series team: K required parts, each right with probability p, merge right with probability m when all
parts are right; team outcome Y. Oracle credit of part k is I_k * (t_k - p). Any credit that is a function
of the observations O has squared correlation with the oracle of at most
    R2(O) = Var(E[t_k | O]) / Var(t_k)
(the posterior mean is the best L2 predictor). Everything here is exact enumeration; no model output.
"""
import itertools


def r2(K, p, m, rubric=None, second_attempt=False):
    """R2 of t_k given Y (and optionally a pass/fail rubric on part k with (pass|right, pass|wrong),
    and optionally the outcome of a replay in which part k is replaced by an independent second attempt)."""
    others = p ** (K - 1)
    joint = {}
    for t, o in itertools.product((0, 1), repeat=2):
        pt = (p if t else 1 - p) * (others if o else 1 - others)
        py1 = m * t * o
        for y in (0, 1):
            pr = pt * (py1 if y else 1 - py1)
            obs_sets = [((y,), 1.0)]
            if rubric is not None:
                c, u = rubric
                q = c if t else u
                obs_sets = [((y, s), (q if s else 1 - q)) for s in (0, 1)]
            if second_attempt:
                new = []
                for obs, w in obs_sets:
                    for t2 in (0, 1):
                        p2 = p if t2 else 1 - p
                        py2 = m * t2 * o
                        for y2 in (0, 1):
                            new.append((obs + (y2,), w * p2 * (py2 if y2 else 1 - py2)))
                obs_sets = new
            for obs, w in obs_sets:
                a, b = joint.get(obs, (0.0, 0.0))
                joint[obs] = (a + pr * w, b + pr * w * t)
    var_post = sum(tot * (num / tot - p) ** 2 for tot, num in joint.values() if tot > 0)
    return var_post / (p * (1 - p))


def odds(x):
    return x / (1 - x)


print("1. Closed form: R2(t_k | Y) = odds(J) / odds(p), J = m * p^K")
worst = 0.0
for K in (2, 3, 4, 8, 16):
    for p in (0.5, 0.6, 0.755, 0.9, 0.97):
        for m in (0.3, 0.6, 1.0):
            J = m * p ** K
            worst = max(worst, abs(r2(K, p, m) - odds(J) / odds(p)))
print(f"   max abs difference between enumeration and the closed form: {worst:.1e}")

print("\n2. What the team outcome alone tells about one part (R2, and its square root = best possible correlation)")
print("   K    p     m     J      R2     best corr")
for K in (2, 4, 8, 16):
    for p, m in ((0.75, 0.6), (0.9, 0.9), (0.97, 0.9)):
        J = m * p ** K
        v = r2(K, p, m)
        print(f"  {K:>2}  {p:.2f}  {m:.2f}  {J:.3f}  {v:.4f}   {v ** 0.5:.2f}")

print("\n3. Measured smoke v2 (T1, 16 slots): ceiling from the outcome alone against what the credits reached")
for base, p, J, team, v7, post in (("Qwen3.5-9B", 0.755, 0.22, 0.10, 0.09, 0.05), ("Gemma-4-12B", 0.855, 0.36, 0.25, 0.27, 0.29)):
    ceil = (odds(J) / odds(p)) ** 0.5
    print(f"   {base}: parts fine {p}, EM {J}: ceiling {ceil:.2f}; measured corr with oracle credit: "
          f"team outcome {team:.2f}, v7 {v7:.2f}, posterior {post:.2f}")

print("\n4. What a local signal on the part adds (K=4, p=0.75, m=0.6)")
K, p, m = 4, 0.75, 0.6
rows = (("outcome only", None, False),
        ("+ probe as measured on Qwen attempts (pass 0.40 | right, 0.14 | wrong)", (0.40, 0.136), False),
        ("+ probe as measured on Gemma attempts (0.93, 0.32)", (0.931, 0.323), False),
        ("+ machine check that passes every right card and half of the wrong ones (1.0, 0.5)", (1.0, 0.5), False),
        ("+ sharp check (0.95, 0.05)", (0.95, 0.05), False),
        ("+ exact check (1, 0)", (1.0, 0.0), False),
        ("+ one replay of the final step with a second attempt for this part", None, True))
for label, rub, rep in rows:
    v = r2(K, p, m, rub, rep)
    print(f"   {label:<82} R2 {v:.3f}  best corr {v ** 0.5:.2f}")

print("\n5. The same local signals as the team gets wider (p=0.9, m=0.9): outcome-only credit dies, local credit does not")
print("   K    outcome only   + probe (0.93, 0.32)   + sharp check (0.95, 0.05)")
for K in (2, 4, 8, 16, 32):
    print(f"  {K:>2}     {r2(K, 0.9, 0.9):.4f}          {r2(K, 0.9, 0.9, (0.931, 0.323)):.4f}                {r2(K, 0.9, 0.9, (0.95, 0.05)):.4f}")
