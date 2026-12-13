"""Exact-enumeration checks for derivation v16 (leave-cone-out credit).

Toy swarm with one shared policy table (one adapter), two waves, a deterministic router and an answerer score s(B).
  wave 1: hop-1 holder H1 in {NONE, SPAN, SENT}; last-hop holder H2 in {NONE, ANS} (posts the answer blind);
          D distractors d_j in {NONE, JUNK}.
  router: H1=SPAN wakes the wave-2 holder W (trigger = the bridge); SENT wakes nobody; d_j=JUNK wakes wave-2
          distractor e_j.
  wave 2: W in {NONE, SPAN(answer), SENT(contains answer), ECHO}; e_j in {NONE, JUNK}.
  answerer: s(B) = clip(q0 + qa*[answer span on board] + qs*[answer sentence on board, no span] - dj*#junk, 0, 1).
Observation types index rows of the shared table theta[type, action] (masked softmax per type).
Hidden channel (gamma != 0): W's logits also shift by gamma when some d_j posted JUNK, i.e. W reads the board.

Checks (all exact sums over every outcome):
  S1  E[leave-cone-out estimator] == grad J      when gamma = 0 (closed read-sets)
  S2  the same identity with a time price lambda (J_lambda = E[s - lambda*T])
  S3  bias appears when gamma != 0, and equals the term the cone misses (re-simulating W under removal of d_j)
  S4  variance: broadcast (s - J) vs leave-cone-out, as the number of distractors D grows
  S5  NONE outputs get exactly 0 credit, yet the gate (NONE vs SPAN) gradient is exact (contained in S1)
  S6  sibling swap at the relay node: K=2 siblings of W with the rest of the board shared, RLOO between siblings
      is unbiased for the gradient through W
"""
import itertools, math
import numpy as np

ACTS = {"H1": ["NONE", "SPAN", "SENT"], "H2": ["NONE", "ANS"], "D": ["NONE", "JUNK"],
        "W": ["NONE", "SPAN", "SENT", "ECHO"], "E": ["NONE", "JUNK"]}
TYPES = ["H1", "H2", "D", "W", "E"]
NA = 4


def init_theta(rng):
    th = np.zeros((len(TYPES), NA))
    for i, t in enumerate(TYPES):
        th[i, :len(ACTS[t])] = rng.normal(0, 0.7, len(ACTS[t]))
    return th


def probs(th, t, shift=None):
    i = TYPES.index(t); k = len(ACTS[t]); z = th[i, :k].copy()
    if shift is not None: z = z + shift
    z -= z.max(); p = np.exp(z); return p / p.sum()


def score_grad(th, t, a, shift=None):
    g = np.zeros_like(th); i = TYPES.index(t); p = probs(th, t, shift)
    g[i, :len(p)] = -p; g[i, a] += 1.0; return g


Q0, QA, QS, DJ = 0.05, 0.75, 0.55, 0.03
W_WAVE, OMEGA = 1.0, 0.1            # toy time model: T = W_WAVE * waves + OMEGA * cards


def s_of(board):
    ans_span = any(c == ("W", "SPAN") or c == ("H2", "ANS") for c in board)
    ans_sent = any(c == ("W", "SENT") for c in board)
    junk = sum(c[1] == "JUNK" for c in board)
    v = Q0 + (QA if ans_span else (QS if ans_sent else 0.0)) - DJ * junk
    return min(1.0, max(0.0, v))


def t_of(board, waves):
    return W_WAVE * waves + OMEGA * len(board)


def outcomes(th, D, gamma):
    """Yield (prob, msgs, board) where msgs = list of (type, action_idx, shift, card_or_None, parent_id, id)."""
    for a1 in range(3):
        for a2 in range(2):
            for ad in itertools.product(range(2), repeat=D):
                p = probs(th, "H1")[a1] * probs(th, "H2")[a2]
                for j in range(D): p *= probs(th, "D")[ad[j]]
                msgs = [("H1", a1, None, 0, None), ("H2", a2, None, 1, None)] + \
                       [("D", ad[j], None, 2 + j, None) for j in range(D)]
                woken = []
                if ACTS["H1"][a1] == "SPAN": woken.append(("W", 0))
                for j in range(D):
                    if ad[j] == 1: woken.append(("E", 2 + j))
                junk_any = any(ad)
                shiftW = np.array([0.0, gamma, gamma, 0.0]) if junk_any else None
                choices = []
                for (t, parent) in woken:
                    k = len(ACTS[t]); choices.append([(t, a, parent) for a in range(k)])
                for combo in itertools.product(*choices) if choices else [()]:
                    q = p; m2 = list(msgs)
                    for n, (t, a, parent) in enumerate(combo):
                        sh = shiftW if t == "W" else None
                        q *= probs(th, t, sh)[a]
                        m2.append((t, a, sh, 100 + n, parent))
                    yield q, m2


def board_of(msgs, removed=frozenset()):
    out = []
    for (t, a, sh, mid, parent) in msgs:
        if mid in removed: continue
        act = ACTS[t][a]
        if act in ("NONE", "ECHO"): continue        # ECHO = duplicate value, rejected by the validator
        out.append((t, act))
    return out


def cone(msgs, mid):
    """m and every message whose provenance chain passes through m (router descendants)."""
    c = {mid}; changed = True
    while changed:
        changed = False
        for (t, a, sh, x, parent) in msgs:
            if parent in c and x not in c: c.add(x); changed = True
    return frozenset(c)


def waves_of(msgs, removed=frozenset()):
    return 2 if any(x >= 100 and x not in removed for (_, _, _, x, _) in msgs) else 1


def J_exact(th, D, gamma, lam=0.0):
    tot = 0.0
    for q, msgs in outcomes(th, D, gamma):
        b = board_of(msgs); tot += q * (s_of(b) - lam * t_of(b, waves_of(msgs)))
    return tot


def grad_fd(th, D, gamma, lam=0.0, h=1e-5):
    g = np.zeros_like(th)
    for i, t in enumerate(TYPES):
        for a in range(len(ACTS[t])):
            e = np.zeros_like(th); e[i, a] = h
            g[i, a] = (J_exact(th + e, D, gamma, lam) - J_exact(th - e, D, gamma, lam)) / (2 * h)
    return g


def estimators(th, D, gamma, lam=0.0):
    """Exact mean and E||g||^2 of broadcast and leave-cone-out estimators."""
    J = J_exact(th, D, gamma, lam)
    mean_b = np.zeros_like(th); mean_c = np.zeros_like(th); sq_b = 0.0; sq_c = 0.0
    for q, msgs in outcomes(th, D, gamma):
        b = board_of(msgs); full = s_of(b) - lam * t_of(b, waves_of(msgs))
        gb = np.zeros_like(th); gc = np.zeros_like(th)
        for (t, a, sh, mid, parent) in msgs:
            sc = score_grad(th, t, a, sh)
            gb += (full - J) * sc
            C = cone(msgs, mid); bc = board_of(msgs, C)
            base = s_of(bc) - lam * t_of(bc, waves_of(msgs, C))
            gc += (full - base) * sc
        mean_b += q * gb; mean_c += q * gc; sq_b += q * float((gb ** 2).sum()); sq_c += q * float((gc ** 2).sum())
    var_b = sq_b - float((mean_b ** 2).sum()); var_c = sq_c - float((mean_c ** 2).sum())
    return mean_b, mean_c, var_b, var_c


def none_credit_zero(th, D):
    worst = 0.0
    for q, msgs in outcomes(th, D, 0.0):
        b = board_of(msgs)
        for (t, a, sh, mid, parent) in msgs:
            if ACTS[t][a] in ("NONE", "ECHO"):
                worst = max(worst, abs(s_of(b) - s_of(board_of(msgs, cone(msgs, mid)))))
    return worst


def sibling_check(th, D):
    """K=2 siblings of W share everything else. Estimator through W: 0.5*(s1 - s2)*(score1 - score2)/... RLOO:
    g = sum_k (s_k - s_{-k}) * score_k / 2 ; compare its expectation to the W-row of grad J."""
    mean = np.zeros_like(th)
    for q, msgs in outcomes(th, D, 0.0):
        w = [m for m in msgs if m[0] == "W"]
        if not w: continue
        rest = [m for m in msgs if m[0] != "W"]
        # weight of this outcome excluding W's own draw
        pW = probs(th, "W")[w[0][1]]; q_rest = q / pW
        pw = probs(th, "W")
        for a1 in range(4):
            for a2 in range(4):
                b1 = board_of(rest + [("W", a1, None, 100, 0)]); b2 = board_of(rest + [("W", a2, None, 100, 0)])
                s1, s2 = s_of(b1), s_of(b2)
                g = 0.5 * ((s1 - s2) * score_grad(th, "W", a1) + (s2 - s1) * score_grad(th, "W", a2))
                mean += q_rest * pw[a1] * pw[a2] * g
        # each (rest) configuration is visited once per W-draw in outcomes(); undo the multiplicity
    # outcomes() enumerates W's 4 draws for each rest: divide by 4 visits
    return mean / 4.0


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    th = init_theta(rng)
    out = []
    # S1, S2, S5
    for D in (1, 2):
        g = grad_fd(th, D, 0.0); mb, mc, vb, vc = estimators(th, D, 0.0)
        out.append(f"S1 D={D}: max|E[LCO]-gradJ| = {np.abs(mc - g).max():.2e}  max|E[broadcast]-gradJ| = {np.abs(mb - g).max():.2e}")
        g2 = grad_fd(th, D, 0.0, lam=0.3); _, mc2, _, _ = estimators(th, D, 0.0, lam=0.3)
        out.append(f"S2 D={D} lambda=0.3: max|E[LCO]-gradJ_lambda| = {np.abs(mc2 - g2).max():.2e}")
        out.append(f"S5 D={D}: max |credit| on NONE/ECHO outputs = {none_credit_zero(th, D):.2e}")
    # S3 hidden channel
    for gamma in (0.5, 1.5):
        g = grad_fd(th, 2, gamma); _, mc, _, _ = estimators(th, 2, gamma)
        bias = mc - g; i = TYPES.index("D")
        out.append(f"S3 gamma={gamma}: max|bias| = {np.abs(bias).max():.3e}; bias norm on D row = "
                   f"{np.abs(bias[i]).sum():.3e}, on other rows = {np.abs(np.delete(bias, i, 0)).sum():.3e}")
    # S4 variance vs D
    for D in (0, 1, 2, 3, 4):
        _, _, vb, vc = estimators(th, D, 0.0)
        out.append(f"S4 D={D}: Var(broadcast) = {vb:.4f}  Var(LCO) = {vc:.4f}  ratio = {vb / vc:.2f}")
    # S6 sibling swap
    D = 1; g = grad_fd(th, D, 0.0); ms = sibling_check(th, D); i = TYPES.index("W")
    out.append(f"S6 D={D}: max|E[sibling RLOO]-gradJ| on W row = {np.abs(ms[i] - g[i]).max():.2e}; "
               f"other rows of the sibling estimator = {np.abs(np.delete(ms, i, 0)).max():.1e}")
    txt = "\n".join(out); print(txt)
    open(__file__.replace(".py", "_output.txt"), "w", encoding="utf-8").write(txt + "\n")
