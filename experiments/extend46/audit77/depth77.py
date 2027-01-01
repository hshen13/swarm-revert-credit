"""Conditional opportunity bounds for paired depth MAE, using sealed aggregates only.

On the same root and continuation draw let F, A and K be common factual,
actual re-answer and anchor EM (K = F or sham). The static estimate F-z
is compared with K-A. Its absolute error L(z) = |F-K+A-z| is 1-Lipschitz.
Define D_H = L(EWR)-L(H1), D_R = L(RD)-L(R1), I = D_R-D_H.
Negative D means a more accurate credit estimate under full recursion.
The sign of I alone says neither depth wins nor task performance improves.

An identical board must produce identical input and reuse one scored draw
under the SAME policy, rendering, budget and noise stream across static edits.
This is an explicit condition, not a claim that re-answer data exist. Bounds
hold for a mean of paired draw losses or a loss on matched draw means.
Only the binary_draw identity requires individual binary outcomes.

Scope is the fixed MuSiQue training census. Within each original board each
posted root gets weight 1/n (empty board contributes 0), then episodes,
questions, arms and seeds receive equal weight. No conditioning on posted
samples from a random reader panel, no iid assumption, no inference to new
boards, no bounds on learned policy gains. No raw rows or label access.
"""
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "8a59adbecb5ba5319b5c8ae86e3caea1de878bdf40f82fc0a49c584f2240c9c3"
ARMS = ("F-CS", "S", "R0", "RD")
# In each arm fsum of <=512 nonnegative terms m/n in [0,1] divided
# by 512. Allow 1e-12 on the *sum* for binary64 division and summation.
EPS = Q(1, 10**12)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def binary_draw(factual, actual, sham, scores, inputs):
    """Static order H1,EWR,R1,RD. Inputs are anonymous equivalence classes.

    Precondition: authenticated draw and source alignment. The local check
    detects inconsistent EM for identical inputs, not a covert seed change.
    """
    require(len(scores) == len(inputs) == 4, "four static branches required")
    require(all(type(v) is int and v in (0, 1)
                for v in (factual, actual, sham, *scores)), "binary EM only")
    seen = {}
    for key, z in zip(inputs, scores):
        require(type(key) is int and key >= 0, "anonymous input classes required")
        require(seen.setdefault(key, z) == z, "identical static input scored differently")
    one, full, r_one, r_full = scores
    dh, dr = one - full, r_one - r_full   # full minus one predicted credit
    credit = (dh, dr, dr-dh)
    # For binary EM, L(1)-L(0) = -sign(2*(F-K+A)-1).
    def mae(k):
        sign = 1 if factual-k+actual >= 1 else -1
        return tuple(sign*d for d in credit)
    return dict(credit=credit, factual=mae(factual), sham=mae(sham),
                anchor_multiplier_flips=(factual != sham == actual))


def bound(h, r, m, hard_mass, rd_mass):
    """Envelope on the SUM of absolute interactions in one arm.

    h-r hard-only changes cost <=1 apiece. On the other r roots, m have
    distinct admission boards at both depths. The other r-m have I=0,
    since their two D comparisons have identical arguments. On each of m,
    |I| <= 2. Deep requires a root, next-wave child and later loss, hence
    3 <= original board size <= 4*16. Bound the m-root weight using both
    ends, without guessing which board sizes coincide with these roots.
    """
    require(all(type(x) is int for x in (h, r, m)) and 0 <= m <= r <= h, "counts")
    H, R = Q(hard_mass), Q(rd_mass)
    for n, mass in ((r, R), (h-r, H-R)):
        require(Q(n, 64)-2*EPS <= mass <= Q(n, 3)+2*EPS, "inconsistent depth mass")
    single = H-R+2*EPS if h > r else Q(0)
    double = min(Q(m, 3), R+EPS-Q(r-m, 64)) if m else Q(0)
    return single+2*double


def checked(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "changed file: " + path.name)
    return raw


def load():
    manifest = checked(ROOT/"audit76/evidence.sha256", PIN).decode("utf-8-sig")
    pins = {}
    for line in manifest.splitlines():
        digest, name = line.split(maxsplit=1)
        require(name not in pins, "duplicate manifest path")
        pins[name] = digest

    def read(name):
        return json.loads(checked(ROOT/name, pins[name]))

    weights = read("evidence/audit76/episodes-musique-through-s4.json")
    contrast = read("evidence/audit73/contrast-musique-through-s4.json")
    require(len(contrast["seeds"]) == 4, "incomplete seed inventory")
    depths = []
    for i in range(1, 5):
        name = f"evidence/audit63/depth-musique-R0-s{i}+RD-s{i}+F-CS-s{i}+S-s{i}.json"
        require(contrast["seeds"][i-1]["proof"] == pins[name], "depth inventory mismatch")
        depths.append(read(name))
    for x in (weights, contrast, *depths):
        require(x["dataset"] == "musique" and x["training_only"] is True and
                x["runtime"] == weights["runtime"], "scope or runtime")
    require(weights["source"] == pins["audit76/episodes76.py"] and
            contrast["source"] == pins["audit73/contrast73.py"] and
            all(d["script"] == contrast["depth"] == pins["audit63/depth63.py"]
                for d in depths), "analysis provenance")
    return weights, contrast, depths


def arm(w, c, d):
    require(w["receipt"] == c["receipt"] == d["receipt"] and
            w["signal"] == d["signal"], "misaligned receipt")
    s, t, u = w["stats"], c["counts"], d["summary"]
    require((s["episodes"], s["questions"], s["per_question"]) == (512, 128, 4)
            and s["roots"] == u["roots"], "denominator mismatch")
    h, r = s["hard_deep"], s["rd_deep"]
    require(h == t["deep"] and r == t["deep_rd"] == u["hard_to_rd"]["deep__deep"]["roots"],
            "depth mismatch")
    for mode, n in (("hard", h), ("rd", r)):
        deep = u[mode]["deep"]["counts"]
        require(deep["roots"] == deep["visible_changed"] ==
                u[mode]["all"]["counts"]["board_changed"] == n, "board visibility")
    # Depth63 counts changed insertion SLOT SETS. Replay without any inserted
    # duplicate exactly reproduces hard deletion by induction on waves.
    # With any insertion it necessarily differs (new slot). Thus insertion
    # presence is identical across depths on RD-deep roots. On hard-only
    # deep roots R1=RD, requiring an insertion at BOTH depths, since otherwise
    # H1=EWR. Hence the two cross-admission mismatches coincide pointwise.
    # Equal marginal counts alone would not prove this.
    require(deep["changed_insertions"] == 0, "insertion sets changed with depth")
    m = r - t["same_one_board"]
    require(t["same_one_board"] == t["same_full_board"] and
            deep["one_inserted"] == deep["full_inserted"] >= m >= 0 and
            bool(m) == bool(deep["one_inserted"]), "inconsistent insertion support")
    H, R = (512*Q(s["event_mean"][k]) for k in ("hard_deep", "rd_deep"))
    return h, r, m, H, R, bound(h, r, m, H, R)


def report(weights, contrast, depths):
    expected = {f"{a}-s{i}" for i in range(1, 5) for a in ARMS}
    require(set(weights["runs"]) == set(contrast["runs"]) == expected and len(depths) == 4,
            "four arms and four seeds required")
    seeds = []
    caps = []
    for i, d in enumerate(depths, 1):
        names = sorted(f"{a}-s{i}" for a in ARMS)
        require(sorted(d["runs"]) == names, "depth arms")
        rows = [arm(weights["runs"][k], contrast["runs"][k], d["runs"][k]) for k in names]
        h, r, m, H, R, cap = map(sum, zip(*rows))
        caps.append(cap)
        n = h-r+m
        c = contrast["seeds"][i-1]
        p = d["pooled"]
        require(c["counts"]["deep"] == h and c["counts"]["deep_rd"] == r and
                p["hard_to_rd"]["deep__none"]["roots"] == h-r, "seed counts")
        # Teacher scores are NOT EM. Only the implication is used here:
        # identical boards at both depths force exact cancellation even for
        # a missing teacher input. If every candidate is unresolved, its
        # question count is therefore available directly.
        unresolved = c["counts"].get("interaction_unresolved", 0)
        uq = c["interaction_unresolved_questions"]
        q = p["rd"]["deep"]["questions"]["one_inserted"]
        q0 = p["hard_to_rd"]["deep__none"]["questions"]
        require(0 <= uq <= unresolved <= n and 0 <= q <= m and 0 <= q0 <= h-r, "question counts")
        lo, hi = max(q, q0, uq), min(q+q0, uq+n-unresolved)
        require(lo == hi, "candidate question count no longer identified")
        seeds.append(dict(seed=i, hard=h, rd=r, hard_only=h-r,
                          both_with_readmission=m, candidate_roots=n,
                          candidate_questions=lo, interaction_abs_cap=float(cap/2048)))
    s = weights["pooled"]
    N = s["episodes"]
    require((N, s["questions"], s["per_question"]) == (8192, 128, 64), "pooled denominator")
    for k in ("hard", "rd"):
        require(sum(z[k] for z in seeds) == s[k+"_deep"], "pooled depth count")
    q = [z["candidate_questions"] for z in seeds]
    return dict(scope="Fixed training exposure only. Conditional bounds, no re-answer outcomes.",
                conditions="Same target and same static input reuses the same answer per draw.",
                weights="Equal episodes, inner root mean, empty contributes zero.",
                episodes=N, empty=s["empty"], posted_roots=s["roots"], questions=s["questions"],
                hard_abs_cap=s["event_mean"]["hard_deep"], rd_abs_cap=s["event_mean"]["rd_deep"],
                candidate_roots=sum(z["candidate_roots"] for z in seeds),
                candidate_question_union_outer_bounds=[max(q), sum(q)],
                interaction_abs_cap=float(sum(caps)/N), by_seed=seeds)


if __name__ == "__main__":
    print(json.dumps(report(*load()), indent=2, allow_nan=False))
