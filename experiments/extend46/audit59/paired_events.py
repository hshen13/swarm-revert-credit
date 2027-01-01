"""Anonymous, post-seal relay depth diagnostics. Only NumPy, no model or data I/O.

One arm and one stopping protocol per independently pinned input. See the
synthetic fixture in test_paired_events.py. Inputs must be produced by a
trusted label-side projection after full branch, replay and static audits.
No text, labels, raw IDs, approximate span matching or final-answer outcomes.
All roles and variants are assigned before execution. Seeds are paired across
the same complete assignments. All repeated renderings of a world use the
same anonymous question. Table and codebook IDs denote shared resources.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import numpy as np

KINDS = ("exclusive", "same_title", "distinct_titles", "misleading", "unrelated")
SINGLE = ("drop_primary", "drop_backup", "drop_first_accepted")
BRANCHES = ("factual", "rerun", "sham", "drop_both", *SINGLE)
EVENTS = ("terminal", "mediator")  # Assigned readers at waves 3 and 2.
ROLES = ("primary", "backup", "mediator", "terminal")
STATES = ("correct", "other", "uncalled", "rejected", "malformed", "abstain")
METHODS = ("card", "one", "hard", "R0", "RD")
PAIRS = (("one", "hard"), ("hard", "RD"), ("R0", "RD"))
FIELDS = {"question", "table", "codebook", "kind", "variant", *ROLES}
PROTOCOLS = ("natural", "fixed_readout_w4")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def natural(x):
    return type(x) is int and x >= 0


def obj(x, fields):
    check(type(x) is dict and set(x) == set(fields), "unexpected or missing fields")


def _families(spec):
    # Transitive closure prevents separating any shared table OR codebook.
    parents = {q: q for q in spec}

    def root(q):
        while parents[q] != q:
            parents[q] = parents[parents[q]]
            q = parents[q]
        return q

    seen = {}
    for q, resources in spec.items():
        for key in enumerate(resources):
            a, b = root(q), root(seen.setdefault(key, q))
            parents[max(a, b)] = min(a, b)
    return {q: root(q) for q in sorted(spec)}


def _plan(plan):
    obj(plan, {"protocol", "seeds", "assignments"})
    p, seeds, rows = plan["protocol"], plan["seeds"], plan["assignments"]
    check(p in PROTOCOLS and type(seeds) is list and seeds and all(map(natural, seeds))
          and len(set(seeds)) == len(seeds), "incomplete protocol or seed inventory")
    check(type(rows) is list and rows, "empty assignment frame")
    seen, worlds, kinds = set(), {}, defaultdict(set)
    for a in rows:
        obj(a, FIELDS)
        check(a["kind"] in KINDS and all(natural(a[k]) for k in FIELDS - {"kind"}),
              "nonanonymous assignment")
        q, kind = a["question"], a["kind"]
        resources = (a["table"], a["codebook"])
        check(worlds.setdefault(q, resources) == resources, "question crosses table or codebook")
        roles = [a[k] for k in ROLES]
        check(len(set(roles)) == 4 and max(roles) < 16, "invalid reader rotation")
        idx = q, kind, a["variant"]
        check(idx not in seen, "repeated question-condition variant")
        seen.add(idx)
        kinds[q].add(kind)
    check(all(k == set(KINDS) for k in kinds.values()), "questions not paired across five conditions")
    return _families(worlds)


def _validate(a, r, protocol, seed):
    obj(r, FIELDS | {"seed", "protocol", "posted", "actual", "static"})
    check(natural(r["seed"]) and r["seed"] == seed and r["protocol"] == protocol
          and digest({k: r[k] for k in FIELDS}) == digest(a), "assignment or seed mismatch")
    pair = [a["primary"], a["backup"]]
    flags = r["posted"]
    check(type(flags) is list and len(flags) == 2 and all(type(x) is bool for x in flags),
          "two factual source post flags required")
    posted = sorted(k for k, v in zip(pair, flags) if v)
    mask = dict(drop_primary=pair[:1], drop_backup=pair[1:], drop_both=sorted(pair),
                drop_first_accepted=posted[:1])
    actual, static = r["actual"], r["static"]
    obj(actual, BRANCHES)
    obj(static, SINGLE)
    for b, obs in actual.items():
        obj(obs, {"suppressed", "early_stop", *EVENTS})
        check(type(obs["suppressed"]) is list and all(map(natural, obs["suppressed"]))
              and obs["suppressed"] == mask.get(b, []), "incorrect suppression")
        check(all(obs[role] in STATES for role in EVENTS) and type(obs["early_stop"]) is bool
              and (not obs["early_stop"] or protocol == "natural" and obs["terminal"] == "uncalled"),
              "bad event or stop status")
    match = "sham" if not posted else SINGLE[pair.index(posted[0])]
    root = {}
    for branch in SINGLE:
        root[branch] = bool(set(mask[branch]).intersection(posted))
        obj(static[branch], METHODS)
        for method, roles in static[branch].items():
            obj(roles, EVENTS)
            for role, pred in roles.items():
                obj(pred, {"correct", "retained"})
                check(all(type(x) is bool for x in pred.values()), "binary indicators required")
                state = actual["factual"][role]
                original = state in ("correct", "other")
                retained = pred["retained"]
                if not root[branch] or method in ("card", "R0") or (method == "one" and role == "terminal"):
                    check(retained == original, "wrong original-post retention")
                if retained:
                    check(original and pred["correct"] == (state == "correct"), "changed retained value")
                elif original or method in ("card", "one", "hard") or not root[branch]:
                    check(not pred["correct"], "impossible static event")
        for role in EVENTS:
            v = {m: static[branch][m][role]["retained"] for m in METHODS}
            check(v["hard"] <= v["one"] and v["hard"] <= v["RD"] and
                  (role != "mediator" or v["hard"] == v["one"]), "invalid survivor ordering")
    if posted:
        check(static[match] == static["drop_first_accepted"], "identical masks predict differently")
    return root, match


def _measure(r, root, match):
    """Compute differences inside the original pair, never on marginal subsets."""
    out = {}
    for b in SINGLE:
        out[b + ".eligible"] = int(root[b])
    for role in EVENTS:
        Y = {b: x[role] == "correct" for b, x in r["actual"].items()}
        for b, obs in r["actual"].items():
            for state in STATES:
                out[f"{role}.{b}.{state}"] = int(obs[role] == state)
            out[b + ".early_stop"] = int(obs["early_stop"])
        for label, a, b in (("rerun", "factual", "rerun"), ("sham", "factual", "sham"),
                            ("same_mask", "drop_first_accepted", match)):
            out[f"{role}.repeat.{label}.disagreement"] = int(Y[a] != Y[b])
        for b in SINGLE:
            y = Y[b]
            prefix = f"{role}.{b}."
            error = {}
            for m in METHODS:
                pred = r["static"][b][m][role]
                h = pred["correct"]
                error[m] = int(h != y)
                for name, val in dict(wrong=error[m], false_keep=h and not y, false_loss=y and not h,
                                      retained=pred["retained"], predicted=h).items():
                    out[prefix + m + "." + name] = int(val)
            for left, right in PAIRS:
                key = prefix + left + "_vs_" + right
                gap = error[left] - error[right]
                out[key + ".gain"] = gap
                out[key + ".disagreement"] = abs(gap)
    return out


def _intervals(cluster_sums, counts, draws, rng_seed):
    """Percentile intervals. Resample whole families with the same draws in every cell."""
    n = len(counts)
    if n == 1:
        return None
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    samples = np.empty((draws, cluster_sums.shape[1]))
    for i in range(0, draws, 256):
        m = min(256, draws-i)
        idx = rng.integers(n, size=(m, n))
        weights = np.zeros((m, n), dtype=float)
        np.add.at(weights, (np.arange(m)[:, None], idx), 1.)
        samples[i:i+m] = (weights @ cluster_sums) / (weights @ counts)[:, None]
    return np.quantile(samples, [.025, .975], axis=0, method="linear").T.tolist()


def _pool(sums, repetitions, families, draws, rng_seed):
    # Every seed covers every rendering, so averaging all seed x rendering
    # rows within each question is exactly a mean of equal-weighted seed means.
    qids = list(families)
    cols = list(sums[qids[0]])
    qmeans = np.asarray([[sums[q][k] / repetitions[q] for k in cols] for q in qids])
    means = dict(zip(cols, qmeans.mean(axis=0).tolist()))
    focus = [i for i, k in enumerate(cols) if k.endswith((".gain", ".disagreement"))]
    names = [cols[i] for i in focus]
    distinct = sorted(set(families.values()))
    codes = {g: i for i, g in enumerate(distinct)}
    groups = np.array([codes[families[q]] for q in qids])
    counts = np.bincount(groups)
    total = np.zeros((len(counts), len(focus)))
    np.add.at(total, groups, qmeans[:, focus])
    ci = _intervals(total, counts, draws, rng_seed)
    intervals = dict(zip(names, ci)) if ci is not None else dict.fromkeys(names)
    for k in names:
        if k.endswith(".gain"):
            check(abs(means[k]) <= means[k[:-5] + ".disagreement"] + 1e-12, "invalid paired gain")
    raw = Counter()
    for q in qids:
        raw.update(sums[q])
    return dict(assigned=sum(repetitions.values()), questions=len(qids), clusters=len(distinct),
                counts=dict(raw), rates=means, ci95=intervals,
                no_discrimination=[k[:-13] for k in names if k.endswith(".disagreement")
                                   and ".repeat." not in k and raw[k] == 0])


def summarize(plan, rows, *, plan_pin, rows_pin, draws, rng_seed):
    """Return separate all-assigned reports for each kind, each seed and pooled.

    plan = {protocol, seeds, assignments}; rows in seed-major assignment order.
    IDs and per-row roles must repeat exactly. posted is [primary, backup].
    actual contains all seven branches with suppressed, early_stop and both
    status strings. static contains the three singleton masks, each with five
    methods and two roles. correct means an accepted normalized whole-value
    match at the assigned wave and slot. retained refers to the original post.
    """
    check(natural(draws) and draws >= 2 and natural(rng_seed), "bad bootstrap specification")
    check(digest(plan) == plan_pin and digest(rows) == rows_pin, "changed plan or event archive")
    families = _plan(plan)
    seeds, frame = plan["seeds"], plan["assignments"]
    check(type(rows) is list and len(rows) == len(seeds)*len(frame), "incomplete records")
    sums = defaultdict(lambda: defaultdict(Counter))
    reps = defaultdict(Counter)
    for j, s in enumerate(seeds):
        for i, a in enumerate(frame):
            r = rows[j*len(frame)+i]
            stats = _measure(r, *_validate(a, r, plan["protocol"], s))
            for key in ((a["kind"], s), (a["kind"], None)):
                sums[key][a["question"]].update(stats)
                reps[key][a["question"]] += 1

    def group(k, s):
        return _pool(sums[k, s], reps[k, s], families, draws, rng_seed)

    return dict(protocol=plan["protocol"], assigned=len(rows), seeds=seeds.copy(),
                bootstrap=dict(draws=draws, seed=rng_seed, generator="PCG64", numpy=np.__version__,
                               unit="joint table/codebook component", interval="pointwise percentile 95%"),
                by_kind={k: dict(pooled=group(k, None), by_seed={str(s): group(k, s) for s in seeds})
                         for k in KINDS},
                notes=["Counts are raw. Rates average variants and seeds within question, then questions.",
                       "Gain is left minus right error. Positive favors right. All denominators include nonposts.",
                       "Same-mask repeat compares first accepted to the corresponding source or sham if empty.",
                       "No repeat disagreement is subtracted. A single cluster yields no interval.",
                       "Exploratory, conditional on the assigned seeds. No adjusted inference or quality claim."])
