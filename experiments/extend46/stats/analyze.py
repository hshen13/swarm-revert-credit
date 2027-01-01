"""Four-team paired readout analysis. Offline Python 3.10+, NumPy 1.22+."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

N, K, REPS, SEED = 300, 164, 10000, 20261221
ARMS = ("F-GS", "F-CS", "S", "Posted")
SEEDS = (1, 2, 3)
PAIRS = (("S", "Posted"), ("F-CS", "Posted"), ("Posted", "F-GS"),
         ("S", "F-GS"), ("F-CS", "F-GS"), ("S", "F-CS"))
RULES = ("first", "recent", "random", "bm25")
CAPS = (1, 2, 4, 8)
GRID = tuple(product(RULES, CAPS))
BASIC = (("full", 0), ("empty", 0)) + GRID
REVERSE = (("head", 0), ("own", 0), ("firstwave", 0))
COMMON = ("full", "average", "attenuation")
KEYS = ("arm", "item", "seed", "rule", "k")
METRICS = ("cards", "available", "em", "f1", "prompt_tokens", "completion_tokens", "cut", "parsable")
OBS = METRICS[2:]
CLUSTER_SHA = "10c075662e200426e36036a3090c397b5484aa7bb2361d712096ed7146c7fc53"
STRICT_SHA = "65a2026c9dc66219e5e3fd7f66beac29db0361ac12a1df48f6bea82f09210982"
FULL_SHA = "24b070a805289c6b48837dc52bbf3a5460c87ca9054ac52d4e69f5a9efd20821"
BASE_SHA = "3f9e231db50cb13907d894b45cf7ea45283fb97a52af6a2d8afcbabfb9c647dd"


def digest(data):
    return sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def strict_mask():
    mask = json.loads(Path(__file__).with_name("strict.json").read_bytes())
    require(digest(mask) == STRICT_SHA and sum(mask) == 95, "strict subset changed")
    return np.asarray(mask, dtype=bool)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def clusters(values):
    require(isinstance(values, list) and len(values)==N and all(type(v) is int for v in values),
            "expected 300 integer support labels")
    digest = sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
    require(digest==CLUSTER_SHA, "support labels or held question order do not match release")
    freq = Counter(values)
    require(set(freq)==set(range(K)) and max(freq.values())==14 and
            sum(n==1 for n in freq.values())==121, "frozen support components changed")
    return np.asarray(values, dtype=np.int64)


def index(rows, reverse):
    """The order of input rows does not determine any statistic."""
    cells = BASIC + (REVERSE if reverse else ())
    total = len(cells)*len(ARMS)*len(SEEDS)*N
    require(isinstance(rows, list) and len(rows)==total, f"expected {total} rows")
    dims = (len(cells), len(ARMS), len(SEEDS), N)
    x = {key:np.empty(dims, dtype=np.float64 if key=="f1" else np.int64) for key in METRICS}
    seen = np.zeros(dims, dtype=bool)
    need = {"rule", "k", "arm", "seed", "item", *METRICS}
    for num,r in enumerate(rows):
        require(isinstance(r,dict) and need==r.keys(), f"missing field in row {num}")
        cell = r["rule"], r["k"]
        seed, item, arm = r["seed"], r["item"], r["arm"]
        require(type(cell[1]) is int and cell in cells and arm in ARMS and
                type(seed) is int and seed in SEEDS and type(item) is int and 0<=item<N,
                f"invalid experimental key at row {num}")
        ix = cells.index(cell), ARMS.index(arm), seed-1, item
        require(not seen[ix], f"duplicate experimental key at row {num}")
        seen[ix] = True
        for key in METRICS:
            value = r[key]
            if key=="f1":
                ok = type(value) in (bool,float,int) and 0<=value<=1 and math.isfinite(value)
            elif key in ("em","cut","parsable"):
                ok = type(value) in (bool,int,float) and value in (0,1)
            else:
                ok = type(value) is int and 0<=value<2**31
            require(ok, f"invalid {key} at row {num}")
            x[key][ix] = value
    require(seen.all(), "incomplete experimental grid")
    require(np.all(x["em"] <= x["parsable"]), "unparsable exact match")
    require(np.all(x["cards"] <= x["available"]), "display exceeds inventory")
    require(np.all(x["prompt_tokens"] > 0), "missing prompt")
    full = x["cards"][0]
    require(digest(full.tolist()) == FULL_SHA, "board lengths differ from the four frozen inventories")
    for i, (rule, k) in enumerate(cells):
        if rule == "head":
            source = x["cards"][i, 0, 0]
            require(digest(source.tolist()) == BASE_SHA, "base board lengths changed")
        else:
            source = full
        require(np.all(x["available"][i] == source), f"source lengths changed in {rule}")
        if rule != "firstwave":
            exp = np.minimum(k, full.min(axis=0)) if k else (0 if rule == "empty" else source)
            require(np.all(x["cards"][i] == exp), f"wrong count in {rule}/{k}")
    # Fixed-answerer controls must agree wherever their input cards are identical.
    for field in OBS:
        y = x[field][:len(BASIC)]
        c = x["cards"][:len(BASIC)]
        require(np.all((c != 0) | (y == y[1, 0, 0])), f"empty prompt discrepancy in {field}")
        require(np.all((c != full) | (y == y[0])), f"full prompt discrepancy in {field}")
        for i, (_, k) in enumerate(GRID, start=2):
            if k > 1:
                require(np.all((c[i] != c[i-1]) | (y[i] == y[i-1])), f"nested prompt discrepancy in {field}")
    return x, cells


def capacity(full):
    prior = full[:3].min(axis=0)
    current = full.min(axis=0)
    caps = []
    for k in CAPS:
        old, now = np.minimum(k, prior), np.minimum(k, current)
        caps.append(dict(k=k, n=now.size, prior_cards=int(old.sum()), cards=int(now.sum()),
                         changed=int((old != now).sum()), filled=int((now == k).sum()),
                         empty=int((now == 0).sum()),
                         retention_pct={a: 100*int(now.sum())/int(v.sum()) for a, v in zip(ARMS, full)}))
    return caps


def exact(sums):
    """Two-sided inclusive sign test of integer component sums, using arbitrary precision.

    For magnitudes w, assigning a minus to a subset gives sum(w) - 2*subset_sum.
    A nonzero absolute observation has two disjoint, equiprobable tails. Compute just
    one of them. Flipping a zero component has no effect on the fraction.
    """
    values = list(sums)
    require(all(isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_)) for x in values),
            "sign-flip inputs must be integer sums")
    weights = sorted(abs(int(v)) for v in values if v)
    target = abs(sum(map(int,values)))
    if target==0:
        return Fraction(1),len(weights)
    limit = (sum(weights)-target)//2
    ways = [1]+[0]*limit
    top = 0
    for w in weights:
        if w>limit:
            break
        top = min(top+w,limit)
        for j in range(top,w-1,-1):
            ways[j] += ways[j-w]
    return Fraction(sum(ways),1<<(len(weights)-1)),len(weights)


def holm(ps):
    require(all(0<=p<=1 for p in ps), "invalid probability")
    out = [None]*len(ps)
    running = Fraction(0)
    for rank,i in enumerate(sorted(range(len(ps)),key=ps.__getitem__)):
        running = min(Fraction(1),max(running,(len(ps)-rank)*ps[i]))
        out[i] = running
    return out


def resampling(labels, reps=REPS):
    """Use the same PCG64 draws for every contrast and keep unequal cluster sizes."""
    k = int(labels.max())+1
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(k,size=(reps,k),dtype=np.int64)
    w = np.zeros((reps,k),dtype=np.int64)
    np.add.at(w,(np.arange(reps)[:,None],draws),1)
    return w,w@np.bincount(labels,minlength=k)


class Design:
    """Resample all views, policies and seeds of each support component together."""
    def __init__(self, lab, mask):
        self.mask = mask
        _, self.labels, self.sizes = np.unique(lab[mask], return_inverse=True, return_counts=True)
        self.boot = resampling(self.labels)

    def info(self):
        return dict(n_questions=int(self.mask.sum()), n_clusters=len(self.sizes),
                    cluster_n=self.sizes.tolist())

    def estimate(self, diff):
        # diff has axes (readout, training seed, question). Zero differences count.
        require(diff.ndim == 3 and diff.shape[1:] == (3, N), "unpaired array")
        data = diff[:, :, self.mask]
        sums = np.zeros(len(self.sizes), dtype=np.int64)
        np.add.at(sums, self.labels, data.sum(axis=(0, 1)))
        weights, counts = self.boot
        draws = (weights @ sums) / (counts * data.shape[0] * data.shape[1])
        ci = np.quantile(draws, [.025, .975], method="linear") * 100
        return dict(em_pp=float(data.mean()*100), ci95=ci.tolist(),
                    em_pp_per_seed=(data.mean(axis=(0, 2))*100).tolist(),
                    em_numerator=int(sums.sum()), em_denominator=data.size,
                    em_cluster_sums=sums.tolist())


def stats(t):
    c, avail = t["cards"], t["available"]
    nonempty = avail > 0
    n = c.size
    return dict(n=n, correct=int(t["em"].sum()), em_pct=100*float(t["em"].mean()),
                f1_pct=100*float(t["f1"].mean()), cards_total=int(c.sum()),
                available_total=int(avail.sum()), cards_mean=float(c.mean()),
                available_mean=float(avail.mean()), empty_boards=int((c == 0).sum()),
                unchanged_boards=int((c == avail).sum()), nonempty_sources=int(nonempty.sum()),
                retention_pct=100*int(c.sum())/int(avail.sum()) if avail.sum() else None,
                mean_retention_nonempty_pct=100*float((c[nonempty]/avail[nonempty]).mean()) if nonempty.any() else None,
                prompt_tokens_total=int(t["prompt_tokens"].sum()),
                completion_tokens_total=int(t["completion_tokens"].sum()),
                prompt_tokens_mean=float(t["prompt_tokens"].mean()),
                completion_tokens_mean=float(t["completion_tokens"].mean()),
                cut=int(t["cut"].sum()), cut_pct=100*float(t["cut"].mean()),
                parsable=int(t["parsable"].sum()))


def describe(table, model, arm, rule, k, indices):
    h = ARMS.index(arm)
    t = {name: v[indices, h] for name, v in table.items()}
    per_seed = [dict(seed=s, **stats({name: v[:, s-1] for name, v in t.items()})) for s in SEEDS]
    return dict(answerer=model, arm=arm, rule=rule, k=k, **stats(t), per_seed=per_seed)


def adjusted(rows, field):
    ps = holm([Fraction(r["exact_p"]) for r in rows])
    for row, p in zip(rows, ps, strict=True):
        row[field] = float(p)
        row[field+"_exact"] = str(p)


def contrast(t, cells, rule, k, a, b, field):
    v = t[field]
    gap = v[:, ARMS.index(a)] - v[:, ARMS.index(b)]
    if rule in ("average", "attenuation"):
        grid = gap[2:len(BASIC)]
        return grid if rule == "average" else gap[0] - grid
    if rule == "transfer":
        return (gap[0] - gap[cells.index(("head", 0))])[None]
    if rule == "by_cap":
        return gap[[cells.index((r, k)) for r in RULES]]
    return gap[cells.index((rule, k))][None]


def summarize(model, views, rule, k, a, b, design, strict, with_test):
    def value(field):
        diff = contrast(*views[0], rule, k, a, b, field)
        if len(views) == 2:
            diff = diff - contrast(*views[1], rule, k, a, b, field)
        return diff
    d = value("em")
    row = dict(answerer=model, left=a, right=b, rule=rule, k=k,
               f1_pp=100*float(value("f1").mean()), **design.estimate(d))
    if rule in COMMON + ("head", "transfer"):
        row["strict"] = strict.estimate(d)
    if with_test:
        p, n = exact(row["em_cluster_sums"])
        row.update(nonzero_clusters=n, exact_p=str(p), p_two_sided=float(p))
    return row

def analyze(main, extra=None, fixed_only=False):
    def load(data, reverse):
        require(type(data) is dict and data.keys() == {"clusters","rows"}, "expected only clusters and rows")
        lab = clusters(data["clusters"])
        return lab, index(data["rows"], reverse)
    lab, first = load(main, not fixed_only)
    models = {"main": first}
    if extra is not None:
        other_lab, other = load(extra, False)
        require(np.array_equal(lab, other_lab), "model cluster mismatch")
        for f in ("available", "cards"):
            require(np.array_equal(first[0][f][:len(BASIC)], other[0][f]), "model inventory mismatch")
        models["extra"] = other
    design, strict = Design(lab, np.ones(N, dtype=bool)), Design(lab, strict_mask())
    require(len(strict.sizes) == 79, "strict mask clusters changed")
    families = {"primary": [], "by_cap": [], "grid": []}
    means, controls = [], []
    for model, (t, cells) in models.items():
        for arm in ARMS:
            for i, (rule, k) in enumerate(cells):
                means.append(describe(t, model, arm, rule, k, [i]))
            means.append(describe(t, model, arm, "average", None, list(range(2, len(BASIC)))))
            for k in CAPS:
                means.append(describe(t, model, arm, "by_cap", k, [cells.index((r,k)) for r in RULES]))
        reverse = len(cells) > len(BASIC)
        primary = list(COMMON) + (["head", "transfer"] if reverse else [])
        endpoints = dict(primary=[(r, 0 if r in ("full", "head") else None) for r in primary],
                         by_cap=[("by_cap", k) for k in CAPS], grid=GRID,
                         controls=[("empty", 0)] + ([("own", 0), ("firstwave", 0)] if reverse else []))
        for family, settings in endpoints.items():
            entries = [summarize(model, [(t, cells)], r, k, a, b, design, strict, family != "controls")
                       for r, k in settings for a, b in PAIRS]
            if family == "controls":
                controls.extend(entries)
            else:
                adjusted(entries, "p_within_model")
                families[family].extend(entries)
    if extra is not None:
        families["interaction"] = [
            summarize("extra_minus_main", [models["extra"], first], r, 0 if r == "full" else None,
                      a, b, design, strict, True) for r in COMMON for a,b in PAIRS]
    for rows in families.values():
        adjusted(rows, "p_holm")
    meta = dict(**design.info(), strict=strict.info(), primary_has_reverse=not fixed_only,
                arms=ARMS, seeds=SEEDS, pairs=PAIRS, rules=RULES, caps=CAPS,
                cluster_sha256=CLUSTER_SHA, inventory_sha256=FULL_SHA, strict_sha256=STRICT_SHA,
                models={name: view[0]["em"].size for name,view in models.items()},
                bootstrap_reps=REPS, bootstrap_seed=SEED, bootstrap_rng="PCG64",
                holm_families={name:len(rows) for name, rows in families.items()},
                tests="Two-sided exact inclusive sign flips on support-component EM sums. "
                      "p_holm pools all supplied answerers within each family. "
                      "p_within_model repeats adjustment inside one answerer. Controls and F1 are descriptive.",
                units="Left minus right in percentage points. Interactions are extra minus main gaps. "
                      "Intervals are pointwise cluster percentiles, conditional on the questions and fitted models.",
                retention="Ratio of total visible cards to total available cards. The separate mean over nonempty "
                          "sources gives equal weight to each nonempty inventory.",
                matching="min(k, all four full board lengths), within question and training seed. "
                         "average equally weights the 16 matched cells. by_cap averages the four rules per k. "
                         "attenuation is full minus average. transfer is full minus head.")
    return dict(design=meta, capacity=capacity(first[0]["cards"][0]), means=means, controls=controls, **families)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("--fixed-only", action="store_true", help="Main file has no reverse, own or first-wave controls.")
    p.add_argument("--extra", type=Path, help="Second fixed answerer on the same four inventories.")
    args = p.parse_args()
    sources = [args.metrics] + ([args.extra] if args.extra else [])
    paths = sources + [args.summary]
    require(len(set(f.resolve() for f in paths)) == len(paths), "paths must differ")
    payloads = [f.read_bytes() for f in sources]
    hashes = [sha256(x).hexdigest() for x in payloads]
    require(len(set(hashes)) == len(sources), "identical inputs supplied as different answerers")
    result = analyze(*(json.loads(x) for x in payloads), fixed_only=args.fixed_only)
    result["metrics_sha256"] = dict(zip(result["design"]["models"], hashes, strict=True))
    content = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if args.summary.exists():
        require(args.summary.read_bytes() == content, "existing summary differs; use a new output path")
    else:
        with args.summary.open("xb") as f:
            f.write(content)
    print("Verified", result["design"]["models"], "Holm tests", result["design"]["holm_families"])
    print("Summary SHA256", sha256(content).hexdigest())


if __name__ == "__main__":
    main()
