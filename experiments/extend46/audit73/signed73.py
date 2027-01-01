"""Read-only audit of three accepted MuSiQue seeds' static reader-credit deltas.

Run python -B audit73/signed73.py. No inference, training records or scores
for individual examples are read. Hash roots bind the nested input digests.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACROSS = "96f809a0063bd683cd882c3098416e495f265c67e9b292ca0681f090c0887cae"
SEEDS = (
    ("audit65/summary.json", "2ef91757666e8c951d3d86bbfb725beef9e82ffa73c2e2ffd5aa52be218b63b4"),
    ("audit69/seed2.json", "f22a4af1d7eb249ce2e98379c547490079142fbfa2c0f5f8931b5cc58b4e1273"),
    ("audit72/seed3.json", "647b64955a8b4b1e8154f4e83bda5e4d06aca0f8fe09984fb2765683d00eb881"),
)
ARMS = ("F-CS", "S", "R0", "RD")
X, Y, I = LABELS = ("S_vs_FCS", "RD_vs_R0", "interaction")
THRESHOLD = .001
EPS = 1e-10


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, pin):
    data = (ROOT / path).read_bytes()
    check(sha256(data).hexdigest() == pin, path)
    return json.loads(data)


def valid(row, roots):
    n, g = row["changed"], row["gt_1em3"]
    q, t = row["affected_questions"], row["affected_rollouts"]
    m, s = row["sum_abs"], row["sum_signed"]
    check(all(type(i) is int for i in (n, g, q, t, roots)), "integer count")
    check(0 <= g <= n <= roots and 0 <= q <= 16 and q <= t <= min(n, 4*q)
          and bool(n) == bool(q), "event counts")
    check(isfinite(m) and isfinite(s) and m >= 0 and abs(s) <= m + EPS
          and bool(m) == bool(n) and m + EPS >= g*THRESHOLD
          and (g or m <= n*THRESHOLD + EPS), "event magnitudes")


def verify_head(seed, arm, pin, runtime):
    head = f"{arm}-s{seed}"
    signal = read(f"evidence/audit62/signal-musique-{head}.json", pin["signal"])
    dec = read(f"evidence/audit51/decomp-musique-{head}.json", signal["decomp"])
    check(signal["receipt"] == pin["receipt"] and signal["head"] == head and
          signal["runtime"] == runtime and signal["dataset"] == "musique" and
          signal["training_only"] is True and signal["questions"] == 128 and
          signal["rollouts"] == 512 and len(signal["steps"]) == signal["updates"] ==
          len(dec["steps"]) == 8, head)
    cells = []
    for i, (step, d) in enumerate(zip(signal["steps"], dec["steps"]), 1):
        raw = read(f"evidence/audit50/shadow-musique-{head}-{i}.json", step["shadow"])
        check(raw["step"] == step["step"] == d["step"] == i and raw["head"] == head
              and raw["source"] == step["summary"] and d["shadow"] == step["shadow"]
              and raw["union_sha256"] == step["union_sha256"] and raw["runtime"] == runtime
              and raw["training_only"] is True, f"step {head}/{i}")
        dc, c = d["counts"], raw["contrasts"]
        check(all(dc[k] == n for k, n in raw["counts"].items()), "decomposition")
        for key in LABELS:
            valid(c[key], dc["roots"])
        check(abs(c[Y]["sum_signed"] - c[X]["sum_signed"] - c[I]["sum_signed"]) < EPS
              and abs(c[Y]["sum_abs"] - c[X]["sum_abs"]) <= c[I]["sum_abs"] + EPS
              and dc.get("positive", 0) + dc.get("negative", 0) == c[I]["changed"],
              "interaction identity")
        cells.append(dict(step=i, counts=dc, stats=c, union=step["union_sha256"]))
    all_ = signal["strata"]["all"]
    for key in LABELS:
        row = all_["contrasts"][key]
        for k, value in row.items():
            check(abs(fsum(r["stats"][key][k] for r in cells) - value) < EPS, key + "/" + k)
        check(all_["questions"][key+"_changed"] == row["affected_questions"] and
              all_["counts"][key+"_gt_1em3"] == row["gt_1em3"] and
              all_["counts"][key+"_changed"] == row["changed"], "questions/roots")
    for k, target in (("roots", "roots"), ("hard_sign_flips", "hard_sign_flips"),
                      ("repaired_sign_flips", "repaired_sign_flips"),
                      ("positive", "interaction_positive"), ("negative", "interaction_negative")):
        check(sum(r["counts"].get(k, 0) for r in cells) == all_["counts"][target], target)
    return cells, signal["strata"]


def combine(runs, first_once):
    check(len(runs) == 4 and all(len(r) == 8 and r[0] == runs[0][0] for r in runs),
          "unequal shared first batch")
    return [cell for n, run in enumerate(runs) for cell in run[int(bool(first_once and n)):]]


def load():
    a = read("evidence/audit69/across-musique-through-s3.json", ACROSS)
    check(a["seeds"] == [1, 2, 3], "seed scope")
    groups = []
    for seed, (path, pin) in enumerate(SEEDS, 1):
        summary = read(path, pin)
        if seed > 1:
            check(summary["status"] == "checked" and summary["seed"] == seed
                  and not summary["missing"], "incomplete seed")
            summary = summary["summary"]
        overlap = read(f"evidence/audit62/overlap-musique-4-s{seed}.json",
                       a["overlap_pins"][seed-1])
        runs, strata = zip(*(verify_head(seed, arm, overlap["runs"][f"{arm}-s{seed}"],
                                        a["runtime"]) for arm in ARMS))
        counts = Counter()
        for features in strata:
            counts.update(features["all"]["counts"])
        check(dict(counts) == summary["partition"]["all"], "accepted totals")
        first = a["first"][seed-1]
        c = combine(runs, True)[0]
        check(c["counts"]["roots"] == first["roots"] and
              [c["stats"][k]["changed"] for k in LABELS] ==
              [first[x] for x in ("changed_x", "changed_y", "different")], "first")
        groups.append((runs, strata))
    return groups, a["questions"]


def share(x, total):
    return x/total if total else None


def mass_bound(parts):
    """Top m units occupy at most m distinct containers.

    A nonzero root belongs to one arm x seed x update x delta sign. A question, including
    all repeats, belongs to one update index (credit_signal.py:246-247).
    The largest containers give a conservative bound, not a top-unit estimate.
    """
    ranked = sorted(parts, reverse=True)
    total = fsum(ranked)
    if not total:
        return dict(max_share_upper=None, units_needed_for_half_lower=None)
    least = next(i for i in range(1, len(ranked)+1) if fsum(ranked[:i])+EPS >= total/2)
    return dict(max_share_upper=min(1., (ranked[0]+EPS)/total), units_needed_for_half_lower=least)


def contrast(cells, key):
    rows = [cell["stats"][key] for cell in cells]
    n = sum(r["changed"] for r in rows)
    g = sum(r["gt_1em3"] for r in rows)
    m = fsum(r["sum_abs"] for r in rows)
    s = fsum(r["sum_signed"] for r in rows)
    tiny = fsum(min(r["sum_abs"], THRESHOLD*(r["changed"]-r["gt_1em3"])) for r in rows)
    # Use the two sign bins inside each batch for a root-level bound.
    # Different repeats of the same question can carry opposite signs.
    bins = [[max(0., (r["sum_abs"] + sign*r["sum_signed"])/2) for r in rows]
            for sign in (1,-1)]
    by_step = defaultdict(list)
    for cell, r in zip(cells, rows):
        by_step[cell["step"]].append(r)
    blocks = [(fsum(r["sum_abs"] for r in b), fsum(r["sum_signed"] for r in b))
              for b in by_step.values()]
    # Removing a question can remove no more positive or negative mass
    # than the corresponding total in its entire update block.
    drop = [s-max((a+b)/2 for a,b in blocks)-EPS, s+max((a-b)/2 for a,b in blocks)+EPS]
    out = dict(changed=n, gt_1em3=g, sum_abs=m, sum_signed=s,
               positive_mass=max(0., (m+s)/2), negative_mass=max(0., (m-s)/2),
               small_mass_upper=tiny, gt_1em3_abs_share_lower=share(max(0., m-tiny-EPS),m),
               gt_1em3_signed_sum_interval=[s-tiny-EPS, s+tiny+EPS],
               root_event=mass_bound(bins[0]+bins[1]),
               question=mass_bound(a for a,b in blocks),
               signed_sum_after_any_one_question_removed=drop)
    if key == I:
        out.update({k:sum(r["counts"].get(k,0) for r in cells) for k in ("positive","negative")})
    else:
        k = "hard_sign_flips" if key == X else "repaired_sign_flips"
        pos, neg = [sum(v>EPS for v in b) for b in bins]
        out["positive_delta_count_bounds"] = [pos,n-neg]
        out["negative_delta_count_bounds"] = [neg,n-pos]
        out["within_pair_credit_sign_reversals"] = sum(r["counts"][k] for r in cells)
    return out


def coverage(cells, strata, key, exact):
    # Per block, q distinct questions with any change. Each of the n-g
    # small events can explain at most one of them without a larger event.
    blocks = defaultdict(list)
    for cell in cells:
        row = cell["stats"][key]
        q, n, g = (row[k] for k in ("affected_questions","changed","gt_1em3"))
        blocks[cell["step"]].append((q, max(int(g>0),q-n+g), min(g,q)))
    qlo = sum(max(x[0] for x in b) for b in blocks.values())
    qhi = sum(min(16,sum(x[0] for x in b)) for b in blocks.values())
    if exact is not None:
        check(qlo <= exact <= qhi, "question overlap")
        qlo = qhi = exact
    margins = [z["all"]["questions"][key+"_gt_1em3"] for z in strata]
    glo = max(max(margins),sum(max(x[1] for x in b) for b in blocks.values()))
    ghi = min(qhi,sum(margins),sum(min(16,sum(x[2] for x in b)) for b in blocks.values()))
    check(0 <= glo <= ghi <= qhi <= 128, "threshold coverage")
    return dict(denominator=128, changed_bounds=[qlo,qhi], changed_exact=exact,
                gt_1em3_bounds=[glo,ghi])


def aggregate(cells):
    return dict(batches=len(cells), roots=sum(c["counts"]["roots"] for c in cells),
                contrasts={k:contrast(cells,k) for k in LABELS})


def summarize(groups, questions, seed=None):
    raw = [c for runs,_ in groups for c in combine(runs,False)]
    once = [c for runs,_ in groups for c in combine(runs,True)]
    strata = [z for _,ss in groups for z in ss]
    pooled = aggregate(raw)
    single = aggregate(once)
    support = {}
    for key,metric in ((X,None),(Y,"recursive"),(I,"interaction")):
        hist = (questions[metric]["per_seed"][seed-1] if seed else
                questions[metric]["number_of_seeds"]) if metric else None
        if hist:
            check(sum(hist)==128, "coverage histogram")
        support[key] = coverage(once,strata,key,128-hist[0] if hist else None)
    # If X is nonzero either Y or Y-X is nonzero, and vice versa.
    x, y, i = [support[k]["changed_bounds"] for k in LABELS]
    x[0], x[1] = max(x[0], y[0]-i[1]), min(x[1], y[1]+i[1])
    check(x[0] <= x[1], "union bound")
    support[X]["gt_1em3_bounds"][1] = min(x[1], support[X]["gt_1em3_bounds"][1])
    subsets = {}
    for name in ("deep","any_rescue"):
        part = [z[name] for z in strata]
        item = dict(roots=sum(z["counts"].get("roots",0) for z in part))
        for key in LABELS:
            rows = [z["contrasts"][key] for z in part]
            m = fsum(r["sum_abs"] for r in rows)
            item[key] = dict(sum_abs=m, sum_signed=fsum(r["sum_signed"] for r in rows),
                             changed=sum(r["changed"] for r in rows),
                             gt_1em3=sum(r["gt_1em3"] for r in rows),
                             abs_mass_share=share(m, pooled["contrasts"][key]["sum_abs"]))
        subsets[name] = item
    return dict(all_batches=pooled, shared_first_once=single,
                distinct_questions_both_conventions=support,
                overlapping_subsets_all_batches_only=subsets)


def report():
    groups, questions = load()
    return dict(scope="MuSiQue training only. Static credits at posted roots. No EM or optimizer effect.",
                convention="Per seed the first update is shared. Later updates are counted as observations, not independent samples.",
                units="Mass sums are root weighted. Question coverage counts distinct questions. Bounds use the same fixed 8 x 16 partition.",
                signs="I=Y-X. Positive and negative mass are magnitudes. Pair sign reversals do not count positive deltas.",
                threshold="Strict absolute difference >0.001. Subset masses overlap. No deduplicated subset attribution.",
                pooled=summarize(groups,questions),
                seeds={str(i):summarize([g],questions,i) for i,g in enumerate(groups,1)})


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2))

