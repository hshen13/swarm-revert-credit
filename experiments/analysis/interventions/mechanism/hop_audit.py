"""Post hoc MuSiQue diagnostics. Read anonymous arrays, write only to stdout."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPLICATION = HERE.parents[1]
INPUTS = {
    "followup/observations.json": "eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac",
    "followup/code/swarm/ours_a13_relay.py": "4498b7efe2aaf9e4df33f3a8a0002e199cf0b1ad70ed830c8e37cf893cfdce01",
    "followup/evidence/cascades.json": "6736dcc485451876eb68741f4ef2f77d61c034872dffdcff6a6629a213cfe0b4",
    "exploratory/outcomes.json": "3dbb75f086fbad3304c4f07a0e6f407fda6eaeae6fe2d0d8d5588e75782ab1a4",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pct(value):
    return round(100 * float(value), 6)


def paired(d, groups=None, legacy=False):
    """Rows are matched rollout seeds, columns are questions. Exact integer sums."""
    nseeds, n = d.shape
    total = d.sum(axis=0)
    rng = np.random.Generator(np.random.PCG64(20261207 if legacy else 20261221))
    if groups is None:
        idx = rng.integers(n, size=(10000, n), dtype=np.int32 if legacy else np.int64)
        reps = total[idx].sum(axis=1) / (nseeds * n)
    else:
        keys = np.unique(groups)
        sizes = np.array([(groups == k).sum() for k in keys])
        sums = np.array([total[groups == k].sum() for k in keys])
        idx = rng.integers(len(keys), size=(10000, len(keys)), dtype=np.int64)
        reps = sums[idx].sum(axis=1) / (nseeds * sizes[idx].sum(axis=1))
    return [pct(d.mean()), *map(pct, np.quantile(reps, [.025, .975], method="linear"))]


def arm_arrays(runs, arm):
    rows = [runs[f"{arm}-s{j}"] for j in (1, 2, 3)]

    def col(key):
        a = np.array([[r[key] for r in run] for run in rows], dtype=np.int64)
        check(a.shape == (3, 300), "unexpected seed or question count")
        return a

    readers = col("reader_calls")
    answers = col("calls") - readers
    # The pinned relay asks before allowing the third and fourth reader waves.
    # The first answer is forced earlier if no reader is eligible for wave 2.
    depth = np.where(readers == 16, 1, answers + 1)
    check(np.all((answers >= 1) & (answers <= 3)), "unexpected answer-call count")
    check(np.all((readers != 16) | (answers == 1)), "inconsistent one-wave stop")
    check(np.all((readers >= 15 + depth) & (readers <= 16 * depth)), "inconsistent relay")
    exact = col("exact_first_wave")
    hop = col("hop_first_wave")
    em = col("em")
    check(np.all((exact >= 0) & (exact <= depth) & (hop >= 0) & (hop <= depth)), "impossible card")
    check(np.isin(em, [0, 1]).all(), "invalid EM")
    return {"exact": exact, "hop": hop, "em": em, "depth": depth}


def indicators(a):
    return {"first": a["exact"] == 1, "later": a["exact"] >= 2,
            "final": a["exact"] > 0, "em": a["em"], "hop_later": a["hop"] >= 2}


def arm_summary(a):
    scores = indicators(a)
    n = a["em"].size
    present = scores["first"]
    new = scores["later"]
    missing = int((~present).sum())
    counts = [int((a["em"] * m).sum()) for m in (present, new, a["exact"] == 0)]
    check(sum(counts) == int(a["em"].sum()), "EM decomposition")
    return {
        "episodes": n,
        "reader_depth_1_to_4": np.bincount(a["depth"].ravel(), minlength=5)[1:].tolist(),
        "exact_absent_then_w1_to_w4": np.bincount(a["exact"].ravel(), minlength=5).tolist(),
        "last_hop_absent_then_w1_to_w4": np.bincount(a["hop"].ravel(), minlength=5).tolist(),
        "correct_by_first_later_absent": counts,
        "percent": {name: pct(v.mean()) for name, v in scores.items()},
        "later_among_first_misses_percent": pct(new.sum() / missing) if missing else None,
    }


def stratum(mask, clusters, arms):
    groups = clusters[mask]
    current = {k: {t: x[:, mask] for t, x in arm.items()} for k, arm in arms.items()}
    s, c = [indicators(current[key]) for key in ("S", "F-CS")]
    delta = {k: s[k].astype(np.int64) - c[k] for k in s}
    return {
        "n": int(mask.sum()), "represented_support_components": len(set(groups)),
        "largest_component_in_stratum": max(Counter(groups).values()),
        "arms": {k: arm_summary(a) for k, a in current.items()},
        "S_minus_card_pp": {k: paired(x) for k, x in delta.items()},
        "S_minus_card_cluster_pp": {k: paired(x, groups) for k, x in delta.items()},
        "S_minus_group_em_pp": paired(s["em"] - current["F-GS"]["em"]),
    }


def old_comparison(old, method):
    names = [method + tag for tag in ("", "-s2", "-s3")]
    before = [old[key + "/w1"] for key in names]
    after = [old[key] for key in names]

    def col(rows, field):
        return np.array([row[field] for row in rows], dtype=np.int64)

    left, right = col(after, "em"), col(before, "em")
    check(left.shape == right.shape == (3, 300), "legacy comparison")
    disagree = (col(after, "exact") == 1) != (col(before, "exact") == 1)
    return {"one_wave_em_percent": pct(right.mean()), "all_waves_em_percent": pct(left.mean()),
            "all_minus_one_pp": paired(left - right, legacy=True),
            "changed_first_exact_indicator": int(disagree.sum())}


def compute(root=REPLICATION):
    for name, digest in INPUTS.items():
        check(sha256((root / name).read_bytes()).hexdigest() == digest, "unexpected file " + name)
    data = json.loads((root / "followup/observations.json").read_bytes())
    old = json.loads((root / "exploratory/outcomes.json").read_bytes())["held"]
    cascades = json.loads((root / "followup/evidence/cascades.json").read_bytes())
    hops, clusters = np.array(data["hops"]), np.array(data["clusters"])
    check(Counter(hops) == {2: 156, 3: 94, 4: 50} and len(set(clusters)) == 164, "strata")
    arms = {k: arm_arrays(data["runs"], k) for k in ("S", "F-CS", "F-GS")}
    strata = {str(h): stratum(hops == h, clusters, arms) for h in (2, 3, 4)}
    strata["all"] = stratum(hops > 0, clusters, arms)
    for method in ("S", "F-CS"):
        for name, number in cascades[method].items():
            check(number == sum(cascades[f"{method}-s{i}"][name] for i in (1, 2, 3)), "edit counts")
    return {
        "scope": "Post hoc. Intervals are pointwise and conditional on the fitted seeds.",
        "intervals": "[difference, lower, upper] in pp, paired within question, 10000 percentile draws",
        "inputs_sha256": INPUTS,
        "held_out_by_hops": strata,
        "training_edits": {k: cascades[k] for k in ("S", "F-CS")},
        "legacy_M300_evaluation_depth": {k: old_comparison(old, k) for k in ("W1-S", "F-CS")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=REPLICATION)
    p.add_argument("--verify", action="store_true", help="compare with the stored small summary")
    args = p.parse_args()
    report = compute(args.root)
    if args.verify:
        check(report == json.loads((HERE / "hop_summary.json").read_bytes()), "summary mismatch")
        print("Validated stratified scores, paired intervals, relay depths and archive controls.")
    else:
        print(json.dumps(report, ensure_ascii=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
