"""Offline post hoc analysis of MuSiQue EM by paired evaluation-time truncation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {
    "followup/observations.json": "eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac",
    "followup/statistics.json": "cceecf1b090a376b5d3bd4d57146d3b95dec7d202b5dd46d6c0043177fa9fd1b",
}
ARMS = {"S": "Revert Credit", "F-CS": "Card only", "F-GS": "Group"}
PAIRS = (("S", "F-GS"), ("F-CS", "F-GS"), ("S", "F-CS"))
N, K, REPS, SEED = 300, 3, 10000, 20261221


def check(value, message):
    if not value:
        raise ValueError(message)


def default_source():
    # Extracted release: posthoc/analysis_trunc/check_trunc.py
    root = HERE.parent.parent
    if (root / "followup/observations.json").is_file():
        return root
    # Working layout: analysis_trunc/ beside Upload/
    return HERE.parent / "Upload" / "03-Software.zip"


def inputs(source):
    if source.is_dir():
        blobs = {f: (source / f).read_bytes() for f in FILES}
    else:
        with ZipFile(source) as z:
            blobs = {f: z.read(f) for f in FILES}
    for name, blob in blobs.items():
        check(sha256(blob).hexdigest() == FILES[name], name + " failed checksum")
    return tuple(json.loads(blob) for blob in blobs.values())


def weights(labels):
    values, group = np.unique(labels, return_inverse=True)
    n = len(values)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(REPS, n))
    freq = np.zeros((REPS, n), dtype=np.int64)
    np.add.at(freq, (np.arange(REPS)[:, None], draws), 1)
    return freq[:, group]


def run_data(data, stats, arm):
    def field(key):
        x = np.array([[r[key] for r in data["runs"][f"{arm}-s{j}"]] for j in range(1, K+1)])
        check(x.shape == (K, N), "Unexpected shape for " + key)
        return x
    em, cut, count, valid = [field(k) for k in ("em", "cut", "cut_calls", "parsable")]
    check(np.isin(em, [0, 1]).all() and cut.dtype == valid.dtype == bool, "Invalid outcomes")
    check(np.array_equal(cut, count > 0) and ((0 <= count) & (count <= field("calls"))).all(),
          "Cut flag inconsistent with cut call count")
    check(np.all(em <= valid), "Unparsed correct answer")
    old = stats["runs"][arm]
    check(em.sum(1).tolist() == old["correct"] and cut.sum() == old["truncated_items"] and
          (~valid).sum() == old["unparsable_items"], "Failed to recover per-method totals")
    summary = dict(correct=int(em.sum()), truncated_episodes=int(cut.sum()),
                   truncated_calls=int(count.sum()), unparsed=int((~valid).sum()),
                   correct_by_seed=em.sum(1).tolist(), truncated_by_seed=cut.sum(1).tolist())
    return em, cut, summary


def pct(v):
    return [float(z) for z in np.quantile(100*v, [0.025, 0.975], method="linear")]


def estimates(mask, a, b, boot):
    # The unit of analysis is a question and training-seed pair.
    # All three paired outcomes for a question stay together in each draw.
    n_by_q = mask.sum(axis=0)
    net_by_q = ((a-b)*mask).sum(axis=0)
    pairs, delta = int(n_by_q.sum()), int(net_by_q.sum())
    check(pairs > 0, "Empty stratum in the original data")
    wins = int((mask & (a > b)).sum())
    losses = int((mask & (a < b)).sum())
    check(delta == wins-losses, "Paired count mismatch")
    record = dict(
        pairs=pairs, questions=int(mask.any(axis=0).sum()),
        correct_a=int(a[mask].sum()), correct_b=int(b[mask].sum()),
        only_a_correct=wins, only_b_correct=losses,
        both_correct=int((mask & (a == 1) & (b == 1)).sum()),
        both_wrong=int((mask & (a == 0) & (b == 0)).sum()),
        net_correct=delta, conditional_delta_pp=100*delta/pairs,
        contribution_to_full_delta_pp=100*delta/(N*K),
        pairs_by_seed=mask.sum(axis=1).tolist(),
        net_by_seed=((a-b)*mask).sum(axis=1).tolist())
    for name, w in boot.items():
        num, den = w @ net_by_q, w @ n_by_q
        nonempty = den > 0
        record[name] = dict(
            conditional_ci_pp=pct(num[nonempty] / den[nonempty]),
            nonempty_draws=int(nonempty.sum()),
            contribution_ci_pp=pct(num / (K*w.sum(axis=1))))
    return record


def audit(source):
    data, stats = inputs(source)
    check(len(data["clusters"]) == N and len(set(data["clusters"])) == 164, "Support clusters")
    boot = {"questions_bootstrap": weights(np.arange(N)),
            "support_bootstrap": weights(data["clusters"])}
    runs = {arm: run_data(data, stats, arm) for arm in ARMS}
    results = dict(
        design="Post hoc stratification on observed evaluation calls. Descriptive, not causal.",
        definition="A run is marked cut if at least one call finished because of the length limit.",
        difference="A minus B. Conditional pp divide net correct by stratum size and multiply by 100. "
                   "Contributions use all 900 pairs as denominator. any = a_only + b_only + both.",
        intervals="Pointwise paired 95% percentile intervals. All seed pairs stay together. "
                  "Empty bootstrap strata are omitted only for the conditional interval.",
        labels=ARMS, inputs_sha256=FILES, questions=N, seeds=K, pairs=N*K,
        replicates=REPS, PCG64=SEED, support_components=164,
        totals={arm: value[2] for arm, value in runs.items()}, comparisons={})
    for a, b in PAIRS:
        x, cx, _ = runs[a]
        y, cy, _ = runs[b]
        groups = dict(neither=~cx & ~cy, a_only=cx & ~cy, b_only=~cx & cy, both=cx & cy)
        check((sum(groups.values()) == 1).all(), "Strata overlap or miss cases")
        masks = dict(all=np.ones_like(cx), any=cx | cy, **groups)
        rows = {name: estimates(mask, x, y, boot) for name, mask in masks.items()}
        for k in ("pairs", "correct_a", "correct_b", "net_correct", "only_a_correct", "only_b_correct"):
            check(sum(rows[g][k] for g in groups) == rows["all"][k] ==
                  rows["neither"][k] + rows["any"][k], "Failed decomposition " + k)
        contrast = a + " vs " + b
        previous = stats["contrasts"][contrast]
        actual = [rows["all"]["conditional_delta_pp"], *rows["all"]["questions_bootstrap"]["conditional_ci_pp"]]
        check(np.allclose(actual, 100*np.array([previous["em"], *previous["ci"]]), rtol=0, atol=1e-10),
              "Mismatch with original paired contrast " + contrast)
        results["comparisons"][contrast] = dict(a=a, b=b, rows=rows)
    return results


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("output", nargs="?", type=Path, help="Write JSON here instead of printing to stdout")
    arg.add_argument("--source", type=Path, default=default_source(), help="Software ZIP or extracted root")
    args = arg.parse_args()
    text = json.dumps(audit(args.source), ensure_ascii=True, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
    else:
        print(text)

