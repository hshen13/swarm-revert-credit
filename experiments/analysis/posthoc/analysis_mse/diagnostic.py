"""Post hoc baseline audit for the 600-card EM diagnostic. Python 3.10+, NumPy only."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
OBS = "interventions/derived/residual_observations.json"
SHA256 = "50ec2fed9f57f0df673babc0fd6cbdbcab30f7a09addbb15f01b87f711557bec"
SEED, DRAWS = 20261224, 10000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def observations(source):
    """Read only the frozen public observations. Never import code from the archive."""
    if source.is_dir():
        data = (source / OBS).read_bytes()
    elif source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            data = archive.read(OBS)
    else:
        data = source.read_bytes()
    check(hashlib.sha256(data).hexdigest() == SHA256, "Unexpected observation file")
    rows = json.loads(data)
    check([r["index"] for r in rows] == list(range(600)), "Card inventory mismatch")
    col = lambda k: np.asarray([r[k] for r in rows])
    q, support = col("question"), col("cluster")
    check(np.array_equal(np.unique(q), np.arange(250)), "Expected 250 coded questions")
    check(len(set(zip(q, support))) == 250 and len(np.unique(support)) == 134,
          "Support component mismatch")
    u, reruns = col("factual_em"), col("rerun_em")
    check(reruns.shape == (600, 4), "Expected four continuations per card")
    for a in [u, reruns, col("edit_em"), col("repair_em")]:
        check(np.isin(a, [0, 1]).all(), "EM must be binary")
    r = u[:, None] - reruns
    check(np.array_equal(r, col("rerun_credits")), "Continuation mismatch")
    y = r.mean(axis=1)
    x = {k: u - col(k + "_em") for k in ("edit", "repair")}
    for k in x:
        check(np.array_equal(x[k], col(k + "_credit")), k + " credit mismatch")
    return rows, q, support, y, x["edit"], x["repair"]


def baselines(q, y):
    """Each fold omits all cards for one question, across all training seeds."""
    count = np.bincount(q)
    total = np.bincount(q, weights=y)
    fold = (y.sum() - total) / (len(y) - count)
    for i in np.unique(q):
        check(np.isclose(fold[i], y[q != i].mean(), rtol=0, atol=1e-14),
              "Leave-one-question-out check failed")
    return dict(zero=np.zeros_like(y), pooled=np.full_like(y, y.mean()), loqo=fold[q])


def intervals(group, y, forecasts, refit=False):
    """Paired draws preserve every card of each selected group and use card weights."""
    labels, g = np.unique(group, return_inverse=True)
    n = len(labels)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draw = rng.integers(n, size=(DRAWS, n))
    size = np.bincount(g)
    den = size[draw].sum(axis=1)
    def pooled(x):
        return np.bincount(g, weights=x)[draw].sum(axis=1) / den
    bs = {k: pooled((x - y)**2) for k, x in forecasts.items()}
    if refit:
        # Used only for question draws. All copies of each held-out question
        # are absent from its fit, even if the question appeared several times.
        sums = np.bincount(g, weights=y)[draw]
        counts = size[draw]
        num = sums.sum(axis=1)
        mu = num / den
        check((den[:, None] > counts).all(), "Degenerate one-question draw")
        out = (num[:, None] - sums) / (den[:, None] - counts)
        bs["pooled"] = bs["zero"] - mu**2
        bs["loqo"] = bs["zero"] + ((out**2 * counts - 2*out*sums).sum(axis=1) / den)
    return {(a, b): np.quantile(bs[a] - bs[b], [0.025, 0.975], method="linear")
            for i, a in enumerate(bs) for b in list(bs)[:i]}


def counts(a):
    return dict(negative=int((a < 0).sum()), zero=int((a == 0).sum()),
                positive=int((a > 0).sum()), nonzero=int((a != 0).sum()))


def metrics(x, y):
    return dict(mean=float(x.mean()), mae=float(np.abs(x-y).mean()),
                mse=float(np.mean((x-y)**2)), **counts(x))


def write_csv(file, rows):
    with file.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def analyze(source, dest):
    rows, q, support, y, e, h = observations(source)
    forecasts = dict(**baselines(q, y), edit=e, repair=h)
    err = {k: (v - y)**2 for k, v in forecasts.items()}
    results = {k: metrics(x, y) for k, x in forecasts.items()}
    question_ci = intervals(q, y, forecasts)
    support_ci = intervals(support, y, forecasts)
    refit_ci = intervals(q, y, forecasts, refit=True)
    pairs = []
    for (a, b), (low, high) in question_ci.items():
        delta = err[a] - err[b]
        pairs.append(dict(first=a, second=b, delta_mse=float(delta.mean()),
                          q_low=low, q_high=high, support_low=support_ci[a,b][0],
                          support_high=support_ci[a,b][1], q_refit_low=refit_ci[a,b][0],
                          q_refit_high=refit_ci[a,b][1], improved=int((delta<0).sum()),
                          tied=int((delta==0).sum()), worse=int((delta>0).sum())))
    # Independent reconciliation with the previously reported values of Table 20.
    observed = [results[k][m] for k in ["edit", "repair"] for m in ["mean", "mae", "mse"]]
    observed.extend([(err["repair"]-err["edit"]).mean(), *question_ci["repair","edit"],
                     *support_ci["repair","edit"]])
    published = [.04667, .04458, .03677, .02167, .02625, .01844,
                 -.01833, -.03176, -.00637, -.03146, -.00721]
    check(np.allclose(observed, published, rtol=0, atol=5.00001e-6), "Table 20 mismatch")
    change = h != e
    check(np.all(h[change] == 0), "Unexpected nonzero repaired value on changed card")
    by_credit = []
    for v in np.unique(y):
        for x, z in sorted(set(zip(e[y==v], h[y==v]))):
            mask = (y==v) & (e==x) & (h==z)
            by_credit.append(dict(target=v, edit=x, repair=z, cards=int(mask.sum()),
                                  questions=len(np.unique(q[mask])),
                                  edit_minus_zero_sse=(err["edit"]-err["zero"])[mask].sum(),
                                  repair_minus_zero_sse=(err["repair"]-err["zero"])[mask].sum(),
                                  repair_minus_edit_sse=(err["repair"]-err["edit"])[mask].sum()))
    changed_groups = []
    for v in np.unique(abs(y[change])):
        mask = change & (abs(y)==v)
        delta = (err["repair"] - err["edit"])[mask]
        changed_groups.append(dict(abs_target=float(v), count=int(mask.sum()),
                                   delta_sse=float(delta.sum()), delta_mse_all_cards=float(delta.sum()/len(y))))
    report = dict(
        design="Post hoc comparison of card-level EM credits. Stored continuations are fixed.",
        source=OBS, sha256=SHA256, cards=len(rows), questions=len(set(q)),
        support_components=len(set(support)), target=dict(mean=float(y.mean()), **counts(y)),
        metrics=results, paired_mse=pairs, changed_cards=int(change.sum()),
        changed_questions=len(set(q[change])),
        waves_of_changed_cards=sorted({r["wave"] for r,j in zip(rows,change) if j}),
        changed_by_abs_target=changed_groups, insertions_on_cards=sum(r["reinsertions"]>0 for r in rows),
        flagged=sum(r["dup"] for r in rows), seed=SEED, bootstrap_draws=DRAWS,
        interval="Pointwise 95% percentile, PCG64. q = paired question, support = support component. "
                 "Fixed forecasts except q_refit where pooled and loqo are refit in each draw.")
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / "methods.csv", [dict(method=k, **v) for k,v in results.items()])
    write_csv(dest / "contrasts.csv", pairs)
    write_csv(dest / "decomposition.csv", by_credit)
    cards = []
    for i,r in enumerate(rows):
        card = {k: r[k] for k in ("index","question","cluster","seed","wave","dup","removed","reinsertions")}
        card.update(target=y[i], **{k: v[i] for k,v in forecasts.items()})
        card.update({"sqerr_"+k: v[i] for k,v in err.items()})
        cards.append(card)
    write_csv(dest / "cards.csv", cards)
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (dest / "summary.json").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)


if __name__ == "__main__":
    default = ROOT.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=default,
                        help="Software ZIP, its extracted root, or the frozen residual_observations.json")
    parser.add_argument("--out", type=Path, default=Path("mse-replay"), help="Destination for regenerated results")
    args = parser.parse_args()
    analyze(args.source, args.out)

