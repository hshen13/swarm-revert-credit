"""Paired, problem-clustered reporting for the fixed credit model."""
from dataclasses import asdict
from statistics import mean
import unicodedata

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from .derived_credit import calibration_size, fit_credit
from .derived_judge import CLAIM_KEYS
from .information import Bootstrap


def scaled_fit(x, y):
    return np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]


def estimate_r2(errors, observed):
    variance = np.square(observed - observed.mean()).sum()
    return float(1 - np.square(errors).sum() / variance) if variance else None


def credit_metrics(problems, features, lengths, credit, *, bootstrap_count=10000):
    keys = [key for key in credit if features.get(key) is not None and features[key].overall is not None]
    if len({problems[key] for key in keys}) < 5:
        return {"paired_posts": len(keys), "total_posts": len(credit), "fit": None, "models": {}}
    groups = [problems[key] for key in keys]
    bootstrap = Bootstrap.create(groups, n=bootstrap_count)
    cluster = bootstrap.group_indices(groups)
    partitions = list(GroupKFold(n_splits=5).split(keys, groups=groups))
    rows = [features[key] for key in keys]
    y = np.array([credit[key]["c_sub"] for key in keys])
    m = np.array([credit[key]["c_rem"] for key in keys])
    settings = {"derived": {}, "no_probability_factor": {"probability_factor": False},
                "no_discount": {"fixed_delta": 1.0}}
    references = {"overall_U1": np.array([row.overall for row in rows], dtype=float),
                  "length_U0": np.array([lengths[key] for key in keys], dtype=float)}
    predictions = {name: np.empty(len(keys)) for name in (*settings, *references)}
    for train, test in partitions:
        examples = [(rows[i], y[i]) for i in train]
        for name, options in settings.items():
            fit = fit_credit(examples, **options)
            predictions[name][test] = [fit.predict(rows[i]) for i in test]
        for name, x in references.items():
            slope, intercept = scaled_fit(x[train], y[train])
            predictions[name][test] = slope * x[test] + intercept

    n_groups = len(bootstrap.problems)
    counts = np.bincount(cluster, minlength=n_groups)
    totals = np.bincount(cluster, weights=y, minlength=n_groups)
    squares = np.bincount(cluster, weights=y**2, minlength=n_groups)
    draw_counts = counts[bootstrap.draws].sum(axis=1)
    draw_totals = totals[bootstrap.draws].sum(axis=1)
    draw_variance = squares[bootstrap.draws].sum(axis=1) - draw_totals**2 / draw_counts
    usable = draw_variance > 1e-12
    summaries = {}
    for name, predicted in predictions.items():
        errors = predicted - y
        residual = np.bincount(cluster, weights=errors**2, minlength=n_groups)
        draws = 1 - residual[bootstrap.draws[usable]].sum(axis=1) / draw_variance[usable]
        summaries[name] = {"r2": estimate_r2(errors, y),
                           "r2_interval": np.quantile(draws, [0.025, 0.975]).tolist() if draws.size else None}
    differences = {}
    derived_errors = (predictions["derived"] - y) ** 2
    for name, predicted in predictions.items():
        if name == "derived":
            continue
        increments = (predicted - y) ** 2 - derived_errors
        residual_difference = np.bincount(cluster, weights=increments, minlength=n_groups)
        draws = residual_difference[bootstrap.draws[usable]].sum(axis=1) / draw_variance[usable]
        differences[name] = np.quantile(draws, [0.025, 0.975]).tolist() if draws.size else None
    return {
        "paired_posts": len(keys), "total_posts": len(credit),
        "fit": asdict(fit_credit(list(zip(rows, y, strict=True)))),
        "models": summaries, "derived_r2_difference_intervals": differences,
        "sign_agreement": float(np.mean(np.sign(y) == np.sign(m))),
        "substitution_removal_spearman": float(spearmanr(y, m).statistic) if y.std() and m.std() else None,
        "cluster_bootstrap_draws": bootstrap_count, "folds": 5,
    }


def fit_intervals(problems, features, credit, draws=10000):
    rows_by_problem = {}
    for key, row in credit.items():
        feature = features.get(key)
        if feature is not None:
            rows_by_problem.setdefault(problems[key], []).append((feature, row["c_sub"]))
    bootstrap = Bootstrap.create(rows_by_problem, n=draws)
    clusters = [rows_by_problem[key] for key in bootstrap.problems]
    fitted = []
    for draw in bootstrap.draws:
        fit = fit_credit([row for i in draw for row in clusters[i]])
        fitted.append((fit.beta, fit.gamma, fit.delta))
    intervals = np.quantile(fitted, [0.025, 0.975], axis=0).T.tolist()
    return dict(zip(("beta", "gamma", "delta"), intervals, strict=True))


def calibration_target(initial, p, repeats):
    values = [row["c_sub"] for row in initial.values()]
    variance = float(np.var(values, ddof=1))
    return {"initial_posts": len(values), "p": p, "var_c_sub": variance,
            "mc_variance": 2 * p * (1 - p) / repeats, "target_posts": calibration_size(p, variance, repeats)}


def normalize_claim(text):
    clean = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in clean).split())


def claim_rates(inventory, calls):
    failure_share = mean(not x for x in inventory.values())
    use_observed = failure_share > 0.05
    by_problem = {}
    for row in calls:
        if row["action"] != "derived:claims:1":
            continue
        problem = row["problem"]
        known = inventory.get(problem)
        if row["judgment"] is None or (not known and not use_observed):
            continue
        episode = by_problem.setdefault(problem, [])
        useful = [[claim for claim in claims if all(claim[key] for key in CLAIM_KEYS)]
                  for claims in row["judgment"].values()]
        if use_observed:
            supplies = [{normalize_claim(claim["claim"]) for claim in post} for post in useful]
            needed = set().union(*supplies)
        else:
            supplies = [{i for claim in post for i in claim["inventory_ids"]} for post in useful]
            needed = set(range(1, len(known) + 1))
        q = mean(len(needed & supplied) / len(needed) for supplied in supplies) if needed else 0.0
        episode.append((len(needed), q))
    problem_means = [(mean(m for m, _ in rows), mean(q for _, q in rows)) for rows in by_problem.values()]
    return {"m": mean(row[0] for row in problem_means) if problem_means else None,
            "q": mean(row[1] for row in problem_means) if problem_means else None,
            "problems": len(problem_means), "inventory_parse_failure_share": failure_share,
            "m_is_lower_bound": use_observed}
