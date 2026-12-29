"""Nested variance and allocation estimates for the 05a and 05a2 designs."""
from itertools import combinations
from math import sqrt

import numpy as np
from scipy.optimize import isotonic_regression

from .information import Bootstrap

BOARDS = 16
READOUTS = 4
CHAINS = 2
CHAIN_TYPES = ("half", "half", "keep_all")


def board_design(agents, rng):
    """Draw independent generator columns for up to four posts and flip their signs."""
    if not 1 <= agents < BOARDS:
        raise ValueError("The 16-board design requires between 1 and 15 agents")
    matrix = np.ones((1, 1), dtype=np.int8)
    while matrix.shape[0] < BOARDS:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    candidates = 2 ** np.arange(4) if agents <= 4 else np.arange(1, BOARDS)
    columns = rng.choice(candidates, size=agents, replace=False)
    flips = rng.choice((-1, 1), size=agents)
    return matrix[:, columns] * flips, columns.tolist(), flips.tolist()


def balanced_signs(agents, rng):
    return board_design(agents, rng)[0]


def contrast_noise(weights, cell_noise):
    """Diagonal and off-diagonal sums of measurement-error covariance per chain."""
    diagonal = np.einsum("...bj,...b->...", weights**2, cell_noise)
    off_diagonal = np.einsum("...b,...b->...", weights.sum(axis=-1)**2, cell_noise) - diagonal
    return diagonal, off_diagonal


def variance_noise(diagonal, off_diagonal, size):
    """Expected noise in the pooled sample variance of size correlated contrasts."""
    if size < 2:
        return np.full_like(diagonal, np.nan)
    return (diagonal - off_diagonal / (size - 1)) / size


def task_moments(outcomes, signs, likelihoods):
    """Reduce two chains of readouts to the moments needed for task resampling."""
    outcomes = np.asarray(outcomes, dtype=float)
    signs = np.asarray(signs, dtype=float)
    likelihoods = np.asarray(likelihoods, dtype=float)
    agents = signs.shape[-1]
    assert outcomes.shape == (CHAINS, BOARDS, READOUTS)
    assert signs.shape == (CHAINS, BOARDS, agents) and likelihoods.shape == (CHAINS, BOARDS)
    assert set(np.unique(outcomes)) <= {0.0, 1.0} and agents < BOARDS
    board_means = outcomes.mean(axis=-1)
    centered = board_means - board_means.mean(axis=-1, keepdims=True)
    contrast = np.einsum("cbj,cb->cj", signs, board_means) / BOARDS
    readout_variances = outcomes.var(axis=-1, ddof=1)
    diagonal, off_diagonal = contrast_noise(signs / BOARDS, readout_variances / READOUTS)
    likelihood_centered = likelihoods - likelihoods.mean(axis=-1, keepdims=True)
    lik_contrast = np.einsum("cbj,cb->cj", signs, likelihoods) / BOARDS
    return {
        "task_mean": float(board_means.mean()),
        "chain_variance": float(board_means.mean(axis=-1).var(ddof=1)),
        "board_variance": float(board_means.var(axis=-1, ddof=1).mean()),
        "readout_variance": float(readout_variances.mean()),
        "post_contrast": contrast.tolist(), "post_noise_diagonal": diagonal.sum(),
        "post_noise_off_diagonal": off_diagonal.sum(),
        "likelihood_contrast": lik_contrast.tolist(),
        "likelihood_variance": float(np.square(likelihood_centered).sum() / (CHAINS * (BOARDS - 1))),
        "likelihood_covariance": float((likelihood_centered * centered).sum() / (CHAINS * (BOARDS - 1))),
    }


def estimates(rows, draws):
    def column(key):
        return np.asarray([row[key] for row in rows], dtype=float)[draws]

    task_means = column("task_mean")
    p = task_means.mean(axis=1)
    nu_o = column("readout_variance").mean(axis=1)
    nu_b = column("board_variance").mean(axis=1) - nu_o / READOUTS
    chain = column("chain_variance").mean(axis=1) - (nu_b + nu_o / READOUTS) / BOARDS
    task_sample_var = task_means.var(axis=1, ddof=1) if len(rows) > 1 else np.full(len(draws), np.nan)
    task = task_sample_var - (chain + (nu_b + nu_o / READOUTS) / BOARDS) / CHAINS

    contrasts = column("post_contrast").reshape(len(draws), -1)
    if "post_noise_diagonal" in rows[0]:
        noise = variance_noise(column("post_noise_diagonal").sum(axis=1),
                               column("post_noise_off_diagonal").sum(axis=1), contrasts.shape[1])
    else:
        noise = column("post_noise").mean(axis=1)
    a_prime = contrasts.var(axis=1, ddof=1) - noise

    likelihoods = column("likelihood_contrast").reshape(len(draws), -1)
    likelihoods -= likelihoods.mean(axis=1, keepdims=True)
    contrasts -= contrasts.mean(axis=1, keepdims=True)
    likelihood_var = column("likelihood_variance").mean(axis=1)
    likelihood_cov = column("likelihood_covariance").mean(axis=1)
    sigma_y = p * (1 - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"p": p, "sigma_y_squared": sigma_y, "between_tasks": task, "between_chains": chain,
                "nu_b": nu_b, "nu_o": nu_o, "fraction_always_wrong": (task_means == 0).mean(axis=1),
                "fraction_always_correct": (task_means == 1).mean(axis=1),
                "post_contrast_noise": noise, "a_prime": a_prime, "team_reliability": a_prime / sigma_y,
                "likelihood_board_r_squared": np.where(nu_b > 0, likelihood_cov**2 / (likelihood_var * nu_b), np.nan),
                "likelihood_contrast_correlation": (likelihoods * contrasts).sum(axis=1) / np.sqrt(
                    np.square(likelihoods).sum(axis=1) * np.square(contrasts).sum(axis=1))}


def allocation(values, times):
    a, b, o = (values[key] for key in ("a_prime", "nu_b", "nu_o"))
    chain, board, readout = (times[key] for key in ("c_chain", "c_board", "c_read"))
    with np.errstate(divide="ignore", invalid="ignore"):
        rest = np.sqrt(b * board) + np.sqrt(o * readout)
        minimum = (np.sqrt(a * chain) + rest)**2
        y = values["sigma_y_squared"]
        return {"optimal_boards": np.where(a > 0, np.sqrt(b * chain / (a * board)), np.nan),
                "optimal_readouts": np.where(b > 0, np.sqrt(o * board / (b * readout)), np.nan),
                "min_phi": minimum, "gamma": (a + y) * chain / minimum,
                "gamma_upper_bound": np.where(rest > 0, np.maximum(1, y * chain / rest**2), np.nan)}


def interval(point, draws):
    usable = draws[np.isfinite(draws)]
    bounds = np.quantile(usable, [0.025, 0.975]).tolist() if len(usable) else None
    return {"value": float(point) if np.isfinite(point) else None, "ci95": bounds,
            "defined_resamples": len(usable)}


def positive_times(times):
    return times and all(times[name] > 0 for name in ("c_chain", "c_board", "c_read"))


def summarize(tasks, times, *, resamples=10000):

    def summarize_subset(selected):
        if not selected:
            return None
        bootstrap = Bootstrap.create(selected, n=resamples)
        rows = [selected[pid] for pid in bootstrap.problems]
        point = estimates(rows, np.arange(len(rows))[None, :])
        draws = estimates(rows, bootstrap.draws)
        metrics = {key: interval(value[0], draws[key]) for key, value in point.items()}
        a_interval = metrics["a_prime"]["ci95"]
        a_positive = bool(a_interval and a_interval[0] > 0)
        if positive_times(times):
            point_alloc = allocation(point, times)
            draw_alloc = allocation(draws, times)
            if a_positive:
                keys = ("optimal_boards", "optimal_readouts", "min_phi", "gamma")
                metrics.update({key: interval(point_alloc[key][0], draw_alloc[key]) for key in keys})
            else:
                for key in ("optimal_readouts", "gamma_upper_bound"):
                    metrics[key] = interval(point_alloc[key][0], draw_alloc[key])
                if a_interval and a_interval[1] > 0 and point["nu_b"][0] > 0:
                    metrics["optimal_boards_lower_bound"] = sqrt(
                        point["nu_b"][0] * times["c_chain"] / (a_interval[1] * times["c_board"]))
        return {"tasks": len(rows), "a_prime_distinguishable_from_zero": a_positive, "metrics": metrics}

    return {"all_tasks": summarize_subset(tasks),
            "mixed_tasks": summarize_subset({pid: row for pid, row in tasks.items() if 0 < row["task_mean"] < 1}),
            "bootstrap_resamples": resamples}


def task_addendum(outcomes, signs, likelihoods, earlier_boards):
    """Store the task-level inputs needed to bootstrap the added measurements."""
    outcomes, signs, likelihoods = map(np.asarray, (outcomes, signs, likelihoods))
    agents = signs.shape[-1]
    board_means = outcomes.mean(axis=-1)
    readout_variances = outcomes.var(axis=-1, ddof=1)
    groups = {}
    for chain_type in dict.fromkeys(CHAIN_TYPES):
        chains = np.array([index for index, kind in enumerate(CHAIN_TYPES) if kind == chain_type])
        means, layout = board_means[chains], signs[chains]
        y_variance = readout_variances[chains]
        weights = layout / BOARDS
        half_diagonal, half_off_diagonal = contrast_noise(weights, y_variance / READOUTS)
        group = {"chain_means": means.mean(axis=-1), "nu_o": y_variance.mean(),
                 "half_contrast": np.einsum("cbj,cb->cj", weights, means),
                 "half_diagonal": half_diagonal.sum(), "half_off_diagonal": half_off_diagonal.sum()}
        if agents == 4:
            all_posts = (layout == 1).all(axis=-1)
            one_removed = (layout == -1) & ((layout == -1).sum(axis=-1, keepdims=True) == 1)
            leave_weights = all_posts[..., None].astype(float) - one_removed
            diagonal, off_diagonal = contrast_noise(leave_weights, y_variance / READOUTS)
            noise = (y_variance / READOUTS).sum(axis=-1) / BOARDS**2
            group.update(
                all_posts=means[all_posts].mean(),
                leave_one_out=np.einsum("cbj,cb->cj", leave_weights, means),
                leave_likelihood=np.einsum("cbj,cb->cj", leave_weights, likelihoods[chains]),
                leave_diagonal=diagonal.sum(), leave_off_diagonal=off_diagonal.sum(),
            )
            for order in (1, 2):
                walsh_weights = np.stack([layout[..., slots].prod(axis=-1)
                                          for slots in combinations(range(agents), order)], axis=-1) / BOARDS
                coefficients = np.einsum("cbj,cb->cj", walsh_weights, means)
                group[f"walsh_order_{order}"] = (np.square(coefficients).mean(axis=-1) - noise).mean()
        earlier = {}
        for record in earlier_boards:
            if record["chain_type"] == chain_type and record["changed_post"] is not None:
                key = (record["round"], record["chain"])
                earlier.setdefault(key, []).append(record)
        group["earlier"] = {
            round_index: {"original": [earlier[round_index, chain][0]["original_likelihood"] for chain in chains],
                          "changed": [[row["likelihood"] for row in earlier[round_index, chain]] for chain in chains],
                          "written": [[row["written"] for row in earlier[round_index, chain]] for chain in chains]}
            for round_index in sorted({key[0] for key in earlier})
        }
        groups[chain_type] = group
    return groups


def correlation(left, right):
    x = left - left.mean(axis=1, keepdims=True)
    y = right - right.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(axis=1) / np.sqrt((x**2).sum(axis=1) * (y**2).sum(axis=1))


def earlier_estimates(rows, draws, round_index):
    source = np.asarray([row["earlier"][round_index]["original"] for row in rows])
    changed = np.asarray([row["earlier"][round_index]["changed"] for row in rows])
    written = np.asarray([row["earlier"][round_index]["written"] for row in rows])
    outcome = np.asarray([row["chain_means"] for row in rows])
    fit_stats = np.full((len(draws), 3), np.nan)
    for index, draw in enumerate(draws):
        x, y = source[draw].ravel(), outcome[draw].ravel()
        unique, locations, counts = np.unique(x, return_inverse=True, return_counts=True)
        means = np.bincount(locations, weights=y) / counts
        fit = isotonic_regression(means, weights=counts).x
        variance = np.square(y - y.mean()).sum()
        if variance > 0:
            fit_stats[index, 0] = 1 - np.square(y - fit[locations]).sum() / variance
        contrasts = fit[locations, None] - np.interp(changed[draw].reshape(len(y), -1), unique, fit)
        fit_stats[index, 1] = contrasts.var(ddof=1) if contrasts.size > 1 else np.nan
        chosen = written[draw].reshape(contrasts.shape)
        if chosen.any():
            fit_stats[index, 2] = contrasts[chosen].mean()
    return dict(zip(("likelihood_chain_r_squared", "likelihood_post_variance", "written_likelihood_post_mean"),
                    fit_stats.T, strict=True))


def addendum_estimates(rows, draws, baseline, times, chain_type):
    def column(key):
        return np.asarray([row[key] for row in rows], dtype=float)[draws]

    def wide(key):
        return column(key).reshape(len(draws), -1)

    half = wide("half_contrast")
    half_noise = variance_noise(column("half_diagonal").sum(axis=1),
                                column("half_off_diagonal").sum(axis=1), half.shape[1])
    mixed_write_mean = wide("chain_means").mean(axis=-1)
    nu_o = column("nu_o").mean(axis=1)
    metrics = {"random_final_board_correctness": mixed_write_mean, "nu_o": nu_o,
               "a_prime": half.var(axis=1, ddof=1) - half_noise if half.shape[1] > 1 else np.full(len(draws), np.nan)}
    if positive_times(times) and chain_type == "half":
        minimum = allocation(baseline, times)["min_phi"]
        with np.errstate(invalid="ignore", divide="ignore"):
            metrics["half_signal_per_variance_time"] = baseline["a_prime"] / minimum

    if "leave_one_out" in rows[0]:
        all_posts = column("all_posts").mean(axis=1)
        removed = wide("leave_one_out")
        leave_noise = variance_noise(column("leave_diagonal").sum(axis=1),
                                     column("leave_off_diagonal").sum(axis=1), removed.shape[1])
        deterministic = removed.var(axis=1, ddof=1) - leave_noise
        metrics.update({"a_det": deterministic, "leave_one_out_noise": leave_noise,
                        "leave_and_half_correlation": correlation(removed, half),
                        "leave_likelihood_correlation": correlation(removed, wide("leave_likelihood")),
                        "walsh_order_1": column("walsh_order_1").mean(axis=1),
                        "walsh_order_2": column("walsh_order_2").mean(axis=1)})
        if chain_type == "keep_all":
            metrics["all_posts_correctness"] = all_posts
            sigma_y = all_posts * (1 - all_posts)
            metrics["sigma_y_squared"] = sigma_y
            if positive_times(times):
                c_chain, c_board, c_read = (times[key] for key in ("c_chain", "c_board", "c_read"))
                agents = rows[0]["leave_one_out"].shape[-1]
                multiplier = sqrt(agents) + 1
                base_cost = c_chain + agents * c_board
                with np.errstate(invalid="ignore", divide="ignore"):
                    best = (np.sqrt(deterministic * base_cost) + multiplier * np.sqrt(nu_o * c_read))**2
                    team_cost = (deterministic + sigma_y) * c_chain
                    metrics.update(optimal_keep_total_readouts=np.where(deterministic > 0,
                                        np.sqrt(nu_o * multiplier**2 * base_cost / (deterministic * c_read)), np.nan),
                                   min_phi_det=best, keep_signal_per_variance_time=deterministic / best,
                                   team_signal_per_variance_time=np.where(team_cost > 0, deterministic / team_cost, np.nan))
    return metrics


def summarize_addendum(tasks, half_moments, times, *, resamples=10000):
    if not tasks:
        return {}
    bootstrap = Bootstrap.create(tasks, n=resamples)
    draws = np.vstack((np.arange(len(tasks)), bootstrap.draws))
    baseline = estimates([half_moments[pid] for pid in bootstrap.problems], draws)

    def intervals(values):
        return {name: interval(series[0], series[1:]) for name, series in values.items()}

    summary = {}
    for chain_type in dict.fromkeys(CHAIN_TYPES):
        rows = [tasks[pid][chain_type] for pid in bootstrap.problems]
        summary[chain_type] = {
            "metrics": intervals(addendum_estimates(rows, draws, baseline, times, chain_type)),
            "earlier_rounds": {str(round_index): intervals(earlier_estimates(rows, draws, round_index))
                               for round_index in rows[0]["earlier"]},
        }
    return summary
