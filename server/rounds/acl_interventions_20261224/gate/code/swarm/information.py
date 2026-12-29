"""Grouped out-of-fold information estimates and paired bootstrap intervals."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .runtime import SEED


def encoded_features(values):
    example = next((v for v in values if v is not None), None)
    if example is None:
        return np.ones((len(values), 1))
    return np.asarray([[0.0] * len(example) + [1.0] if value is None else [*value, 0.0]
                       for value in values], dtype=np.float64)


def entropy(counts):
    masses = np.divide(counts, counts.sum(axis=-1, keepdims=True))
    safe = np.where(masses > 0, masses, 1.0)
    return -(masses * np.log2(safe)).sum(axis=-1)


@dataclass(frozen=True)
class Bootstrap:
    problems: tuple[str, ...]
    draws: np.ndarray

    @classmethod
    def create(cls, groups, n=10000, seed=SEED):
        problems = tuple(sorted(set(groups)))
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(problems), size=(n, len(problems)), dtype=np.int32)
        return cls(problems, draws)

    def group_indices(self, groups):
        index = {problem: i for i, problem in enumerate(self.problems)}
        assert set(groups) == set(index)
        return np.fromiter((index[group] for group in groups), np.int32, count=len(groups))


def heldout_loss(x, labels, partitions):
    losses = np.empty(len(labels), dtype=float)
    for train, test in partitions:
        classes = np.unique(labels[train])
        if len(classes) == 1:
            probabilities = (labels[test] == classes[0]).astype(float)
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(x[train], labels[train])
            predicted = model.predict_proba(x[test])
            probabilities = np.zeros(len(test))
            for j, label in enumerate(model.classes_):
                mask = labels[test] == label
                probabilities[mask] = predicted[mask, j]
        losses[test] = -np.log2(np.maximum(probabilities, 1e-8))
    return losses


def out_of_fold_ridge(x, targets, partitions):
    predicted = np.empty(len(targets), dtype=float)
    for train, test in partitions:
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x[train], targets[train])
        predicted[test] = model.predict(x[test])
    return predicted


def information_bootstrap(labels, losses, problem_index, bootstrap):
    classes = np.unique(labels)
    n = len(bootstrap.problems)
    counts = np.column_stack([np.bincount(problem_index, weights=(labels == v), minlength=n) for v in classes])
    cross_entropy = np.bincount(problem_index, weights=losses, minlength=n)
    draw_counts = counts[bootstrap.draws].sum(axis=1)
    draw_loss = cross_entropy[bootstrap.draws].sum(axis=1)
    point = max(0.0, float(entropy(counts.sum(axis=0)) - losses.mean()))
    draws = np.maximum(0.0, entropy(draw_counts) - draw_loss / draw_counts.sum(axis=1))
    return point, draws


def estimate(groups, contribution, outcome, vectors, judge_tokens, judge_seconds, generation_seconds, bootstrap):
    groups = np.asarray(groups)
    c = np.asarray(contribution, dtype=float)
    y = np.asarray(outcome, dtype=int)
    x = encoded_features(vectors)
    partitions = list(GroupKFold(n_splits=5).split(x, groups=groups))
    index = bootstrap.group_indices(groups)
    c_labels = np.sign(c).astype(int)
    info, info_draws = information_bootstrap(c_labels, heldout_loss(x, c_labels, partitions), index, bootstrap)
    mi, _ = information_bootstrap(y, heldout_loss(x, y, partitions), index, bootstrap)
    predicted = out_of_fold_ridge(x, c, partitions)
    variance = ((c - c.mean()) ** 2).sum()
    usable = predicted.std() > 0 and c.std() > 0
    return {
        "bits_per_post": info,
        "bits_per_post_interval": np.quantile(info_draws, [0.025, 0.975]).tolist(),
        "bits_per_1000_judge_tokens": (1000 * len(c) * info / judge_tokens if judge_tokens else None),
        "outcome_mutual_information_bits": mi,
        "spearman": float(spearmanr(predicted, c).statistic) if usable else None,
        "r2": float(1 - ((c - predicted) ** 2).sum() / variance) if variance else None,
        "judge_cost_share": judge_seconds / generation_seconds if generation_seconds else None,
        "judge_tokens": judge_tokens,
        "judge_gpu_seconds": judge_seconds,
        "parsed_share": sum(value is not None for value in vectors) / len(vectors),
    }, info_draws
