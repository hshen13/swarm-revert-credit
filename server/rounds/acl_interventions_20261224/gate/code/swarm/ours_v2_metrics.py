"""Fit the I6 outcome critic and measure its offline advantage variance proxies."""
import argparse
from collections import defaultdict
from hashlib import sha256
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .derived_setup import read
from .ours_v2 import BASES, OUT, WIDTH
from .runtime import ROOT, guarded, write_json
from .scoring import qa_normalize
from .tasks import load_problems


def fits_data(rows):
    slots = max(len(a["l_j"]) for row in rows for a in row["attempts"])
    width = max(len(row["parts"]) for row in rows)
    mask = np.zeros((len(rows), width), dtype=bool)
    features = np.zeros((len(rows), width, 1 + slots), dtype=np.float64)
    for index, row in enumerate(rows):
        for attempt in row["attempts"]:
            if attempt["kept"]:
                position = attempt["position"]
                values = [1.0, *attempt["l_j"]]
                features[index, position, :len(values)] = values
                mask[index, position] = True
    outcomes = np.array([row["merge"]["em"] for row in rows])
    return features, mask, outcomes


def fit(rows):
    features, mask, outcomes = fits_data(rows)

    def objective(parameters):
        parts = features @ parameters[:-1]
        log_h = -np.logaddexp(0, -parameters[-1]) - (np.logaddexp(0, -parts) * mask).sum(axis=1)
        h = np.exp(log_h)
        failure = -np.expm1(log_h)
        loss = -np.where(outcomes == 1, log_h, np.log(failure)).mean()
        residual = np.where(outcomes == 1, -1, h / failure)
        by_part = residual[:, None] * expit(-parts) * mask
        grad = np.empty_like(parameters)
        grad[:-1] = np.einsum("nk,nkd->d", by_part, features) / len(rows)
        grad[-1] = residual.mean() * expit(-parameters[-1])
        return loss, grad

    initial = np.zeros(features.shape[-1] + 1)
    initial[1:-1] = 1 / (features.shape[-1] - 1)
    result = minimize(objective, initial, jac=True, method="BFGS", options={"maxiter": 500, "gtol": 1e-8})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Non-finite I6 critic fit")
    return {"weights": result.x[:-1].tolist(), "merge_logit": float(result.x[-1]),
            "m": float(expit(result.x[-1])), "nll": float(result.fun), "converged": bool(result.success),
            "optimizer_status": str(result.message), "iterations": int(result.nit)}


def scores(rows, critic):
    weights = critic["weights"]
    return [[float(expit(weights[0] + np.dot(weights[1:1 + len(a["l_j"])], a["l_j"])))
             for a in row["attempts"]] for row in rows]


def advantage_rows(rows, critic):
    fitted = scores(rows, critic)
    by_position = defaultdict(list)
    for row, values in zip(rows, fitted, strict=True):
        for attempt, value in zip(row["attempts"], values, strict=True):
            if attempt["kept"]:
                by_position[attempt["position"]].append(value)
    centers = {position: mean(values) for position, values in by_position.items()}
    outputs = []
    for row, values in zip(rows, fitted, strict=True):
        by_part = defaultdict(list)
        for index, (attempt, value) in enumerate(zip(row["attempts"], values, strict=True)):
            by_part[attempt["position"]].append((index, attempt, value))
        h = critic["m"]
        own = {}
        for pos, entries in by_part.items():
            kept, = [(ix, value) for ix, attempt, value in entries if attempt["kept"]]
            ix, kept_score = kept
            h *= kept_score
            if len(entries) > 1:
                # Runtime selection and runner-up order use the same probe score and tie order.
                runner = max((item for item in entries if not item[1]["kept"]), key=lambda item: item[1]["s0"])[2]
            else:
                runner = centers[pos]
            importance = critic["m"]
            for other in by_part.keys() - {pos}:
                importance *= centers[other]
            own[ix] = importance * (kept_score - runner)
        y = row["merge"]["em"]
        outputs.append({"Y": y, "h": h, "residual": y - h, "own": own, "scores": values})
    return outputs, centers


def reliability(y, h):
    bins = np.minimum((10 * h).astype(int), 9)
    result = []
    for i in range(10):
        mask = bins == i
        result.append({"bin": i, "count": int(mask.sum()), "mean_h": float(h[mask].mean()) if mask.any() else None,
                       "mean_Y": float(y[mask].mean()) if mask.any() else None})
    return result


def qa_gold_labels(rows, records):
    ids = {row["problem"] for row in rows}
    annotations = {}
    with (ROOT / "data/raw/musique_dev.jsonl").open() as stream:
        import json

        for line in stream:
            row = json.loads(line)
            key = f"musique:{row['id']}"
            if key in ids:
                annotations[key] = defaultdict(set)
                for hop in row["question_decomposition"]:
                    aliases = (hop["answer"],)
                    if hop["answer"] == row["answer"]:
                        aliases += tuple(row["answer_aliases"])
                    annotations[key][hop["paragraph_support_idx"]].update(
                        normalized for alias in aliases if (normalized := qa_normalize(alias)))
    labels = []
    for row in rows:
        problem = row["problem"]
        hands = [hand for hand in records[problem].policy_input().policy_evidence_indices(4) if hand]
        labels.append([
            (any(f" {alias} " in f" {qa_normalize(attempt['card'])} "
                 for index in hands[attempt["position"]] for alias in annotations[problem].get(index, ())),
             any(index in annotations[problem] for index in hands[attempt["position"]]))
            for attempt in row["attempts"]
        ])
    return labels


def probe_comparison(rows):
    attempts = [attempt for row in rows for attempt in row["attempts"] if "judge_l_j" in attempt]
    pairs = [values for attempt in attempts for values in zip(
        attempt["l_j"], attempt["judge_l_j"], attempt["probe_check_seconds"], attempt["judge_check_seconds"],
        strict=True)]
    if not pairs:
        return None
    probe, judge, probe_seconds, judge_seconds = np.array(pairs).T
    correlation = spearmanr(probe, judge).statistic if len(set(probe)) > 1 and len(set(judge)) > 1 else None
    return {"questions": len(pairs), "attempts": len(attempts), "seconds_per_probe": float(probe_seconds.mean()),
            "seconds_per_judge": float(judge_seconds.mean()),
            "sign_agreement": float(np.mean(np.sign(probe) == np.sign(judge))),
            "spearman": float(correlation) if correlation is not None else None}


def metrics(critic, rows, qa_labels=None):
    derived, centers = advantage_rows(rows, critic)
    y = np.array([row["Y"] for row in derived])
    h = np.array([row["h"] for row in derived])
    result = {
        "fit": critic, "items": len(rows),
        "brier": float(np.mean((y - h) ** 2)), "constant_brier": float(np.var(y)),
        "reliability": reliability(y, h), "position_means": centers, "noise": {},
    }
    if qa_labels is not None:
        paired = [(label, has_hop, attempt["s0"], s)
                  for row, data, labels in zip(rows, derived, qa_labels, strict=True)
                  for attempt, s, (label, has_hop) in zip(row["attempts"], data["scores"], labels, strict=True)]
        label, has_hop, s0, fitted = np.array(paired).T
        wrong = label == 0
        result["qa_parts"] = {
            "attempts": len(paired), "without_support": int((has_hop == 0).sum()), "right": int(label.sum()),
            "s0_roc_auc": float(roc_auc_score(label, s0)) if len(set(label)) == 2 else None,
            "s_roc_auc": float(roc_auc_score(label, fitted)) if len(set(label)) == 2 else None,
            "wrong_share_passing": float(np.mean(fitted[wrong] >= 0.5)) if wrong.any() else None,
        }
    x = np.array([own for row in derived for own in row["own"].values()])
    residual = np.array([row["residual"] for row in derived for _ in row["own"]])
    denominator = float(x @ x)
    c = -float(x @ residual) / denominator if denominator else 0.0
    result["noise"][str(WIDTH)] = {
        "tasks": len(derived), "kept_attempts": len(x), "team": float(np.var(y)),
        "outcome_residual": float(np.mean((y - h) ** 2)),
        "c": c, "c1": float(np.mean((residual + x) ** 2)), "at_fit": float(np.mean((residual + c * x) ** 2)),
    }
    return result


def collect(base):
    paths = sorted((OUT / "protocol" / base).glob(f"*/b{WIDTH}/repeat0.json"))
    by_task = defaultdict(list)
    for path in paths:
        saved = read(path)
        by_task[saved["task"]].append((path, saved))
    for task, files in by_task.items():
        rows = [row for _, saved in files for row in saved["rows"]]
        critic = fit(rows)
        qa = None
        if task == "T1":
            problems = {p.id: p for p in load_problems("musique", "dev")}
            qa = qa_gold_labels(rows, problems)
        output = metrics(critic, rows, qa)
        output["sources"] = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path, _ in files}
        output["probe"] = probe_comparison(rows)
        write_json(OUT / "offline" / f"{base}_{task}.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=BASES)
    args = parser.parse_args()
    collect(args.base)


if __name__ == "__main__":
    guarded(main)
