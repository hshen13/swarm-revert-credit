"""Amendment 10 outcome features, credit rules, and independent oracle audit."""
from collections import Counter, defaultdict
import json
from statistics import median

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .ours_v3 import OUT as SMOKE, read, source
from .ours_v3_report import matches, POSITIONS
from .runtime import ROOT, SEED, guarded, write_json
from .scoring import qa_normalize
from .tasks import load_problems

OUT = ROOT / "results/credit_v3"
RULES = ("C0", "C1", "C2", "C3")
BASES = ("qwen35_9b", "gemma4_12b")
REGISTERED = {
    "qwen35_9b": [0.004, 0.246, 0.241, 0.343],
    "gemma4_12b": [0.021, 0.387, 0.327, 0.480],
}


def rollout_signals(row):
    """Use only the runtime board, reader calls, and scored final outcome."""
    board = row["waves"][-1]["board"]
    answer = qa_normalize(row["answer"] or "")
    results = []
    for wave in row["waves"]:
        for write in wave["readers"]:
            if not write["used"]:
                continue
            posted = write["check"] == "posted"
            reused = False
            if posted:
                span = qa_normalize(write["card"]["answer"])
                if len(span) >= 2:
                    reused = bool(answer and (span in answer or answer in span)) or any(
                        other["reader"] != write["reader"] and other["wave"] > wave["wave"]
                        and span in qa_normalize(other["quote"]) for other in board
                    )
            results.append((write, posted, reused))
    return results


def features(row, signals):
    return [sum(m for _, m, _ in signals), sum(u for _, _, u in signals),
            sum(bool(wave["readers"]) for wave in row["waves"])]


def outcome_observations(rows):
    return [(row["problem"], features(row, rollout_signals(row)), float(row["em"])) for row in rows]


def fit_logistic(x, y):
    if len(set(y)) < 2:
        return {"intercept": None, "weights": [0.0] * len(x[0]), "constant": float(np.mean(y))}
    fitted = LogisticRegression(C=1.0, max_iter=2000).fit(x, y)
    return {"intercept": float(fitted.intercept_[0]), "weights": fitted.coef_[0].tolist(), "constant": None}


def fit_outcome(observations):
    _, x, y = zip(*observations, strict=True)
    return fit_logistic(x, y)


def predict(model, x):
    if model["constant"] is not None:
        return np.full(len(x), model["constant"])
    return expit(np.asarray(x) @ model["weights"] + model["intercept"])


def credit(rows, rule, model=None):
    """Return eligible reader actions and their credit in rollout order."""
    y = np.array([row["em"] for row in rows], float)
    groups = [rollout_signals(row) for row in rows]
    local = np.array([m for group in groups for _, m, _ in group], float)
    scores = np.array([(m + u) / 2 for group in groups for _, m, u in group])
    repeats = [len(group) for group in groups]
    outcome = np.repeat(y - y.mean(), repeats)
    check = local - local.mean()
    if rule == "C3":
        h = predict(model, [features(row, group) for row, group in zip(rows, groups, strict=True)])
        derivative = h * (1 - h) * model["weights"][1]
        values = np.repeat(y - h, repeats) + np.repeat(derivative, repeats) * (scores - scores.mean())
    else:
        values = {"C0": outcome, "C1": check, "C2": outcome + check}[rule]
    return [(w, float(v)) for (w, _, _), v in zip((c for g in groups for c in g), values, strict=True)]


def gold_labels(split, ids):
    labels = {}
    with (ROOT / f"data/raw/musique_{split}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = f"musique:{row['id']}"
            if key not in ids:
                continue
            hops = []
            for i, hop in enumerate(row["question_decomposition"]):
                position = "first" if i == 0 else "last" if i == len(row["question_decomposition"]) - 1 else "middle"
                answers = [hop["answer"]]
                if hop["answer"] == row["answer"]:
                    answers.extend(row["answer_aliases"])
                hops.append((position, hop["paragraph_support_idx"], {a for a in map(qa_normalize, answers) if a}))
            labels[key] = hops
    return labels


def oracle(row, item, labels):
    """Audit output only. Return gold credit and aggregate hop coverage."""
    slots = item.policy_input().policy_evidence_indices(row.get("share_count", row["width"]))
    owners = {p: reader for reader, hand in enumerate(slots) for p in hand}
    by_owner = defaultdict(list)
    for hop, (_, p, aliases) in enumerate(labels):
        by_owner[owners[p]].append((hop, aliases))
    written, on_board = set(), set()
    gold, checks = [], Counter()
    nonowners = none = posted = gold_cards = 0
    for write, m, _ in rollout_signals(row):
        owned = by_owner[write["reader"]]
        card = write["card"]
        raw = write["call"]["text"]
        matching = {h for h, aliases in owned if m and matches(aliases, card["answer"] + "\n" + card["quote"])}
        written.update(h for h, a in owned if matches(a, raw))
        on_board.update(matching)
        gold.append(bool(matching))
        checks[write["check"]] += 1
        nonowners += not owned
        none += not owned and write["check"] == "none"
        posted += m
        gold_cards += bool(matching)
    return gold, {
        "hops": [(p, h in written, h in on_board) for h, (p, _, _) in enumerate(labels)],
        "checks": checks, "nonowners": nonowners, "none": none, "posted": posted, "gold_cards": gold_cards,
    }


def stats_block(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.array([len(x), sum(x), sum(y), x @ x, y @ y, x @ y])


def correlations(blocks):
    n, x, y, xx, yy, xy = np.asarray(blocks).T
    denominator = np.sqrt(np.maximum(0, xx - x * x / n) * np.maximum(0, yy - y * y / n))
    return np.divide(xy - x * y / n, denominator, out=np.full_like(denominator, np.nan), where=denominator > 1e-12)


def cluster_correlation(pairs, draws=1000):
    blocks = np.array([stats_block(np.asarray(x, float), np.asarray(y, float) - np.mean(y)) for x, y in pairs])
    value = correlations(blocks.sum(axis=0))
    rng = np.random.default_rng(SEED)
    sample = correlations(blocks[rng.integers(len(blocks), size=(draws, len(blocks)))].sum(axis=1))
    finite = sample[np.isfinite(sample)]
    return {"r": float(value) if np.isfinite(value) else None,
            "r_squared": float(value ** 2) if np.isfinite(value) else None,
            "interval": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
            "defined_draws": len(finite), "draws": draws}


def audit_metrics(audits):
    def fraction(count, total):
        return {"count": int(count), "total": int(total), "share": count / total if total else None}

    hops = [hop for audit in audits for hop in audit["hops"]]
    checks = sum((audit["checks"] for audit in audits), Counter())
    counts = {k: sum(a[k] for a in audits) for k in ("nonowners", "none", "posted", "gold_cards")}
    coverage = {}
    for position in (*POSITIONS, "all"):
        selected = [(w, b) for p, w, b in hops if p == position or position == "all"]
        coverage[position] = {key: fraction(sum(row[i] for row in selected), len(selected))
                              for i, key in enumerate(("written", "on_board"))}
    return {"coverage": coverage, "checks": dict(checks),
            "nonowner_none": fraction(counts["none"], counts["nonowners"]),
            "posted_share": fraction(counts["posted"], checks.total()),
            "posted_gold": fraction(counts["gold_cards"], counts["posted"])}


def stage_a_cell(rows, items, labels):
    observations = outcome_observations(rows)
    pairs = {rule: [] for rule in (*RULES, "length")}
    audits, pooled = [], []
    for row in rows:
        key = row["problem"]
        gold, audit = oracle(row, items[key], labels[key])
        audits.append(audit)
        model = fit_outcome([obs for obs in observations if obs[0] != key])
        for rule in RULES:
            pairs[rule].append(([v for _, v in credit([row], rule, model)], gold))
        signals = rollout_signals(row)
        pairs["length"].append(([w["call"]["completion_tokens"] for w, _, _ in signals], gold))
        pooled.extend((key, float(row["em"]), m, u, target) for (_, m, u), target in zip(signals, gold, strict=True))

    tasks, y, m, u, g = map(np.asarray, zip(*pooled, strict=True))
    x = np.column_stack([y, m, u, y * m, y * u])
    fused = np.empty(len(g))
    for task in set(tasks):
        test = tasks == task
        fitted = fit_logistic(x[~test], g[~test])
        fused[test] = predict(fitted, x[test])
    replication = {}
    for name, sig in zip(("Y", "M", "U", "fused"), (y, m, u, fused), strict=True):
        r = correlations(stats_block(sig, g))
        replication[name] = float(r ** 2) if np.isfinite(r) else None
    return {"tasks": len(rows), "eligible_outputs": len(g), "median_seconds": median(r["seconds"] for r in rows),
            "em": float(np.mean([r["em"] for r in rows])), "raw_r_squared": replication,
            "credit": {rule: cluster_correlation(pairs[rule]) for rule in pairs}, **audit_metrics(audits)}


def stage_a():
    labels_path = ROOT / "data/raw/musique_dev.jsonl"
    records = {p.id: p for p in load_problems("musique", "dev")}
    inputs = [labels_path, ROOT / "data/musique/dev.jsonl",
              ROOT / "amend/AMENDMENT_10_credit_rules_T1.md", ROOT / "amend/AMENDMENT_10_credit_signals_v3.py"]
    results, priors = {}, {}
    for base in BASES:
        results[base] = {}
        for width in (4, 16):
            paths = sorted((SMOKE / base / f"b{width}").glob("*.json"))
            if not paths:
                continue
            inputs.extend(paths)
            rows = [read(path) for path in paths]
            labels = gold_labels("dev", {row["problem"] for row in rows})
            results[base][str(width)] = stage_a_cell(rows, records, labels)
            if width == 16:
                priors[base] = outcome_observations(rows)
                results[base][str(width)]["registered_r_squared"] = dict(zip(("Y", "M", "U", "fused"), REGISTERED[base], strict=True))
    write_json(OUT / "outcome_prior.json", priors)
    write_json(OUT / "stage_a.json", {"results": results, "inputs": [source(p) for p in inputs],
                                     "scripts": [source(ROOT / f"code/swarm/{name}.py") for name in
                                                 ("ours_v3_credit", "ours_v3_report", "scoring", "tasks")]})


if __name__ == "__main__":
    guarded(stage_a)
