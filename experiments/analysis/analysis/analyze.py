"""Paired QA memory comparisons on a complete sealed, numeric metrics array."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import io
import json
import math

import numpy as np

N, K, REPS, SEED = 300, 164, 10000, 20261221
HELD_SHA = "598dccfb16ce25b43fba3db57c9ffe87b08530683bb2bf73e3a21ec05cc67005"
CLUSTER_SHA = "10c075662e200426e36036a3090c397b5484aa7bb2361d712096ed7146c7fc53"
CLUSTERS = Path(__file__).with_name("clusters.json")
POLICIES = {"base": ("base",), **{k: tuple(f"{k}-s{s}" for s in (1, 2, 3)) for k in ("S", "F-CS")}}
ALL = tuple(p for family in POLICIES.values() for p in family)
MEMORIES = ("full", "recent", "bm25", "scale", "clean")
PAIRS = tuple((m, "full") for m in MEMORIES[1:]) + (("scale", "bm25"),)
COST = ("calls", "prompt_tokens", "completion_tokens", "cut", "cleaner_calls",
        "invalid_cleaner", "read_changes", "board_drop")
FIELDS = ("em", "f1", *COST)
EXTRA = ("reads", "trimmed", "skipped_cleaner", "reranked", "shown_cards", "hidden_cards",
         "posted", "cached_prompt_tokens", "cut_calls", "parsable", "reader_calls")
TOTAL = len(ALL) * len(MEMORIES) * N


def check(test, message):
    if not test:
        raise ValueError(message)


def order_sha(split):
    ids = split["held"]
    check(isinstance(ids, list) and len(ids) == N and len(set(ids)) == N and
          all(isinstance(k, str) and "\n" not in k for k in ids), "invalid held IDs")
    return sha256("\n".join(ids).encode()).hexdigest()


def clusters(ids_sha, path=CLUSTERS):
    check(ids_sha == HELD_SHA, "the source item order differs from split.json held")
    groups = json.loads(Path(path).read_bytes())
    check(sha256(json.dumps(groups, separators=(",", ":")).encode()).hexdigest() == CLUSTER_SHA,
          "support-cluster index drift")
    counts = Counter(groups)
    check(len(groups) == N and set(counts) == set(range(K)) and
          sum(c == 1 for c in counts.values()) == 121 and max(counts.values()) == 14,
          "support-cluster membership differs from the frozen cohort")
    return np.array(groups, dtype=np.int64)


def index(rows):
    """Use explicit item keys, never file order. Fail closed on missing trajectories."""
    check(isinstance(rows, list) and len(rows) == TOTAL, f"expected {TOTAL} metrics rows")
    bank = {(p, m): [None] * N for p in ALL for m in MEMORIES}
    present = set().union(*(row.keys() for row in rows if isinstance(row, dict)))
    fields = FIELDS + tuple(k for k in EXTRA if k in present)
    need = {"policy", "memory", "item", *fields}
    for n, row in enumerate(rows):
        check(isinstance(row, dict) and need.issubset(row), f"missing field at row {n}")
        p, m, j = (row[k] for k in ("policy", "memory", "item"))
        check(p in ALL and m in MEMORIES and type(j) is int and 0 <= j < N,
              f"invalid assignment at row {n}")
        check(bank[p, m][j] is None, f"duplicate trajectory {p} {m} {j}")
        for k in fields:
            x = row[k]
            check(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0, f"invalid {k} at row {n}")
            if k in {"em", "cut", "parsable"}:
                check(x in (0, 1), f"nonbinary {k} at row {n}")
            elif k == "f1":
                check(x <= 1, f"F1 must be in [0,1] at row {n}")
            elif k in {"calls", "prompt_tokens", "completion_tokens", "cleaner_calls", "invalid_cleaner"}:
                check(x == int(x), f"nonintegral {k} at row {n}")
        check(row["invalid_cleaner"] <= row["cleaner_calls"], f"cleaner total at row {n}")
        bank[p, m][j] = row
    check(all(None not in v for v in bank.values()), "incomplete pairing")
    return {(family, m): {k: np.array([[row[k] for row in bank[p, m]] for p in policies],
                                       dtype=np.int64 if k == "em" else np.float64)
                           for k in fields}
            for family, policies in POLICIES.items() for m in MEMORIES}


def exact(sums):
    """Exact two-sided sign-flip distribution on integer support-cluster sums."""
    values = list(sums)
    check(all(isinstance(x, (int, np.integer)) for x in values), "integer cluster sums required")
    observed = abs(sum(map(int, values)))
    mass = {0: 1}
    k = 0
    for w in map(int, values):
        if w == 0:
            continue
        updated = Counter()
        for j, ways in mass.items():
            updated[j + w] += ways
            updated[j - w] += ways
        mass = updated
        k += 1
    check(sum(mass.values()) == 2**k, "invalid permutation mass")
    return Fraction(sum(v for j, v in mass.items() if abs(j) >= observed), 2**k), k


def holm(probabilities):
    order = sorted(range(len(probabilities)), key=probabilities.__getitem__)
    adj = [None] * len(order)
    running = Fraction(0)
    for j, i in enumerate(order):
        running = min(Fraction(1), max(running, probabilities[i] * (len(order) - j)))
        adj[i] = running
    return adj


def resampling(labels):
    """Multiplicities of sampled components. Keep the question denominator random."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(K, size=(REPS, K), dtype=np.int64)
    weights = np.array([np.bincount(b, minlength=K) for b in draws], dtype=np.int64)
    return weights, weights @ np.bincount(labels, minlength=K)


def describe(family, memory, data):
    scores = data["em"]
    n = scores.size
    diagnostics = COST + tuple(k for k in EXTRA if k in data)
    cleaner_calls = data["cleaner_calls"].sum()
    return dict(family=family, memory=memory, questions=N, episodes=n,
                correct=int(scores.sum()), em_pct=100 * float(scores.mean()),
                successes_per_seed=scores.sum(axis=1).tolist(),
                em_pct_per_seed=(100 * scores.mean(axis=1)).tolist(),
                f1_pct=100 * float(data["f1"].mean()),
                cut_pct=100 * float(data["cut"].mean()),
                invalid_cleaner_pct=(100 * float(data["invalid_cleaner"].sum() / cleaner_calls)
                                     if cleaner_calls else None),
                **{k: float(data[k].mean()) for k in diagnostics},
                totals={k: float(data[k].sum()) for k in diagnostics})


def compare(name, left, right, em, f1, labels, bootstrap):
    # Every cluster receives a single random sign. Match seed indices first.
    d = em.sum(axis=0)
    grouped = np.zeros(K, dtype=np.int64)
    np.add.at(grouped, labels, d)
    p, nonzero = exact(grouped)
    weights, sizes = bootstrap
    samples = (weights @ grouped) / (sizes * em.shape[0])
    low, high = 100 * np.quantile(samples, [.025, .975], method="linear")
    data = dict(family=name, memory=left, reference=right,
                em_delta_pp=100 * float(em.mean()), ci_low=float(low), ci_high=float(high),
                per_seed_pp=(100 * em.mean(axis=1)).tolist(), f1_delta_pp=100 * float(f1.mean()),
                wins=int(np.count_nonzero(d > 0)), ties=int(np.count_nonzero(d == 0)),
                losses=int(np.count_nonzero(d < 0)), nonzero_clusters=nonzero,
                p_two_sided=float(p), exact_p=str(p))
    return data, p


def adjusted(series):
    rows, probabilities = zip(*series)
    for row, p in zip(rows, holm(probabilities), strict=True):
        row.update(p_holm=float(p), exact_holm=str(p))
    return list(rows)


def analyze(rows, ids_sha):
    labels = clusters(ids_sha)
    table = index(rows)
    bootstrap = resampling(labels)
    means = [describe(f, m, x) for (f, m), x in table.items()]

    def diff(f, m, ref, k):
        return table[f, m][k] - table[f, ref][k]

    main = [compare(f, m, ref, diff(f, m, ref, "em"), diff(f, m, ref, "f1"), labels, bootstrap)
            for f in POLICIES for m, ref in PAIRS]
    interactions = []
    for m in MEMORIES[1:]:
        em, f1 = (diff("S", m, "full", k) - diff("F-CS", m, "full", k) for k in ("em", "f1"))
        interactions.append(compare("S - F-CS", m, "full", em, f1, labels, bootstrap))
    check((len(means), len(main), len(interactions)) == (15, 15, 4), "incomplete planned comparisons")
    return dict(design=dict(n_questions=N, n_clusters=K, n_episodes=TOTAL, held_ids_sha256=ids_sha,
                            cluster_index_sha256=CLUSTER_SHA, seeds=POLICIES,
                            bootstrap_draws=REPS, generator="PCG64", rng_seed=SEED,
                            estimand="Question-weighted mean of paired seed-averaged EM differences",
                            ci="Pointwise percentile 95% intervals from paired support-cluster resampling",
                            test="Exact two-sided cluster sign flips on EM, absolute tails including ties",
                            multiplicity="Separate Holm adjustments over 15 contrasts and 4 interactions"),
                means=means, contrasts=adjusted(main), interactions=adjusted(interactions))


def vector(xs, decimals=2):
    return " / ".join(f"{x:.{decimals}f}" for x in xs)


def report(result):
    lines = [
        "# Online whiteboard memory on MuSiQue", "",
        "All conditions use the same 300 questions. Base has one run. S (Revert Credit) and "
        "F-CS (Card only) each have three checkpoints, shown in seed order. The cohort had "
        "already been examined, so these comparisons are exploratory.", "",
        "## Accuracy and cost per episode", "",
        "| Policy | Memory | EM (%) | EM by seed (%) | F1 (%) | Calls | Input tokens | Output tokens | Truncated (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in result["means"]:
        lines.append(f'| {r["family"]} | {r["memory"]} | {r["em_pct"]:.2f} | {vector(r["em_pct_per_seed"])} | '
                     f'{r["f1_pct"]:.2f} | {r["calls"]:.2f} | {r["prompt_tokens"]:.1f} | '
                     f'{r["completion_tokens"]:.1f} | {r["cut_pct"]:.2f} |')
    lines.extend(["", "## Memory diagnostics", "",
                  "Calls to the cleaner, invalid cleaner outputs, read changes and board drops are "
                  "averages over all episodes. The last column counts invalid outputs across the entire condition.",
                  "", "| Policy | Memory | Episodes | Cleaner calls | Invalid | Read changes | Board drops | Invalid total |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in result["means"]:
        lines.append(f'| {r["family"]} | {r["memory"]} | {r["episodes"]} | {r["cleaner_calls"]:.3f} | '
                     f'{r["invalid_cleaner"]:.3f} | {r["read_changes"]:.3f} | {r["board_drop"]:.3f} | '
                     f'{int(r["totals"]["invalid_cleaner"])} |')
    extras = [k for k in EXTRA if k in result["means"][0]]
    if extras:
        lines.extend(["", "### Additional counts per episode", "",
                      "| Policy | Memory | " + " | ".join(k.replace("_", " ").capitalize() for k in extras) + " |",
                      "|---|---|" + "---:|" * len(extras)])
        for r in result["means"]:
            lines.append(f'| {r["family"]} | {r["memory"]} | ' + " | ".join(f"{r[k]:.3f}" for k in extras) + " |")
    lines.extend(["", "## Paired comparisons", "",
                  "Differences are in percentage points, with checkpoints averaged within question. "
                  "Question wins, ties and losses use the sign of that paired difference. Each interval "
                  "uses 10,000 paired draws of 164 support clusters with replacement, weighted by the "
                  "number of questions sampled. Intervals condition on these checkpoints and are pointwise. "
                  "Two-sided exact sign flips use one sign per support cluster. Holm adjustment covers all "
                  "15 EM comparisons together and the four EM interactions separately. F1 differences are descriptive."])
    for key in ("contrasts", "interactions"):
        if key == "interactions":
            lines.extend(["", "## Memory effects by checkpoint family", "",
                          "Each interaction subtracts the change for Card only from the change for Revert Credit. "
                          "Both changes use full memory as their reference."])
        lines.extend(["", "| Policy | Memory difference | EM | 95% interval | F1 | W / T / L | Raw p | Holm p |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for r in result[key]:
            lines.append(f'| {r["family"]} | {r["memory"]} − {r["reference"]} | {r["em_delta_pp"]:+.2f} | '
                         f'[{r["ci_low"]:+.2f}, {r["ci_high"]:+.2f}] | {r["f1_delta_pp"]:+.2f} | '
                         f'{r["wins"]} / {r["ties"]} / {r["losses"]} | {r["p_two_sided"]:.5g} | {r["p_holm"]:.5g} |')
    return "\n".join(lines) + "\n"


def csv_text(rows):
    csv_rows = []
    for row in rows:
        data = {}
        for key, value in row.items():
            if isinstance(value, dict):
                data.update({k + "_total": v for k, v in value.items()})
            elif isinstance(value, list):
                data.update({f"{key}_{j + 1}": x for j, x in enumerate(value)})
            else:
                data[key] = value
        csv_rows.append(data)
    stream = io.StringIO()
    fields = list(dict.fromkeys(k for row in csv_rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(csv_rows)
    return stream.getvalue()


def write(out, result):
    payloads = {"analysis.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
                "REPORT.md": report(result)}
    for k in ("means", "contrasts", "interactions"):
        payloads[k + ".csv"] = csv_text(result[k])
    out.mkdir(parents=True, exist_ok=True)
    pending = []
    for name, content in payloads.items():
        path = out / name
        raw = content.encode()
        check(not path.is_symlink(), f"refusing a symbolic link {path}")
        if path.exists():
            check(path.read_bytes() == raw, f"refusing to replace different output {path}")
        else:
            pending.append((path, raw))
    for path, raw in pending:
        with path.open("xb") as f:
            f.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids-sha256", help="Digest computed from the ordered held IDs by the sealed collector")
    group.add_argument("--split", type=Path, help="Original split.json containing the held ID list")
    args = parser.parse_args()
    ids_sha = args.ids_sha256 if args.split is None else order_sha(json.loads(args.split.read_bytes()))
    raw = args.metrics.read_bytes()
    result = analyze(json.loads(raw), ids_sha)
    result["provenance"] = dict(metrics_sha256=sha256(raw).hexdigest(),
                                analyzer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                                index_order_check="split" if args.split else "collector digest",
                                numpy=np.__version__)
    out = args.out or args.metrics.parent / "analysis"
    write(out, result)
    print(f"{TOTAL} rows, 15 means, 15 contrasts and 4 interactions. Report saved to {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
