"""Read-only (CPU). Paired EM/F1 differences between saved 50-task development readouts.

Usage (from /workspace/arr_swarm/results):
  python3 ../amend/claude_paired_em.py NAME_A=DIR_A NAME_B=DIR_B [...]
Each DIR holds one JSON row per task (ungated evaluation). Prints, for every pair (first argument vs each other),
the paired mean difference with a 95% percentile bootstrap over tasks (10,000 resamples, seed 0), plus
counts of tasks won by each side."""
import json, random, sys
from pathlib import Path


def load(d):
    rows = {}
    for f in sorted(Path(d).glob("*.json")):
        r = json.load(open(f))
        if not isinstance(r, dict) or "em" not in r or "problem" not in r:
            continue  # summaries and other non-row files
        rows[r["problem"]] = (float(r["em"]), float(r["f1"]))
    assert len(rows) == 50, (d, len(rows))
    return rows


args = [a.split("=", 1) for a in sys.argv[1:]]
data = {name: load(d) for name, d in args}
ref_name = args[0][0]
ref = data[ref_name]
for name, _ in args[1:]:
    other = data[name]
    common = sorted(set(ref) & set(other))
    for k, label in ((0, "EM"), (1, "F1")):
        diffs = [ref[p][k] - other[p][k] for p in common]
        rng = random.Random(0)
        boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(10000))
        mean = sum(diffs) / len(diffs)
        line = f"{ref_name} vs {name} {label}: n={len(common)} diff {mean:+.3f} [{boots[249]:+.3f}, {boots[9749]:+.3f}]"
        if k == 0:
            win = sum(d > 0 for d in diffs); loss = sum(d < 0 for d in diffs)
            line += f" | {ref_name} only right {win}, {name} only right {loss}"
        print(line)
