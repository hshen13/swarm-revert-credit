# -*- coding: utf-8 -*-
"""Read-only CPU measurements, part 2 of the KV-cache and concurrency chapters.  Aggregates only.

 A20  outputs written in waves that the run discarded (the answerer had already answered): how many, what the check says
 A21  where in an output a token costs wall time: probability that all other outputs of the wave have ended before token t
 A22  two-term wave time  W * (longest output) + w * (all tokens)  against the measured wave time
"""
from collections import Counter
from statistics import mean, median

import numpy as np

from swarm.ours_v3 import CELLS, OUT as SMOKE, problems, read
from swarm.ours_v3_credit import OUT as CREDIT

FIT = {"qwen35_9b": (0.00987, 0.000520), "gemma4_12b": (0.01844, 0.000030)}


def a20(name, rows):
    used = unused = 0
    status = Counter()
    for row in rows:
        for wave in row["waves"]:
            for w in wave["readers"]:
                if w["used"]:
                    used += 1
                else:
                    unused += 1
                    status[w["check"]] += 1
    print(f"   {name:<24} outputs used {used}, discarded {unused} ({unused / (used + unused):.3f} of all outputs); "
          f"check of the discarded ones {dict(status.most_common())}")


def a21(name, rows, width):
    lens = [w["call"]["completion_tokens"] for row in rows for wave in row["waves"] if wave["wave"] == 1 for w in wave["readers"]]
    x = np.asarray(lens)
    out = []
    for t in (8, 16, 32, 48, 56, 60, 63):
        f = np.mean(x < t)
        out.append(f"t={t}: {f ** (width - 1):.3f}")
    print(f"   {name:<24} wave-1 outputs {len(x)}; P(all {width - 1} others ended before token t), independent draws:  " + "  ".join(out))


def a22(name, rows, base):
    big, small = FIT[base]
    pred, obs, share = [], [], []
    for row in rows:
        for wave in row["waves"]:
            calls = [w["call"] for w in wave["readers"]]
            if len(calls) < 2 or wave["wave"] != 1:
                continue
            ls = [c["completion_tokens"] for c in calls]
            first = min(c["first_token_time"] for c in calls)
            last = max(c["last_token_time"] for c in calls)
            a, b = big * (max(ls) - 1), small * (sum(ls) - len(ls))
            pred.append(a + b)
            obs.append(last - first)
            share.append(a / (a + b) if a + b else 0)
    print(f"   {name:<24} wave-1 decode time: measured mean {mean(obs):.3f} s, median {median(obs):.3f}; two-term model mean {mean(pred):.3f}, median {median(pred):.3f};"
          f" share of the longest-output term {mean(share):.2f}; corr {np.corrcoef(pred, obs)[0, 1]:.2f}")


def main():
    items = problems()
    dev = {(base, width): [read(SMOKE / base / f"b{width}" / f"{item.id.replace(':', '_')}.json") for item in items]
           for base, widths in CELLS.items() for width in widths}
    train = read(CREDIT / "qwen35_9b" / "C1" / "update_1" / "rollout.json")["rows"]
    print("A20  outputs in discarded waves")
    for (base, width), rows in dev.items():
        a20(f"{base} B={width}", rows)
    a20("training qwen35_9b B=16", train)
    print("A21  where a token costs wall time")
    for (base, width), rows in dev.items():
        a21(f"{base} B={width}", rows, width)
    print("A22  two-term wave time")
    for (base, width), rows in dev.items():
        a22(f"{base} B={width}", rows, base)
    print("A22b least-squares fit of  decode time = W*(longest-1) + w*(tokens-count)  on all waves of a base (no intercept)")
    for base, widths in CELLS.items():
        X, y, tag = [], [], []
        for width in widths:
            for row in dev[base, width]:
                for wave in row["waves"]:
                    calls = [w["call"] for w in wave["readers"]]
                    if len(calls) < 2:
                        continue
                    ls = [c["completion_tokens"] for c in calls]
                    X.append([max(ls) - 1, sum(ls) - len(ls)])
                    y.append(max(c["last_token_time"] for c in calls) - min(c["first_token_time"] for c in calls))
                    tag.append(width)
        X, y, tag = np.asarray(X, float), np.asarray(y), np.asarray(tag)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"   {base}: waves {len(y)}; W = {1000 * coef[0]:.2f} ms per step of the longest output, w = {1000 * coef[1]:.3f} ms per token; R2 {r2:.3f}")
        for width in widths:
            m = tag == width
            a, b = coef[0] * X[m, 0], coef[1] * X[m, 1]
            print(f"        B={width:<2}: measured mean {y[m].mean():.3f} s, fitted {pred[m].mean():.3f} s; share of the longest-output term {np.mean(a / np.maximum(a + b, 1e-9)):.2f}")


if __name__ == "__main__":
    main()
