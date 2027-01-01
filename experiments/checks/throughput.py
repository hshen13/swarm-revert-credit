"""Recompute MuSiQue single-GPU rates from the submission's numerical records.

The single agent shares batch time across questions. The swarm timer covers
one search. Rates describe the recorded job schedule, including prompt work.
Nominal board capacity and the vLLM budget are not measured peak allocations.
"""
import argparse
import csv
import hashlib
import json
from math import fsum, isclose
from pathlib import Path
import sys
from zipfile import ZipFile

DIGEST = "ce3f8e364654c017b610dfccc314118ab53af889506c8019f5a7f59f1d7290cf"
GPU_GB = 80
ENGINE_FRACTION = 0.45
SINGLE = ["direct-512", "default-1024", "default-8192", "thinking-8192"]
SWARM = ["F-GS", "F-CS", "S"]


def measurements(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Supply the original Software ZIP.")
    with ZipFile(archive) as z:
        assert b"A800 80GB" in z.read("followup/README.md")
        assert b"ENGINE_MEMORY = 0.45" in z.read("followup/code/swarm/ours_a12.py")
        swarm = json.loads(z.read("followup/observations.json"))["runs"]
        solo = json.loads(z.read("interventions/derived/solo_observations.json"))
        means = json.loads(z.read("interventions/derived/solo_summary.json"))["means"]

    short = [r for i in (1, 2, 3) for r in solo[f"RLOO-s{i}-default-1024"]]
    long = [r for i in (1, 2, 3) for r in solo[f"RLOO-s{i}-default-8192"]]
    assert all(a["prompt_tokens"] == b["prompt_tokens"] for a, b in zip(short, long, strict=True))
    assert max(r["prompt_tokens"] for r in short) + 8192 < 40960
    assert sum(r["cut"] for r in short) == 216
    assert sum(r["cut"] for r in long) == 12
    gains = [a for a, b in zip(short, long) if a["em"] < b["em"]]
    assert len(gains) == 105 and all(a["cut"] for a in gains)
    assert all(a["em"] <= b["em"] for a, b in zip(short, long))

    for method in SINGLE + SWARM:
        key = f"solo-{method}" if method in SINGLE else method
        groups = [solo[f"RLOO-s{i}-{method}"] if method in SINGLE else
                  swarm[f"{method}-s{i}"] for i in (1, 2, 3)]
        assert all(len(rows) == 300 for rows in groups)
        rows = [r for group in groups for r in group]
        assert all(r["wall_seconds_per_item"] > 0 for r in rows)
        seconds = fsum(r["wall_seconds_per_item"] for r in rows)
        tokens = sum(r["completion_tokens"] for r in rows)
        n = len(rows)
        tps = tokens / seconds
        for field in ("wall_seconds_per_item", "completion_tokens", "em", "cut"):
            mean = fsum(r[field] for r in rows) / n
            assert isclose(mean, means[key][field], rel_tol=1e-10), (key, field)
        yield dict(method=key, questions=n, exact_match_pct=100 * means[key]["em"],
                   tokens_per_question=tokens / n, seconds_per_question=seconds / n,
                   questions_per_second=n / seconds, output_tokens_per_second=tps,
                   tokens_per_second_per_nominal_GB=tps / GPU_GB,
                   tokens_per_second_per_configured_GB=tps / (GPU_GB * ENGINE_FRACTION))


def main():
    if not __debug__:
        raise SystemExit("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("software", type=Path)
    parser.add_argument("--output", type=Path, help="new CSV file (default is stdout)")
    args = parser.parse_args()
    rows = list(measurements(args.software))
    stream = args.output.open("x", encoding="utf8", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
