"""Freeze and score the held-out subset that the untrained base vote misses."""
import argparse
import json
from pathlib import Path

import numpy as np

from .information import Bootstrap
from .prepare_data import hash_file
from .runtime import guarded, write_json
from .scoring import parse, score_problem
from .tasks import load_problems


def missed_vote(item, row, samples):
    assert row["problem"] == item.id and len(row["calls"]) == samples
    assert all(not call["adapter"] for call in row["calls"])
    if "vote_sample_correct" in row:
        return not any(row["vote_sample_correct"])
    return not any(score_problem(parse(call["text"], item.task), item)[0] for call in row["calls"])


def freeze(dataset, base_vote, destination):
    if destination.exists():
        raise FileExistsError(destination)
    problems = {p.id: p for p in load_problems(dataset, "test")}
    data = json.loads(base_vote.read_text())
    assert data["settings"]["arm"] == "I1-tok"
    rows = data["episodes"]
    assert len(rows) == len(problems) and {row["problem"] for row in rows} == set(problems)
    unreachable = []
    for row in rows:
        item = problems[row["problem"]]
        if missed_vote(item, row, data["settings"]["vote_samples"]):
            unreachable.append(item.id)
    write_json(destination, {"dataset": dataset, "base_vote_sha256": hash_file(base_vote),
                             "test_problems": len(problems), "problem_ids": sorted(unreachable)})


def measure(frozen_subset, methods, destination):
    subset = json.loads(frozen_subset.read_text())["problem_ids"]
    measured = {}
    plan = Bootstrap.create(subset) if subset else None
    for method, path in methods.items():
        rows = json.loads(path.read_text())["episodes"]
        by_problem = {row["problem"]: row["em"] for row in rows}
        assert len(by_problem) == len(rows) and set(subset) <= by_problem.keys()
        values = np.array([by_problem[pid] for pid in subset])
        interval = np.quantile(values[plan.draws].mean(axis=1), (0.025, 0.975)).tolist() if plan else None
        measured[method] = {"share": float(values.mean()) if plan else None, "interval": interval,
                            "sha256": hash_file(path)}
    write_json(destination, {"subset_sha256": hash_file(frozen_subset), "problems": len(subset), "methods": measured})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze")
    freezing.add_argument("dataset")
    freezing.add_argument("base_vote", type=Path)
    freezing.add_argument("destination", type=Path)
    measurement = commands.add_parser("measure")
    measurement.add_argument("subset", type=Path)
    measurement.add_argument("destination", type=Path)
    measurement.add_argument("method_outputs", nargs="+", metavar="METHOD=PATH")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.dataset, args.base_vote, args.destination)
    else:
        methods = dict(value.split("=", 1) for value in args.method_outputs)
        measure(args.subset, {name: Path(path) for name, path in methods.items()}, args.destination)


if __name__ == "__main__":
    guarded(main)
