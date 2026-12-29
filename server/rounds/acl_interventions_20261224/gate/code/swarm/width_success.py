"""Estimate A22 success curves from saved, independent single-agent samples."""
import ijson
import numpy as np

from .information import Bootstrap
from .runtime import MODELS, ROOT, SEED, write_json
from .scoring import canonical, parse, score
from .smoke_report import hash_file, local
from .tasks import ARXIVMATH_TRAINING, T2_TEST_SETS, load_problems, stable_seed
from .width_decode import OUT, WIDTHS

DRAWS = 1000
ARMS = ("I1", "I1-tok")
METRICS = ("any_correct", "vote")
PILOT = ROOT / "results/pilot/seed"
SMOKE = ROOT / "results/smoke/inference"


def methods(model, dataset):
    for arm in ARMS:
        pilot = PILOT / model / dataset / f"{arm}.json"
        if pilot.is_file():
            yield pilot, arm, "pilot"
            continue
        options = [SMOKE / model / "qualified" / f"{dataset}_{arm}.json",
                   SMOKE / model / f"{dataset}_{arm}.json"]
        for path in options:
            if path.is_file():
                yield path, arm, "smoke"
                break


def subsample(keys, correct, widths, seed):
    labels = {None: 0}
    codes = np.array([labels.setdefault(key, len(labels)) for key in keys])
    valid = np.asarray(correct, dtype=bool)
    rng = np.random.default_rng(seed)
    order = rng.random((DRAWS, len(keys))).argsort(axis=1)
    rows = np.arange(DRAWS)[:, None]
    result = {}
    for width in widths:
        indices = np.sort(order[:, :width], axis=1)
        chosen = codes[indices]
        counts = np.zeros((DRAWS, len(labels)), dtype=np.int16)
        np.add.at(counts, (rows, chosen), 1)
        counts[:, 0] = 0
        frequencies = counts[rows, chosen]
        first_winner = indices[np.arange(DRAWS), frequencies.argmax(axis=1)]
        result[str(width)] = {"any_correct": float(valid[indices].any(axis=1).mean()),
                              "vote": float((valid[first_winner] & (codes[first_winner] != 0)).mean())}
    return result


def write_row(model, task, dataset, path, arm, stage):
    if task == "T2":
        with path.open("rb") as stream:
            samples = next(ijson.items(stream, "settings.vote_samples"), None)
        if arm != "I1-tok" or samples is None or samples < 16:
            return None
    split = "test" if task == "T2" and dataset != ARXIVMATH_TRAINING and stage == "pilot" else "dev"
    if dataset in T2_TEST_SETS and stage == "smoke":
        split = "smoke"
    problems = {problem.id: problem for problem in load_problems(dataset, split)}
    per_problem = {}
    with path.open("rb") as stream:
        for row in ijson.items(stream, "episodes.item", use_float=True):
            problem = problems[row["problem"]]
            calls = [call for call in row["calls"] if call["action"].startswith("sample:")]
            assert len({call["seed"] for call in calls}) == len(calls)
            parsed = [parse(call["text"], task) for call in calls]
            keys = [canonical(answer, task) if answer is not None else None for answer in parsed]
            correct = (row["vote_sample_correct"] if task == "T2" else
                       [bool(score(answer, problem.answers, task)[0]) for answer in parsed])
            assert len(keys) == len(correct)
            widths = [width for width in WIDTHS if width <= len(keys)]
            per_problem[problem.id] = {
                "samples": len(keys), "distinct_completions": len({tuple(call["completion_ids"]) for call in calls}),
                "none_correct": not any(correct),
                "curves": subsample(keys, correct, widths, stable_seed(SEED, model, dataset, arm, problem.id)),
            }
    if not per_problem:
        return None
    bootstrap = Bootstrap.create(per_problem)
    widths = [str(width) for width in WIDTHS if all(str(width) in row["curves"] for row in per_problem.values())]
    curves = {}
    for width in widths:
        curves[width] = {}
        for metric in METRICS:
            values = np.array([per_problem[problem]["curves"][width][metric] for problem in bootstrap.problems])
            ci = np.quantile(values[bootstrap.draws].mean(axis=1), [0.025, 0.975])
            curves[width][metric] = {"mean": float(values.mean()), "ci95": ci.tolist(), "elasticity": None}
    for before, after in zip(widths, widths[1:]):
        for metric in METRICS:
            low, high = curves[before][metric]["mean"], curves[after][metric]["mean"]
            if low > 0 and high > 0:
                curves[after][metric]["elasticity"] = float(np.log(high / low) / np.log(int(after) / int(before)))
    destination = OUT / "success" / model / f"{dataset}_{arm}.json"
    write_json(destination, {"base": model, "task": task, "dataset": dataset, "arm": arm, "stage": stage,
                             "source": local(path), "source_sha256": hash_file(path), "problems": len(per_problem),
                             "draws_per_problem": DRAWS, "seed": SEED, "curves": curves,
                             "none_correct_share": sum(row["none_correct"] for row in per_problem.values()) / len(per_problem),
                             "per_problem": per_problem})
    return destination


def main():
    outputs = []
    for model in MODELS:
        for task, datasets in (("T1", ("musique", "hotpot")), ("T2", (ARXIVMATH_TRAINING, *T2_TEST_SETS))):
            for dataset in datasets:
                for path, arm, stage in methods(model, dataset):
                    destination = write_row(model, task, dataset, path, arm, stage)
                    if destination is not None:
                        outputs.append(local(destination))
                        print(destination.relative_to(ROOT), flush=True)
    write_json(OUT / "success/index.json", {"rows": outputs})


if __name__ == "__main__":
    main()
