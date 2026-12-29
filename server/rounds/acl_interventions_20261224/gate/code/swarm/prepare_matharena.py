"""Materialize the pinned A15 ArXivMath and SmallMath partitions."""
from collections import Counter
from dataclasses import asdict
import json

from .prepare_data import hash_file, order, parquet_rows
from .runtime import ROOT, SEED, guarded, write_json
from .tasks import ARXIVMATH_MONTHS, ARXIVMATH_TRAINING, Problem

SOURCE = ROOT / "data/raw/matharena/manifest.json"


def paper_id(value):
    # The oldest two monthly releases stored the five-digit suffix as a float.
    if isinstance(value, float):
        return f"{value:.5f}"
    return value.strip().lower().removeprefix("arxiv:").split("v", 1)[0]


def save(destination, splits, source, **metadata):
    folder = ROOT / "data" / destination
    folder.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, rows in splits.items():
        path = folder / f"{split}.jsonl"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            for problem in rows:
                row = asdict(problem)
                del row["split"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
        summary[split] = {"rows": len(rows), "sha256": hash_file(path)}
    write_json(folder / "manifest.json", {**source, "seed": SEED, "splits": summary, **metadata})
    print(destination, {name: record["rows"] for name, record in summary.items()}, flush=True)


def raw(source):
    path = ROOT / source["path"]
    assert hash_file(path) == source["sha256"]
    data = list(parquet_rows([path]))
    assert len(data) == source["rows"]
    return data


def prepare():
    sources = json.loads(SOURCE.read_text())
    test_papers = set()
    for name in ARXIVMATH_MONTHS:
        source = sources[name.replace("_", "-")]
        data = raw(source)
        papers = {str(row["problem_idx"]): paper_id(row["source"]) for row in data}
        assert len(papers) == len(data)
        test_papers.update(papers.values())
        month = name.split("_")[1][:2]
        problems = [Problem(f'{name}:{row["problem_idx"]}', "T2", "", row["problem"], (row["answer"],))
                    for row in data]
        save(name, {"test": problems}, source, source_month=f"2026-{month}", paper_ids=papers)

    source = sources["arxivmath-training"]
    data = raw(source)
    problems, licenses, removed = [], {}, []
    for index, row in enumerate(data):
        paper = paper_id(row["paper_id"])
        key = f"{ARXIVMATH_TRAINING}:{paper}:{index}"
        assert row["license"]
        licenses[key] = row["license"]
        if paper in test_papers:
            removed.append(key)
        else:
            problems.append(Problem(key, "T2", "", row["question"], (row["answer"],)))
    ordered = order(problems)
    save(ARXIVMATH_TRAINING, {"dev": ordered[:200], "train": ordered[200:]}, source,
         excluded_test_source_rows=len(removed), excluded_ids=removed, row_licenses=licenses)

    source = sources["smallmath"]
    problems = [Problem(f'smallmath:{row["stable_id"]}', "T2", "", row["problem"], (row["answer"],),
                        difficulty=str(row["level"])) for row in raw(source)]
    counts = Counter(problem.difficulty for problem in problems)
    assert counts == {str(level): 100 for level in range(1, 7)}
    assert len({problem.id for problem in problems}) == len(problems)
    save("smallmath", {"test": sorted(problems, key=lambda p: (p.difficulty, p.id))}, source, level_counts=counts)


if __name__ == "__main__":
    guarded(prepare)
