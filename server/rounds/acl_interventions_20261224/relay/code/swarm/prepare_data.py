"""Materialize fixed, disjoint local splits from pinned public data files."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import random
from shutil import copyfile

from .runtime import HUB, ROOT, SEED, guarded, write_json
from .scoring import boxed
from .tasks import Problem

RAW = ROOT / "data/raw"
MUSIQUE_REV = "a7d9f9adf6191604fc67cde318ee1a86fcf7babc"
HIDDENBENCH_REV = "1e3c25b1fd798c6717f4df0463edd3825c8e37f9"
MATH_REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
HOTPOT_REV = "1908d6afbbead072334abe2965f91bd2709910ab"
MATH_CACHE = HUB / "datasets--EleutherAI--hendrycks_math/snapshots" / MATH_REV
HOTPOT_CACHE = HUB / "datasets--hotpotqa--hotpot_qa/snapshots" / HOTPOT_REV / "distractor"
X26 = Path("/workspace/arr_laserread/data/x26")
HARD_MATH = {"AIME26": "aime_2026", "HMMT26": "hmmt_feb_2026"}


def json_rows(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream)


def parquet_rows(paths):
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def order(rows):
    result = sorted(rows, key=lambda row: row.id)
    assert len({row.id for row in result}) == len(result)
    random.Random(SEED).shuffle(result)
    return result


def trainable(train, dev, test=None):
    training, development = order(train), order(dev)
    held_out = order(test) if test is not None else development[200:]
    assert len(training) >= 2000 and len(development) >= 200 and len(held_out) >= 500
    return {"train": training[:2000], "dev": development[:200], "test": held_out[:500]}


def musique_record(row):
    evidence = tuple(f"{p['title']}\n{p['paragraph_text']}" for p in row["paragraphs"])
    supporting = tuple(i for i, p in enumerate(row["paragraphs"]) if p["is_supporting"])
    assert len(supporting) >= 2
    reference = "\n".join(f"{hop['question']} → {hop['answer']}" for hop in row["question_decomposition"])
    return Problem(f"musique:{row['id']}", "T1", "", row["question"],
                   tuple(dict.fromkeys([row["answer"], *row["answer_aliases"]])),
                   evidence, supporting, reference)


def hotpot_record(row):
    context = row["context"]
    evidence = tuple(f"{title}\n{' '.join(sentences)}"
                     for title, sentences in zip(context["title"], context["sentences"]))
    facts = row["supporting_facts"]
    support_titles = set(facts["title"])
    supporting = tuple(i for i, title in enumerate(context["title"]) if title in support_titles)
    if len(supporting) < 2:
        return None
    article = dict(zip(context["title"], context["sentences"]))
    reference = "\n".join(f"{title}: {article[title][i]}"
                          for title, i in zip(facts["title"], facts["sent_id"])
                          if title in article and 0 <= i < len(article[title]))
    return Problem(f"hotpot:{row['id']}", "T1", "", row["question"],
                   (row["answer"],), evidence, supporting, reference)


def math_record(row):
    problem = row["problem"]
    answer = boxed(row["solution"])
    if answer is None:
        return None
    key = hashlib.sha256(problem.encode()).hexdigest()
    return Problem(f"math:{key}", "T2", "", problem, (answer,), reference=row["solution"])


def hiddenbench_record(row):
    shared = "\n".join(row["shared_information"])
    choices = "\n".join(row["possible_answers"])
    question = f"{row['description']}\n\nOptions:\n{choices}\n\nShared facts:\n{shared}"
    assert row["correct_answer"] in row["possible_answers"]
    return Problem(f"hiddenbench:{row['id']}", "T3", "", question, (row["correct_answer"],),
                   tuple(row["hidden_information"]))


def apps_splits(raw, introductory):
    by_difficulty = defaultdict(list)
    for row in json_rows(raw):
        raw_tests = row["input_output"]
        tests = json.loads(raw_tests, parse_int=str) if raw_tests else None
        if not tests or len(tests["inputs"]) < 5 or len(tests["inputs"]) != len(tests["outputs"]):
            continue
        exercise = row["question"]
        if row["starter_code"]:
            exercise += "\n\nStarter code:\n" + row["starter_code"]
        item = Problem(f"apps:{row['id']}", "T4", "", exercise, (), coding_tests=raw_tests,
                       difficulty=row["difficulty"])
        by_difficulty[item.difficulty].append(item)
    divisions = {level: order(items) for level, items in by_difficulty.items()}
    if introductory:
        items = divisions["introductory"]
        return {"train": items[200:], "dev": items[:200]}
    total = sum(map(len, divisions.values()))
    shares = {level: divmod(len(items) * 200, total) for level, items in divisions.items()}
    counts = {level: share[0] for level, share in shares.items()}
    by_remainder = sorted(shares, key=lambda level: (-shares[level][1], level))
    for level in by_remainder[:200 - sum(counts.values())]:
        counts[level] += 1
    development = order(item for level, items in divisions.items() for item in items[:counts[level]])
    training = order(item for level, items in divisions.items() for item in items[counts[level]:])
    assert len(development) == 200 and len(training) == total - 200
    return {"train": training, "dev": development}


def livecodebench_record(row):
    metadata = json.loads(row["metadata"])
    question = row["question_content"]
    if row["starter_code"]:
        question += "\n\nStarter code:\n" + row["starter_code"]
    tests = json.dumps({"public": row["public_test_cases"], "private": row["private_test_cases"],
                        "fn_name": metadata.get("func_name")})
    return Problem(f"lcb:{row['platform']}:{row['question_id']}", "T4", "", question, (),
                   coding_tests=tests, difficulty=row["difficulty"], release_date=row["contest_date"])


@dataclass(frozen=True)
class LiveCodeBenchRow:
    id: str
    path: Path
    offset: int

    def read(self):
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            return livecodebench_record(json.loads(stream.readline()))


def livecodebench_rows(paths):
    for path in paths:
        with path.open("rb") as stream:
            offset = stream.tell()
            while line := stream.readline():
                row = json.loads(line)
                yield LiveCodeBenchRow(f"lcb:{row['platform']}:{row['question_id']}", path, offset)
                offset = stream.tell()


def prepare(name):
    excluded = {}
    if name == "livecodebench":
        source = json.loads((RAW / "livecodebench_lite.manifest.json").read_text())
        sources = [RAW / "livecodebench_lite" / name for name in source["files"]]
        metadata = (source["source"], source["revision"], source["license"])
        records = order(livecodebench_rows(sources))
        assert len(records) >= 508
        splits = {"smoke": records[:8], "test": records[8:508]}
    elif name in ("apps", "apps_intro"):
        raw = RAW / "apps_train.jsonl"
        source = json.loads((RAW / "apps_train.manifest.json").read_text())
        assert hash_file(raw) == source["sha256"]
        sources = [raw]
        metadata = (source["source"], source["revision"], source["license"])
        splits = apps_splits(raw, introductory=name == "apps_intro")
    elif name in HARD_MATH:
        subdir = HARD_MATH[name]
        manifest = X26 / "MANIFEST.json"
        source = X26 / subdir / "test.jsonl"
        entry = next(row for row in json.loads(manifest.read_text())["datasets"]
                     if row["path"] == f"data/x26/{subdir}/test.jsonl")
        assert not entry["gated"] and hash_file(source) == entry["sha256"]
        archive = RAW / "x26" / subdir
        archive.mkdir(parents=True, exist_ok=True)
        copyfile(manifest, archive.parent / manifest.name)
        for filename in ("test.jsonl", "test_summary.json"):
            copyfile(source.with_name(filename), archive / filename)
        sources = [archive / source.name, archive / "test_summary.json", archive.parent / manifest.name]
        metadata = (f"https://huggingface.co/datasets/{entry['source']}", entry["revision"], entry["license"])
        records = order(Problem(f"{name}:{row['id']}", "T2", "", row["problem"], (str(row["answer"]),))
                        for row in json_rows(sources[0]))
        assert len(records) == entry["rows"]
        splits = {"smoke": records[:8], "test": records[8:]}
    elif name == "musique":
        train, dev = (RAW / f"musique_{split}.jsonl" for split in ("train", "dev"))
        convert = lambda p: (musique_record(row) for row in json_rows(p) if row["answerable"])
        sources = [train, dev]
        metadata = ("https://huggingface.co/datasets/voidful/MuSiQue", MUSIQUE_REV, "CC-BY-4.0")
        splits = trainable(convert(train), convert(dev))
    elif name == "hotpot":
        train, dev = (sorted(HOTPOT_CACHE.glob(f"{split}-*.parquet")) for split in ("train", "validation"))
        convert = lambda paths: filter(None, (hotpot_record(row) for row in parquet_rows(paths)))
        sources = train + dev
        metadata = ("https://huggingface.co/datasets/hotpotqa/hotpot_qa", HOTPOT_REV, "CC-BY-SA-4.0")
        splits = trainable(convert(train), convert(dev))
    elif name == "math":
        train, test = (sorted(MATH_CACHE.glob(f"*/{split}-*.parquet")) for split in ("train", "test"))
        sources = train + test
        metadata = ("https://huggingface.co/datasets/EleutherAI/hendrycks_math", MATH_REV, "MIT")
        def convert(paths):
            for row in parquet_rows(paths):
                if row["level"] != "Level 5":
                    continue
                record = math_record(row)
                if record is None:
                    excluded[hashlib.sha256(row["problem"].encode()).hexdigest()] = "empty reference box"
                else:
                    yield record

        original_train = order(convert(train))
        splits = {"train": original_train[200:2200], "dev": original_train[:200],
                  "test": order(convert(test))[:500]}
        assert [len(rows) for rows in splits.values()] == [2000, 200, 500]
    else:
        path = RAW / "hiddenbench.json"
        sources = [path]
        metadata = ("https://huggingface.co/datasets/YuxuanLi1225/HiddenBench", HIDDENBENCH_REV, "MIT")
        records = order(hiddenbench_record(row) for row in json.loads(path.read_text()))
        splits = {"smoke": records[:8], "test": records[8:]}
    ids = [row.id for rows in splits.values() for row in rows]
    assert len(ids) == len(set(ids)), f"Overlapping {name} splits"
    destination = ROOT / "data" / name
    destination.mkdir(parents=True, exist_ok=True)
    output = {}
    for split, rows in splits.items():
        path = destination / f"{split}.jsonl"
        temp = path.with_suffix(".tmp")
        with temp.open("w") as stream:
            for row in rows:
                if isinstance(row, LiveCodeBenchRow):
                    row = row.read()
                record = asdict(replace(row, reference=None)) if split in ("smoke", "test") else asdict(row)
                del record["split"]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temp.replace(path)
        output[split] = {"count": len(rows), "sha256": hash_file(path)}
    url, revision, license_name = metadata
    manifest = {
        "url": url, "revision": revision, "license": license_name, "seed": SEED,
        "source_sha256": {str(path): hash_file(path) for path in sources}, "splits": output,
        "excluded": excluded,
    }
    write_json(destination / "manifest.json", manifest)
    print(name, {split: info["count"] for split, info in output.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+",
                        choices=("musique", "math", "hiddenbench", "hotpot", "apps", "apps_intro",
                                 "livecodebench", *HARD_MATH))
    for dataset in parser.parse_args().datasets:
        prepare(dataset)


if __name__ == "__main__":
    guarded(main)
