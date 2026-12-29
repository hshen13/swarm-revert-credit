"""Prepare and query the pinned local BrowseComp-Plus data without network access."""
import argparse
from base64 import b64decode
from functools import lru_cache
from hashlib import sha256
from heapq import nsmallest
import json
import os
import re
import sqlite3
from statistics import mean

import numpy as np

from .runtime import ROOT, guarded, write_json
from .tasks import Problem

RAW = ROOT / "data/raw/browsecomp_plus"
LOCAL = ROOT / "data/browsecomp_plus"
SPLIT = ROOT / "plan/t5_split.json"
RECALL = ROOT / "results/smoke_v2/t5/bm25_recall.json"
DB = LOCAL / "corpus.sqlite3"
QUERY = LOCAL / "queries.jsonl"


def arrow_rows(section, columns, batch_size):
    from pyarrow.parquet import ParquetFile

    paths = sorted((RAW / section / "data").glob("*.parquet"))
    assert len(paths) == {"queries": 6, "corpus": 7}[section]
    for path in paths:
        with ParquetFile(path) as source:
            for batch in source.iter_batches(batch_size=batch_size, columns=columns):
                yield batch.to_pylist()


def query_records():
    # The dataset card defines a public XOR canary. Only local Parquet files
    # are read, and we decode only the fields used by this experiment.
    card = (RAW / "queries/README.md").read_text()
    marker, = re.findall(r'^CANARY = "([^"]+)"$', card, re.MULTILINE)
    key = sha256(marker.encode()).digest()

    def clear(ciphertext):
        raw = b64decode(ciphertext, validate=True)
        return bytes(value ^ key[index % len(key)] for index, value in enumerate(raw)).decode("utf-8")

    columns = ["query_id", "query", "answer", "evidence_docs.list.element.docid", "gold_docs.list.element.docid"]
    for batch in arrow_rows("queries", columns, 32):
        for row in batch:
            yield {"query_id": row["query_id"], "query": clear(row["query"]), "answer": clear(row["answer"]),
                   **{key: [clear(d["docid"]) for d in row[key]] for key in ("evidence_docs", "gold_docs")}}


def freeze():
    LOCAL.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not QUERY.is_file():
        temporary = QUERY.with_suffix(".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_TRUNC | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            for record in query_records():
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(QUERY)
    with QUERY.open() as stream:
        ids = [json.loads(line)["query_id"] for line in stream]
    assert len(ids) == len(set(ids))
    ordered = sorted(ids, key=lambda id: sha256(id.encode()).digest())
    splits = {"test": ordered[:300], "dev": ordered[300:400], "train": ordered[400:]}
    if SPLIT.is_file():
        assert json.loads(SPLIT.read_text()) == splits
    else:
        write_json(SPLIT, splits)
    digest = sha256(SPLIT.read_bytes()).hexdigest()
    SPLIT.with_suffix(".json.sha256").write_text(f"{digest}  t5_split.json\n")
    print("T5 split", {name: len(values) for name, values in splits.items()}, digest, flush=True)
    return splits


def build_index():
    if DB.is_file():
        with sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True) as database:
            schema = database.execute("SELECT sql FROM sqlite_master WHERE name='bm25'").fetchone()
        if schema is not None and "detail=full" in schema[0]:
            return
    location = DB.with_suffix(".tmp")
    if location.exists():
        location.unlink()
    descriptor = os.open(location, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    with sqlite3.connect(location) as database:
        database.execute("PRAGMA journal_mode = OFF")
        database.execute("PRAGMA synchronous = OFF")
        database.execute("PRAGMA temp_store = MEMORY")
        database.execute("CREATE TABLE documents(id INTEGER PRIMARY KEY, docid TEXT UNIQUE, text TEXT NOT NULL)")
        count = 0
        for batch in arrow_rows("corpus", ["docid", "text"], 512):
            database.executemany("INSERT INTO documents(docid, text) VALUES (?, ?)",
                                 [(row["docid"], row["text"]) for row in batch])
            count += len(batch)
        database.execute("CREATE VIRTUAL TABLE bm25 USING fts5(text, content='documents', content_rowid='id', "
                         "tokenize='unicode61', detail=full)")
        database.execute("INSERT INTO bm25(bm25) VALUES('rebuild')")
        database.commit()
    location.replace(DB)
    print("T5 indexed documents", count, flush=True)


class Retriever:
    def __init__(self, path=DB):
        self.database = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        self.docids = dict(self.database.execute("SELECT id, docid FROM documents"))
        self.score_count = max(self.docids, default=0) + 1
        self.term_scores = lru_cache(maxsize=128)(self._score_term)

    def close(self):
        self.term_scores.cache_clear()
        self.database.close()

    def _score_term(self, word):
        rows = self.database.execute(
            "SELECT rowid, bm25(bm25) FROM bm25 WHERE bm25 MATCH ?", (f'"{word}"',)
        )
        return np.fromiter(rows, dtype=[("rowid", np.intp), ("score", np.float64)])

    def search_ids(self, query, count=5):
        words = dict.fromkeys(re.findall(r"[^\W_]+", query, re.UNICODE))
        # FTS5 BM25 adds the contributions of the matching phrases in an OR query.
        # Cache those contributions so common words do not rescan their postings.
        scores = np.zeros(self.score_count)
        for word in words:
            postings = self.term_scores(word)
            scores[postings["rowid"]] += postings["score"]
        ranked = nsmallest(count, np.flatnonzero(scores), key=lambda row: (scores[row], self.docids[row]))
        return [self.docids[row] for row in ranked]

    def text(self, docid):
        value = self.database.execute("SELECT text FROM documents WHERE docid = ?", (docid,)).fetchone()
        return value[0] if value is not None else None

    def search(self, query, tokenizer):
        return [{"docid": docid, "text": tokenizer.decode(
            tokenizer.encode(self.text(docid), add_special_tokens=False)[:512], skip_special_tokens=False)}
                for docid in self.search_ids(query)]

    def get_document(self, docid, part, tokenizer):
        document = self.text(docid)
        if document is None:
            return None
        tokens = tokenizer.encode(document, add_special_tokens=False)
        return {"docid": docid, "part": part,
                "text": tokenizer.decode(tokens[part * 1024:(part + 1) * 1024], skip_special_tokens=False)}


def known_queries():
    with QUERY.open() as stream:
        rows = [json.loads(line) for line in stream]
    return {row["query_id"]: row for row in rows}


def load_t5(split):
    assert split in ("train", "dev")
    ids = json.loads(SPLIT.read_text())[split]
    rows = known_queries()
    for key in ids:
        row = rows[key]
        yield Problem(key, "T5", split, row["query"], (row["answer"],))


def index_recall(splits):
    if RECALL.is_file():
        return
    rows = known_queries()
    output = []
    retriever = Retriever()
    try:
        for key in splits["dev"]:
            item = rows[key]
            ranked = retriever.search_ids(item["query"], 100)
            result = {"query_id": key}
            for name in ("evidence_docs", "gold_docs"):
                gold = set(item[name])
                result[name] = {str(cut): len(gold.intersection(ranked[:cut])) / len(gold) if gold else None
                                for cut in (5, 100)}
            output.append(result)
    finally:
        retriever.close()
    aggregate = {name: {str(cut): mean(r[name][str(cut)] for r in output if r[name][str(cut)] is not None)
                        for cut in (5, 100)} for name in ("evidence_docs", "gold_docs")}
    write_json(RECALL, {"split": "dev", "full_benchmark": False, "sqlite": sqlite3.sqlite_version,
                        "method": "SQLite FTS5 unicode61 BM25 with positional postings",
                        "items": len(output), "mean_recall": aggregate,
                        "queries": output, "split_sha256": sha256(SPLIT.read_bytes()).hexdigest(),
                        "raw_manifest_sha256": sha256((RAW / "MANIFEST.json").read_bytes()).hexdigest()})
    print("T5 development recall", aggregate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    splits = freeze()
    if not args.split_only:
        build_index()
        index_recall(splits)


if __name__ == "__main__":
    guarded(main)
