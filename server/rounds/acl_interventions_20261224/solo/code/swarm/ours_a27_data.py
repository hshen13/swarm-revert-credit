"""Prepare the registered Amendment 27 retrieval cohort on CPU."""

import argparse
from dataclasses import asdict
from itertools import islice
import json
import os
from random import Random
import sqlite3
from statistics import mean

from .browsecomp_data import LOCAL, QUERY, RAW, Retriever, known_queries
from .engine import Engine
from .ours_a13_relay import episode
from .ours_v3 import REFERENCES, read, reference_request, source
from .ours_v4_stage_a import VALUE_A6_PLAN
from .ours_v4_train import HOTPOT, MUSIQUE, WIDTH, heldout_problems, problems, task_ids, train_items
from .ours_a19_train import GROUP_SIZE, UPDATES, task_groups
from .runtime import MODELS, ROOT, guarded, snapshot, write_json
from .tasks import Problem, load_problems

BENCHMARK = "browsecomp_plus"
SEED, QUERIES, TOP_K, DOCUMENT_TOKENS = 0, 168, 32, 512
SPLIT = ROOT / "plan/a27_browsecomp_plus.json"
RETRIEVAL = ROOT / "results/a27/browsecomp_recall.json"
AMENDMENT = ROOT / "amend/AMENDMENT_27_generalization_grid.md"
HOTPOT_ROWS = ROOT / "data/a27/hotpot"
HOTPOT_PLAN = ROOT / "plan/a27_hotpot.json"
QWEN = "qwen38"
PROMPT_REPORT = ROOT / "results/a27/qwen38_prompts.json"


def freeze_queries(rows):
    ids = sorted(rows, key=int)
    assert len(ids) == 830
    split = {"query_ids": Random(SEED).sample(ids, QUERIES), "seed": SEED,
             "population": len(ids), "population_order": "ascending numeric query ID",
             "inputs": [source(QUERY), source(LOCAL / "SOURCES.json"), source(AMENDMENT)]}
    if SPLIT.is_file():
        assert read(SPLIT) == split
    else:
        write_json(SPLIT, split)
    return split["query_ids"]


def retrieve():
    rows = known_queries()
    ids = freeze_queries(rows)
    if RETRIEVAL.is_file():
        return read(RETRIEVAL)
    retrieved = []
    retriever = Retriever()
    try:
        for key in ids:
            row = rows[key]
            ranked = retriever.search_ids(row["query"], TOP_K)
            gold = set(row["evidence_docs"])
            assert len(ranked) == TOP_K and gold
            hits = len(gold.intersection(ranked))
            retrieved.append({"query_id": key, "docids": ranked, "hits": hits, "labelled": len(gold),
                              "recall": hits / len(gold)})
    finally:
        retriever.close()
    result = {"queries": retrieved, "count": len(retrieved), "top_k": TOP_K,
              "mean_recall": mean(row["recall"] for row in retrieved),
              "evidence_hits": sum(row["hits"] for row in retrieved),
              "evidence_document_count": sum(row["labelled"] for row in retrieved),
              "queries_with_any_evidence": sum(row["hits"] > 0 for row in retrieved),
              "queries_with_all_evidence": sum(row["hits"] == row["labelled"] for row in retrieved),
              "method": "SQLite FTS5 unicode61 BM25 on the raw query text",
              "sqlite": sqlite3.sqlite_version,
              "inputs": [source(SPLIT), source(RAW / "MANIFEST.json"), source(LOCAL / "SOURCES.json"),
                         source(ROOT / "code/swarm/browsecomp_data.py"), source(ROOT / "code/swarm/ours_a27_data.py")]}
    write_json(RETRIEVAL, result)
    return result


def passage(tokenizer, docid, text):
    """The stored corpus has document text and no separate title."""
    heading = f"Document {docid}\n"
    heading_tokens = tokenizer.encode(heading, add_special_tokens=False)
    tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True,
                              max_length=DOCUMENT_TOKENS - len(heading_tokens))
    excerpt = tokenizer.decode(tokens, skip_special_tokens=False)
    while len(tokenizer.encode(heading + excerpt, add_special_tokens=False)) > DOCUMENT_TOKENS:
        tokens.pop()
        excerpt = tokenizer.decode(tokens, skip_special_tokens=False)
    return heading + excerpt


def browsecomp_items(tokenizer, limit=None):
    labelled = known_queries()
    retriever = Retriever()
    try:
        for row in islice(read(RETRIEVAL)["queries"], limit):
            key = row["query_id"]
            query = labelled[key]
            evidence = tuple(passage(tokenizer, docid, retriever.text(docid)) for docid in row["docids"])
            yield Problem(f"{BENCHMARK}:{key}", "T5", "test", query["query"], (query["answer"],), evidence)
    finally:
        retriever.close()


def hand_sizes(item):
    return [len(hand) for hand in item.policy_input().policy_evidence_indices(WIDTH)]


def prepare_hotpot():
    task_schedule = [task_groups(task_ids(step, "F", HOTPOT), step, GROUP_SIZE)
                     for step in range(1, UPDATES + 1)]
    manifest = ROOT / "data/hotpot/manifest.json"
    counts = read(manifest)["splits"]
    inputs = [source(manifest), source(AMENDMENT)]
    for split in ("train", "dev", "test"):
        raw = source(ROOT / "data/hotpot" / f"{split}.jsonl")
        assert raw["sha256"] == counts[split]["sha256"]
        inputs.append(raw)
    HOTPOT_ROWS.mkdir(parents=True, exist_ok=True)
    groups = {"train": train_items([key for step in task_schedule for key in step], HOTPOT),
              "dev": problems(HOTPOT), "test": heldout_problems(HOTPOT)}
    for split, items in groups.items():
        assert len({item.id for item in items}) == len(items)
        path = HOTPOT_ROWS / f"{split}.jsonl"
        staging = path.with_suffix(".tmp")
        with staging.open("w") as stream:
            for item in items:
                row = asdict(item)
                del row["split"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        staging.replace(path)
    result = {"width": WIDTH, "rollouts_per_task": GROUP_SIZE, "tasks_by_update": task_schedule,
              "splits": {split: {"ids": [item.id for item in items], "count": len(items),
                                 "paragraphs_per_reader": hand_sizes(items[0]),
                                 "rows": source(HOTPOT_ROWS / f"{split}.jsonl")}
                         for split, items in groups.items()},
              "supporting_titles": "evaluation reads the pinned HotpotQA supporting indices as paragraph titles",
              "inputs": [*inputs, source(ROOT / "code/swarm/ours_a27_data.py")]}
    write_json(HOTPOT_PLAN, result)
    return result


def render_prompts(*, include_browsecomp):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot(QWEN), local_files_only=True)
    engine = Engine.__new__(Engine)
    engine.tokenizer = tokenizer
    plan = read(VALUE_A6_PLAN)
    settings = plan["reference_settings"][QWEN]
    first_tasks = task_groups(task_ids(1, "F"), 1, GROUP_SIZE)[:8]
    cohorts = [
        (MUSIQUE, "fit_smoke", train_items(first_tasks)),
        (MUSIQUE, "dev", problems()[:1]), (MUSIQUE, "test", heldout_problems()[:1]),
        (HOTPOT, "dev", problems(HOTPOT)[:1]), (HOTPOT, "test", heldout_problems(HOTPOT)[:1]),
    ]
    if include_browsecomp:
        cohorts.append((BENCHMARK, "test", list(browsecomp_items(tokenizer, limit=1))))
    output = []
    for benchmark, split, items in cohorts:
        private = []
        for item in items:
            relay = episode(item, WIDTH, triggered_relay=True)
            readers = next(relay)
            empty_reads = [{"start": 0, "end": 1, "text": "NONE"} for _ in readers]
            answerer = relay.send(empty_reads)
            relay.close()
            references = [reference_request(QWEN, name, item, plan, benchmark=benchmark) for name in REFERENCES]
            prompts = [(request, engine.input_ids(request)) for request in (*readers, *answerer, *references)]
            assert len(readers) == WIDTH and all(not request.thinking for request in (*readers, *answerer))
            output.append({"benchmark": benchmark, "split": split, "problem": item.id,
                           "paragraphs_per_reader": hand_sizes(item),
                           "reader_prompt_tokens": [len(tokens) for _, tokens in prompts[:WIDTH]],
                           "answerer_prompt_tokens": len(prompts[WIDTH][1]),
                           "reference_prompt_tokens": dict(zip(REFERENCES, (len(ids) for _, ids in prompts[-3:]),
                                                               strict=True))})
            private.append({"problem": item.id, "prompts": [
                {"action": request.action, "thinking": request.thinking, "cap": request.cap,
                 "seed": request.seed, "input_ids": tokens}
                for request, tokens in prompts]})
        directory = LOCAL / "a27" if benchmark == BENCHMARK else ROOT / "data/a27"
        write_json(directory / f"{benchmark}_{split}_qwen38_prompts.json", private)
    inputs = [source(AMENDMENT), source(VALUE_A6_PLAN), source(HOTPOT_PLAN),
              source(ROOT / "results/preflight/qwen38.json"), source(ROOT / "code/swarm/ours_a27_data.py")]
    if include_browsecomp:
        inputs.append(source(RETRIEVAL))
    write_json(PROMPT_REPORT, {"base": QWEN, "revision": MODELS[QWEN]["revision"], "rows": output,
                              "reference_caps": {name: settings[f"{name}_cap"] for name in REFERENCES},
                              "inputs": inputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("retrieve", "hotpot", "render"))
    parser.add_argument("--skip-browsecomp", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "hotpot":
        result = prepare_hotpot()
        print("HotpotQA stage-D rows", {split: row["count"] for split, row in result["splits"].items()})
    elif args.action == "render":
        render_prompts(include_browsecomp=not args.skip_browsecomp)
    else:
        result = retrieve()
        print(f"BrowseComp-Plus recall@{TOP_K}: {result['mean_recall']:.6f} across {result['count']} queries")


if __name__ == "__main__":
    guarded(main)
