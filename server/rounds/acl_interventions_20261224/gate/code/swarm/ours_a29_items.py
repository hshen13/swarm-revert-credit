"""Assemble OAI-Math items after independent source review and MathArena checks."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from .matharena_score import checker_commit, compare_batch
from .ours_a29_data import AMENDMENT, CHECKOUT, OUT, SOURCES, SPLIT
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json

CHECKS = ("gold_at_citation", "unique_answer", "no_answer_leak")
RESULTS = ROOT / "results/a29"
REPORT = ROOT / "OAI_MATH_REPORT.md"


def reviewed_records():
    plan = read(SPLIT)
    papers = {f"oai_math:{family}:{ordinal:02}": {**paper, "family": family, "split": split}
              for split in ("train", "validation") for family, group in plan[split].items()
              for ordinal, paper in enumerate(group, 1)}
    draft_paths = sorted((OUT / "drafts").glob("*.json"))
    review_paths = sorted((OUT / "reviews").glob("*.json"))
    drafts, exclusions, reviews = {}, {}, {}
    for path in draft_paths:
        batch = read(path)
        for draft in batch.get("drafts", []):
            key = draft["id"]
            assert key not in drafts and key not in exclusions
            paper = papers[key]
            assert draft["manuscript"] == paper["id"]
            assert all(draft[field] == paper[field] for field in ("family", "field", "verified", "split"))
            citation = draft["citation"]
            assert citation["path"].startswith(paper["id"].rsplit("/", 1)[0] + "/build/")
            path_to_tex = CHECKOUT / citation["path"]
            assert path_to_tex.resolve().is_relative_to(CHECKOUT.resolve()) and path_to_tex.suffix == ".tex"
            assert 0 < citation["line"] <= len(path_to_tex.read_text().splitlines())
            assert len(set(draft["perturbations"])) == 3 and draft["gold"] not in draft["perturbations"]
            drafts[key] = draft
        for entry in batch.get("excluded", []):
            key = entry["id"]
            assert key in papers and key not in drafts and key not in exclusions and entry["reason"]
            exclusions[key] = entry["reason"]
    for path in review_paths:
        for review in read(path)["reviews"]:
            key = review["id"]
            assert key in drafts and key not in reviews
            assert all(type(review[name]) is bool for name in CHECKS)
            assert all(review[name] for name in CHECKS) or review["reason"]
            reviews[key] = review
    return papers, drafts, exclusions, reviews, [source(path) for path in draft_paths + review_paths]


def check_gold(drafts, reviews):
    revision = checker_commit()
    results = {}
    for key, review in reviews.items():
        if not all(review[name] for name in CHECKS):
            continue
        path = RESULTS / "gold" / f"{key}.json"
        draft = drafts[key]
        gold = draft["gold"]
        pairs = [(answer, gold) for answer in (gold, *draft["perturbations"])]
        if path.is_file():
            saved = read(path)
            assert saved["checker_commit"] == revision and saved["pairs"] == [list(pair) for pair in pairs]
        else:
            comparisons = compare_batch(pairs)
            saved = {"checker_commit": revision, "pairs": pairs,
                     "comparisons": [asdict(result) for result in comparisons],
                     "passed": all(result.parsed and not result.failure and result.equal == (index == 0)
                                   for index, result in enumerate(comparisons))}
            write_json(path, saved)
        results[key] = {"passed": saved["passed"], "source": source(path)}
    return results


def item_status(key, drafts, exclusions, reviews, checked):
    if key in exclusions:
        return "no_item"
    if key not in drafts:
        return "unread"
    if key not in reviews:
        return "awaiting_review"
    if not all(reviews[key][name] for name in CHECKS):
        return "review_failed"
    return "accepted" if checked[key]["passed"] else "gold_failed"


def summarize(papers, drafts, exclusions, reviews, checked):
    groups = {name: {} for name in ("split", "family", "field", "verification")}
    outcomes = {}
    for key, paper in papers.items():
        state = item_status(key, drafts, exclusions, reviews, checked)
        outcomes[key] = state
        for group, value in (("split", paper["split"]), ("family", paper["family"]), ("field", paper["field"]),
                             ("verification", "Verified" if paper["verified"] else "Other")):
            groups[group].setdefault(value, Counter())[state] += 1
    return groups, outcomes


def save_final_splits(drafts, outcomes):
    if set(outcomes.values()) & {"unread", "awaiting_review"}:
        return
    for split in ("train", "validation"):
        rows = [{"id": draft["id"], "task": "T2", "question": draft["question"], "answers": [draft["gold"]]}
                for key, draft in sorted(drafts.items())
                if outcomes[key] == "accepted" and draft["split"] == split]
        path = OUT / f"{split}.jsonl"
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.is_file():
            assert path.read_text() == content
        else:
            temporary = path.with_suffix(".jsonl.tmp")
            temporary.write_text(content)
            temporary.replace(path)


def report():
    papers, drafts, exclusions, reviews, inputs = reviewed_records()
    checked = check_gold(drafts, reviews)
    counts, outcomes = summarize(papers, drafts, exclusions, reviews, checked)
    save_final_splits(drafts, outcomes)
    complete = not set(outcomes.values()) & {"unread", "awaiting_review"}
    reviewed_share = sum(state in {"accepted", "gold_failed"} for state in outcomes.values()) / len(papers)
    prep = {"counts": counts, "statuses": outcomes, "gold_checks": checked,
            "source_review_pass_share": reviewed_share, "O1_passed": 0.35 <= reviewed_share <= 0.65 if complete else None,
            "frozen_splits": [source(OUT / f"{split}.jsonl") for split in ("train", "validation")] if complete else [],
            "inputs": [source(SPLIT), source(SOURCES), source(AMENDMENT), *inputs],
            "scripts": [source(Path(__file__)), source(Path(__file__).with_name("matharena_score.py"))]}
    write_json(RESULTS / "cpu_summary.json", prep)
    machine = ROOT / "results/report_data.json"
    existing = read(machine)
    existing.setdefault("oai_math", {})["preparation"] = {
        "counts": counts, "summary": source(RESULTS / "cpu_summary.json"),
        "inputs": prep["inputs"], "scripts": prep["scripts"], "O1_passed": prep["O1_passed"],
        "source_review_pass_share": reviewed_share, "frozen_splits": prep["frozen_splits"]}
    write_json(machine, existing)
    manifest, plan = read(SOURCES), read(SPLIT)
    train, validation = (plan["counts"][split] for split in ("train", "validation"))
    lines = ["# OAI-Math", "", "## Amendment 29 manuscript and item preparation", "",
             f'Pinned OpenAI math at {manifest["commit"]} under Apache-2.0. The sparse checkout '
             f'contains {len(manifest["files"]):,} files totaling {manifest["total_bytes"]:,} bytes.',
             "", f'The family split used seed {plan["seed"]}. Its {train["families"]} training families contain '
             f'{train["manuscripts"]} manuscripts and its {validation["families"]} validation families contain '
             f'{validation["manuscripts"]} manuscripts. Verified status comes from the exact manuscript IDs '
             'in the release’s Lean registry.', ""]
    if complete:
        passed = sum(state in {"accepted", "gold_failed"} for state in outcomes.values())
        lines.extend([f'O1 {"passed" if prep["O1_passed"] else "failed"}. {passed}/{len(papers)} manuscripts '
                      f'({reviewed_share:.2%}) passed the independent source review, with a registered range of 35–65%.',
                      ""])
        gold_failed = [key for key, status in outcomes.items() if status == "gold_failed"]
        if gold_failed:
            lines.extend(["Items that failed the pinned MathArena gold check are excluded from the frozen splits. "
                          + ", ".join(f"`{key}`" for key in gold_failed) + ".", ""])
    for group in ("split", "field", "verification", "family"):
        lines.extend([f"### By {group}", "",
                      "| Group | Manuscripts | Accepted | Awaiting review | No item | Review failed | Gold failed | Writer pending |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for label, row in counts[group].items():
            fields = ("accepted", "awaiting_review", "no_item", "review_failed", "gold_failed", "unread")
            values = " | ".join(str(row[field]) for field in fields)
            lines.append(f"| {label} | {row.total()} | {values} |")
        lines.append("")
    lines.append("The split, source manifest, and per-manuscript status are recorded in "
                 "data/oai_math/split.json, data/raw/oai_math/SOURCES.json, and results/a29/cpu_summary.json.")
    REPORT.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report()


if __name__ == "__main__":
    guarded(main)
