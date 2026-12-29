"""Apply the Amendment 32 editorial review and freeze the repaired item set."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

from .matharena_score import checker_commit, compare_batch
from .ours_a29_data import CHECKOUT, OUT
from .ours_a31 import REPAIRED_ITEMS, REPAIRED_LABELS
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json

AMENDMENT = ROOT / "amend/AMENDMENT_32_oai_math_item_repair.md"
RESULTS = ROOT / "results/a32"
DUPLICATES = OUT / "a32_duplicate_review.json"
DROPPED = OUT / "a32_dropped.jsonl"
EDITS = OUT / "a32_edits.json"
LABEL_REVIEWS = OUT / "a32_label_reviews"
PREPARED = OUT / "a32_review_items.json"
SIDES = ("train", "validation")
COLLISION = "oai_math:154:01"


def family(item):
    return item.split(":")[1]


def original_items():
    return {side: [json.loads(line) for line in (OUT / f"{side}.jsonl").read_text().splitlines()]
            for side in SIDES}


def retained(accepted, clusters):
    dropped = {}
    assigned = set()
    for cluster in clusters:
        ids = sorted(cluster["items"])
        assert len(ids) >= 2 and len(set(ids)) == len(ids)
        assert set(ids) <= accepted.keys() and not (assigned & set(ids))
        assert len({family(key) for key in ids}) == 1
        assigned.update(ids)
        for key in ids[1:]:
            dropped[key] = {"id": key, "reason": "duplicate", "cluster": ids, "kept_id": ids[0]}
    return dropped


def brace_group(expression, start):
    start += len(expression[start:]) - len(expression[start:].lstrip())
    if expression[start:start + 1] != "{":
        return expression[start:start + 1], start + 1
    level = 0
    for index in range(start, len(expression)):
        if index and expression[index - 1] == "\\":
            continue
        if expression[index] == "{":
            level += 1
        elif expression[index] == "}":
            level -= 1
            if not level:
                return expression[start + 1:index], index + 1
    raise ValueError("Unbalanced fraction braces")


def rewrite_fractions(expression):
    parts = []
    offset = 0
    while match := re.search(r"\\frac(?![A-Za-z])", expression[offset:]):
        start = offset + match.start()
        numerator, end = brace_group(expression, offset + match.end())
        denominator, next_offset = brace_group(expression, end)
        parts.extend((expression[offset:start],
                      f"({rewrite_fractions(numerator)})/({rewrite_fractions(denominator)})"))
        offset = next_offset
    parts.append(expression[offset:])
    return "".join(parts)


def equivalent_forms(gold):
    return {"juxtaposition": re.sub(r"\s*\\cdot(?![A-Za-z])\s*", "", gold),
            "slash_fractions": rewrite_fractions(gold), "no_spaces": re.sub(r"\s+", "", gold)}


def check_forms(gold, perturbations):
    forms = {"identity": gold, **equivalent_forms(gold)}
    forms.update({f"perturbation_{index}": value for index, value in enumerate(perturbations, 1)})
    pairs = [(text, gold) for text in forms.values()]
    comparisons = compare_batch(pairs)
    if any(result.failure for result in comparisons):
        comparisons = [compare_batch([pair])[0] for pair in pairs]
    checks = {}
    for name, result in zip(forms, comparisons, strict=True):
        expected = not name.startswith("perturbation_")
        checks[name] = {**asdict(result), "passed": result.parsed and not result.failure and result.equal == expected}
    return checks


def draft_metadata():
    return {row["id"]: row for path in sorted((OUT / "drafts").glob("*.json"))
            for row in read(path).get("drafts", [])}


def save_text(path, text, *, frozen=False):
    if frozen and path.exists():
        assert path.read_text() == text, f"Frozen output differs at {path}"
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def json_lines(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def repair(*, allow_pending):
    sides = original_items()
    accepted = {row["id"]: row for rows in sides.values() for row in rows}
    drafts = draft_metadata()
    dropped = retained(accepted, read(DUPLICATES))
    edits = read(EDITS) if EDITS.is_file() else {}
    assert set(edits) <= accepted.keys() - dropped.keys()
    checks, clean, failed, changes = {}, {}, {}, {}
    revision = checker_commit()
    for side, rows in sides.items():
        for row in rows:
            key = row["id"]
            if key in dropped:
                continue
            edit = edits.get(key, {})
            old_gold, = row["answers"]
            gold = edit.get("gold", old_gold)
            question = edit.get("question", row["question"])
            perturbations = edit.get("perturbations", drafts[key]["perturbations"])
            assert len(set(perturbations)) == 3 and gold not in perturbations
            path = RESULTS / "checks" / f"{key}.json"
            inputs = {"checker_commit": revision, "gold": gold, "perturbations": perturbations}
            if edit.get("kind") == "rewrite":
                inputs["original_gold"] = old_gold
            cached = read(path) if path.is_file() else {}
            if cached.get("inputs") != inputs:
                cached = {"inputs": inputs, "checks": check_forms(gold, perturbations)}
                if "original_gold" in inputs:
                    crosscheck, = compare_batch([(gold, old_gold)])
                    cached["checks"]["original_equivalence"] = {**asdict(crosscheck), "passed": crosscheck.equal}
                write_json(path, cached)
            checks[key] = source(path)
            failures = [name for name, result in cached["checks"].items() if not result["passed"]]
            if failures:
                failed[key] = failures
                if edit.get("drop_reason"):
                    dropped[key] = {"id": key, "reason": "checker", "detail": edit["drop_reason"]}
                continue
            if edit.get("drop_reason"):
                raise ValueError(f"{key} passed the checker despite its checker drop reason")
            if gold != old_gold or question != row["question"]:
                changes[key] = {"kind": edit["kind"], "description": edit["description"]}
            clean[key] = {**row, "question": question, "answers": [gold], "split": side,
                          "citation": drafts[key]["citation"]}

    collision_gold, = accepted[COLLISION]["answers"]
    collision_edit = edits.get(COLLISION, {})
    collision_test = {"before": asdict(compare_batch([("abcde", collision_gold)])[0])}
    if collision_edit:
        renamed = collision_edit["renamed_juxtaposition"]
        collision_test["after_literal"] = asdict(compare_batch([("abcde", collision_edit["gold"])])[0])
        collision_test["after_renamed"] = asdict(compare_batch([(renamed, collision_edit["gold"])])[0])
    unreviewed = failed.keys() - dropped.keys()
    write_json(RESULTS / "checker_summary.json", {"checker_commit": revision, "checks": checks,
                                                  "failures": failed, "collision": collision_test})
    print("Checker repair still needed", sorted(unreviewed), flush=True)
    if allow_pending:
        return
    assert not unreviewed and COLLISION in changes
    assert not collision_test["before"]["equal"] and collision_test["after_renamed"]["equal"]
    save_text(DROPPED, json_lines(dropped[key] for key in sorted(dropped)), frozen=True)
    write_json(PREPARED, clean)
    counters = {side: {"kept": Counter(), "dropped": Counter()} for side in SIDES}
    for side, rows in sides.items():
        for row in rows:
            key = row["id"]
            counters[side]["kept" if key in clean else "dropped"][family(key)] += 1
    write_json(RESULTS / "items.json", {"counts": counters, "changes": changes,
                                       "collision": collision_test, "inputs": [source(path) for path in (
                                           AMENDMENT, DUPLICATES, EDITS, DROPPED, RESULTS / "checker_summary.json",
                                           *(OUT / f"{side}.jsonl" for side in SIDES))],
                                       "scripts": [source(Path(__file__)),
                                                   source(Path(__file__).with_name("matharena_score.py"))]})


def freeze():
    kept = read(PREPARED)
    review_paths = sorted(LABEL_REVIEWS.glob("*.json"))
    labels = {}
    for path in review_paths:
        for key, label in read(path).items():
            assert key in kept and key not in labels and type(label["prior_known"]) is bool
            manuscript = kept[key]["citation"]["path"].split("/build/", 1)[0]
            tex = (CHECKOUT / label["path"]).resolve()
            assert tex.suffix == ".tex" and tex.is_relative_to((CHECKOUT / manuscript / "build").resolve())
            lines = tex.read_text().splitlines()
            assert 0 < label["line"] <= len(lines)
            assert label["quote"] and label["quote"] in lines[label["line"] - 1]
            labels[key] = label
    assert labels.keys() == kept.keys(), f"Missing prior-known labels: {sorted(kept.keys() - labels.keys())}"

    for side in SIDES:
        path = REPAIRED_ITEMS / f"{side}.jsonl"
        save_text(path, json_lines({name: row[name] for name in ("id", "task", "question", "answers")}
                                  for row in kept.values() if row["split"] == side), frozen=True)
        record = source(path)
        save_text(path.with_suffix(".jsonl.sha256"), f'{record["sha256"]}  {record["path"]}\n', frozen=True)
    save_text(REPAIRED_LABELS, json.dumps(labels, indent=2, ensure_ascii=False) + "\n", frozen=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "prepare", "freeze"))
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
    else:
        repair(allow_pending=args.phase == "check")


if __name__ == "__main__":
    guarded(main)
