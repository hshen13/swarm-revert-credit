"""Call the pinned MathArena checker with confinement established before import."""
import argparse
from collections import Counter
from dataclasses import dataclass
from fcntl import LOCK_EX, flock
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
import multiprocessing
from pathlib import Path
import re
from subprocess import check_output
from tempfile import TemporaryDirectory

from fcg_runner.runner import Limits, run_candidate, system_runtime

from .runtime import ROOT, guarded, write_json
from .tasks import ARXIVMATH_TRAINING, T2_EXCLUSIONS, T2_TEST_SETS, load_problems, t2_exclusions

CHECKOUT = ROOT / "ext/matharena/src"
DEPENDENCIES = ROOT / "code/.venv/matharena-runtime"
SANDBOX = ROOT / "results/runner/t2"
TIMEOUTS = SANDBOX / "checker_timeouts"
GOLD_REPORT = SANDBOX / "gold_check.json"
A16_COMMIT = "d98156fa67822629b7554faabeeea5682f4ad0ca"
LIMITS = Limits(wall_seconds=10, cpu_seconds=10, address_bytes=2**30)
# Keep MathArena separate from the T4 workers' nobody UID, including the
# already running T4 smoke worker that sets its process limit before exec.
SANDBOX_UID = 65533
FAILURES = ("timeout", "crash", "kill")
GOLD_SETS = (*((dataset, "test") for dataset in T2_TEST_SETS), ("AIME26", "smoke"), ("HMMT26", "smoke"),
             (ARXIVMATH_TRAINING, "dev"), (ARXIVMATH_TRAINING, "train"))

# This fixed program is the only source supplied to the runner. The two
# answers are data files and no parsed Python objects cross the boundary.
CHECKER = f"""import json
import sys

sys.path[:0] = [{str(CHECKOUT)!r}, {str(DEPENDENCIES)!r}]
from loguru import logger
from matharena.parser import check_answers, parse_answer

logger.remove()
with open('answers.json', encoding='utf-8') as stream:
    pairs = json.load(stream)
results = []
for candidate, gold in pairs:
    options = {{'list_answer': ',' in gold, 'typed_delimiters': True}}
    reference, _ = parse_answer(gold, **options)
    answer, _ = parse_answer(candidate, **options)
    results.append([answer is not None, bool(check_answers(answer, reference))])
print(json.dumps(results))
"""


@dataclass(frozen=True)
class Comparison:
    parsed: bool = False
    equal: bool = False
    failure: str | None = None


class ScoringHold(RuntimeError):
    """This cell crossed the A16 checker failure limit."""


def is_matharena(problem):
    return problem.id.partition(":")[0] in (*T2_TEST_SETS, ARXIVMATH_TRAINING)


def gold_ready():
    if not T2_EXCLUSIONS.is_file():
        return False
    frozen = t2_exclusions()
    return (frozen["checker_commit"] == checker_commit()
            and all(f"{dataset}/{split}" in frozen["sets"] for dataset, split in GOLD_SETS))


def checker_commit():
    return check_output(["git", "-C", str(CHECKOUT.parent), "rev-parse", "HEAD"], text=True).strip()


@lru_cache(maxsize=1)
def require_gold():
    if not gold_ready():
        raise RuntimeError("T2 requires frozen A18 exclusions for this checker pin")


def score_answer(candidate, problem, counts=None):
    require_gold()
    dataset = problem.id.partition(":")[0]
    entry = t2_exclusions()["sets"][f"{dataset}/{problem.split}"]
    if not entry["scorable"] or problem.id in entry["excluded_ids"]:
        raise ValueError(f"A18 excludes {problem.id} from {dataset}/{problem.split}")
    if counts is not None:
        counts["answers"] += 1
    if candidate is None:
        return Comparison()
    (gold,) = problem.answers
    result = compare(candidate, gold)
    if result.failure and counts is not None:
        counts[result.failure] = counts.get(result.failure, 0) + 1
    return result


def failure_limit_crossed(counts):
    return bool(counts and counts["answers"] >= 200
                and 100 * sum(counts.get(reason, 0) for reason in FAILURES) > counts["answers"])


def failure_problem_counts(episodes):
    by_problem = Counter()
    for row in episodes:
        failures = sum(row.get("matharena", {}).get(reason, 0) for reason in FAILURES)
        if failures:
            by_problem[row["problem"]] += failures
    return dict(by_problem)


def failure_concentration(counts, by_problem):
    if not failure_limit_crossed(counts):
        return None
    failures = sum(counts.get(reason, 0) for reason in FAILURES)
    ordered = dict(sorted(by_problem.items(), key=lambda item: (-item[1], item[0])))
    top_three = dict(list(ordered.items())[:3])
    concentrated = sum(top_three.values())
    released = sum(ordered.values()) == failures and 4 * concentrated >= 3 * failures
    return {"status": "released" if released else "held", "failures": failures, "answers": counts["answers"],
            "by_problem": ordered, "top_three": top_three, "top_three_failures": concentrated}


def enforce_failure_limit(counts, cell, by_problem=None):
    if not failure_limit_crossed(counts):
        return
    if by_problem is None:
        by_problem = {}
        if isinstance(cell, Path) and cell.is_file():
            saved = json.loads(cell.read_text())
            by_problem = failure_problem_counts(saved.get("episodes", ()))
            if "parts" in saved:
                total = Counter()
                for source in saved["parts"]:
                    part = json.loads((ROOT / source).read_text())
                    total.update(failure_problem_counts(part["episodes"]))
                by_problem = dict(total)
    record = failure_concentration(counts, by_problem)
    result = f"{record['failures']}/{record['answers']} checker failures"
    if record["status"] == "released":
        print(f"A24 {cell}: {result}; released, with {record['top_three_failures']} in {record['top_three']}.",
              flush=True)
        return
    if isinstance(cell, Path) and cell.is_absolute() and cell.is_relative_to(ROOT) and cell.exists():
        source = str(cell.relative_to(ROOT))
        details = ", ".join(f"`{problem}` ({num})" for problem, num in record["by_problem"].items())
        checker_question(f"A24 checker hold: {source}",
                         f"This row had {result}. The three largest problem counts account for "
                         f"{record['top_three_failures']} failures. Per-problem counts are {details or 'unavailable'}. "
                         "I would keep the row on hold and advance independent rows. "
                         "Should the main line retain the hold or register a recovery for this row?")
    raise ScoringHold(f"A24 {cell}: {result}; the hold stays.")


def checker_question(title, body):
    with (ROOT / "QUESTIONS.md").open("a+") as stream:
        flock(stream, LOCK_EX)
        stream.seek(0)
        current = stream.read()
        if title in current:
            return
        number = max(map(int, re.findall(r"^## Q(\d+)", current, flags=re.MULTILINE)), default=0) + 1
        stream.write(f"\n## Q{number:02d} — {title}\n\n{body}\n")


def record_timeouts(path, model, problem, arm, episode, answers=(), unresolved=0, candidates=(), other_failures=()):
    source = str(path.relative_to(ROOT))
    row = re.sub(r"_batches/\d+\.json$", ".json", source.replace("/cap_trials/", "/"))
    row = re.sub(r"_post\d+_final\d+(?=\.json$)", "", row)
    row = re.sub(r"/batch_\d+\.json$", "/evaluation.json", row)
    key = sha256(json.dumps([source, problem, episode], ensure_ascii=False).encode()).hexdigest()
    write_json(TIMEOUTS / f"{key}.json", {
        "base": model, "problem_id": problem, "structure": arm, "row": row,
        "source": source, "episode": episode, "timeouts": len(answers) + unresolved,
        "answer_strings": list(answers), "unresolved_timeouts": unresolved,
        "unresolved_candidates": list(candidates),
        "other_failures": [{"failure": failure, "answer": answer} for failure, answer in other_failures],
    })


@lru_cache(maxsize=1)
def runtime():
    python, paths, seccomp = system_runtime()
    if not DEPENDENCIES.is_dir():
        raise RuntimeError("MathArena sandbox dependencies are missing")
    # The regex wheel also links libpthread, which the stdlib no longer needs.
    pthread = Path("/lib/x86_64-linux-gnu/libpthread.so.0").resolve(strict=True)
    return python, [*paths, str(CHECKOUT), str(DEPENDENCIES), str(pthread)], seccomp


def compare_batch(pairs):
    SANDBOX.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=SANDBOX) as location:
        directory = Path(location)
        directory.chmod(0o711)
        result = run_candidate(CHECKER, directory, limits=LIMITS, runtime=runtime(), writable=False, uid=SANDBOX_UID,
                               data={"answers.json": json.dumps(pairs)})
    code = result["returncode"]
    if code == 125 and result["stderr"].startswith("confinement_setup_failed:"):
        raise RuntimeError("MathArena scorer could not establish confinement")
    if result["status"] != "ok":
        if result["failure"] == "wall_limit" or code == 124 or result["wall_seconds"] >= LIMITS.wall_seconds:
            return [Comparison(failure="timeout")] * len(pairs)
        return [Comparison(failure="kill" if code < 0 or code >= 128 else "crash")] * len(pairs)
    try:
        decoded = json.loads(result["stdout"])
        if len(decoded) != len(pairs):
            raise ValueError("Missing comparison from MathArena")
        comparisons = []
        for parsed, equal in decoded:
            if type(parsed) is not bool or type(equal) is not bool or (equal and not parsed):
                raise ValueError("Invalid comparison from MathArena")
            comparisons.append(Comparison(parsed, equal))
    except (TypeError, ValueError):
        return [Comparison(failure="crash")] * len(pairs)
    return comparisons


def compare(candidate, gold):
    return compare_batch([(candidate, gold)])[0]


def gold_comparisons(rows):
    results = compare_batch([(gold, gold) for _, _, _, gold in rows])
    if any(result.failure for result in results):
        results = [compare(gold, gold) for _, _, _, gold in rows]
    return [(dataset, split, problem_id, result)
            for (dataset, split, problem_id, _), result in zip(rows, results, strict=True)]


def check_gold():
    commit = checker_commit()
    previous = json.loads(GOLD_REPORT.read_text()) if GOLD_REPORT.is_file() else {"sets": {}, "failed": []}
    if previous.get("checker_commit", A16_COMMIT) != commit:
        previous = {"sets": {}, "failed": []}
    datasets = [(name, split) for name, split in GOLD_SETS if f"{name}/{split}" not in previous["sets"]]
    rows = ((dataset, split, problem.id, gold) for dataset, split in datasets
            for problem in load_problems(dataset, split, for_gold_check=True) for gold in problem.answers)
    totals = {f"{dataset}/{split}": Counter() for dataset, split in datasets}
    failed = previous["failed"]
    runtime()
    with multiprocessing.Pool(4) as pool:
        batches = iter(lambda: list(islice(rows, 8)), [])
        for batch in pool.imap_unordered(gold_comparisons, batches):
            for dataset, split, problem_id, result in batch:
                totals[f"{dataset}/{split}"]["checked"] += 1
                if not result.equal:
                    totals[f"{dataset}/{split}"]["failed"] += 1
                    failed.append({"problem": problem_id, "split": split, "failure": result.failure,
                                   "parsed": result.parsed})
    checked = {key: {"checked": count["checked"], "failed": count["failed"]} for key, count in totals.items()}
    cells = {**previous["sets"], **checked}
    write_json(GOLD_REPORT, {"checker_commit": commit, "sets": cells,
                             "failed": sorted(failed, key=lambda row: (row["split"], row["problem"]))})
    print(f"Gold answers checked: {sum(count['checked'] for count in cells.values())}; failed: {len(failed)}",
          flush=True)
    if failed:
        raise SystemExit(1)


def freeze_exclusions():
    if T2_EXCLUSIONS.exists():
        raise FileExistsError(T2_EXCLUSIONS)
    contents = GOLD_REPORT.read_bytes()
    report = json.loads(contents)
    commit = checker_commit()
    if report.get("checker_commit", A16_COMMIT) != commit:
        raise ValueError("Gold check was run with a different MathArena pin")
    failed = {}
    for row in report["failed"]:
        dataset = row["problem"].partition(":")[0]
        failed.setdefault(f'{dataset}/{row["split"]}', set()).add(row["problem"])
    sets = {}
    for dataset, split in GOLD_SETS:
        key = f"{dataset}/{split}"
        problems = {problem.id for problem in load_problems(dataset, split, for_gold_check=True)}
        excluded = failed.pop(key, set())
        checked = report["sets"][key]
        if checked != {"checked": len(problems), "failed": len(excluded)} or not excluded <= problems:
            raise ValueError(f"Gold check does not cover {key}")
        sets[key] = {"original": len(problems), "excluded": len(excluded), "excluded_ids": sorted(excluded),
                     "scorable": split != "test" or 10 * len(excluded) <= len(problems)}
    if failed:
        raise ValueError("Unexpected datasets in gold-check failures")
    write_json(T2_EXCLUSIONS, {"previous_checker_commit": A16_COMMIT, "checker_commit": commit,
                               "gold_check": str(GOLD_REPORT.relative_to(ROOT)),
                               "gold_check_sha256": sha256(contents).hexdigest(), "sets": sets})
    print(f"{sha256(T2_EXCLUSIONS.read_bytes()).hexdigest()}  {T2_EXCLUSIONS.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-exclusions", action="store_true")
    args = parser.parse_args()
    if args.freeze_exclusions:
        freeze_exclusions()
    else:
        check_gold()


if __name__ == "__main__":
    guarded(main)
