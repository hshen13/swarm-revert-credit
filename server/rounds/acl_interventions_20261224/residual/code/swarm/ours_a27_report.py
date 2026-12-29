"""Report the Amendment 27 CPU preparation and retrieval measurements."""

import re

from .ours_a27_data import AMENDMENT, BENCHMARK, HOTPOT_PLAN, PROMPT_REPORT, RETRIEVAL, SPLIT
from .ours_a27_fit import BASES as FIT_BASES, OUT as FIT_OUT
from .ours_v3 import read, source
from .runtime import ROOT, guarded, write_json
from .smoke_budget import gpu_holds

TEST_LOG = ROOT / "logs/a27_cpu_tests.log"
REPORT = ROOT / "GRID_REPORT.md"


def compact_sources(data):
    return {key: value for key, value in data.items() if key not in ("queries", "inputs")}


def fit_results():
    cells = {}
    failures = []
    lines = ["", "## Larger-base fit smokes", "",
             "| Base | Status | Peak GPU GiB | Update seconds | GPU-lock seconds | Adapter changes log-probabilities | A42 mean gap (nats) |",
             "|---|---|---:|---:|---:|---|---:|"]
    for base in FIT_BASES:
        path = FIT_OUT / base / "summary.json"
        if not path.is_file():
            continue
        row = read(path)
        holds = list(gpu_holds(ROOT / "logs", f"a27_fit_{base}*.log"))
        gpu_seconds = sum((end - start).total_seconds() for _, start, end in holds)
        cells[base] = {**row, "gpu_lock_seconds": gpu_seconds, "summary": source(path),
                       "logs": [source(log) for log, _, _ in holds]}
        peak = row["peak_gpu_memory"]["used_bytes"]
        prior_failures = []
        archived = sorted(path.parent.glob("failure_*.json"))
        initial = path.with_name("initial_failure.json")
        if initial.is_file():
            archived.insert(0, initial)
        for failed in archived:
            prior = read(failed)
            prior_failures.append({"summary": source(failed), **prior})
            peak = max(peak, prior["peak_gpu_memory"]["used_bytes"])
            failures.append(f"An earlier {base} attempt stopped with `{prior['error']}`.")
        if prior_failures:
            cells[base]["failed_attempts"] = prior_failures
        if "error" in row:
            failures.append(f"The {base} attempt stopped with `{row['error']}`.")
        cells[base]["peak_all_attempts_bytes"] = peak
        seconds = f"{row['update_gpu_seconds']:.1f}" if "update_gpu_seconds" in row else "—"
        probe = row.get("adapter_check")
        changes = ("Yes" if probe["adapter_changes_logprobs"] else "No") if probe else "—"
        gap = f"{probe['with_vs_trainer']['mean']:.4f}" if probe else "—"
        status = row["status"].replace("_", " ")
        if row["status"] == "failed":
            status += " during " + row["phase"].replace("_", " ")
        lines.append(f"| {base} | {status} | {peak / (1 << 30):.2f} | {seconds} | {gpu_seconds:.0f} | {changes} | {gap} |")
    if cells:
        lines += ["", "Each fit smoke uses the first eight S tasks, four rollouts per task and eight optimizer steps. "
                  "The update time includes rollouts, board scoring, old-policy scoring and the optimizer steps. "
                  "Peak GPU memory is sampled with NVML every 50 ms. vLLM runs at a 0.90 memory fraction, with the "
                  "trainer loaded in a separate phase. Training uses gradient checkpointing and one sequence per "
                  "replay microbatch. The A42 check compares 64 saved reader completions at temperature 1.", ""]
        lines.extend(failures)
        lines.append("")
    return cells, "\n".join(lines) if cells else ""


def main():
    hotpot, retrieval, prompts, split = (read(path) for path in (HOTPOT_PLAN, RETRIEVAL, PROMPT_REPORT, SPLIT))
    tests = TEST_LOG.read_text()
    match = re.search(r"^Ran (\d+) tests? in [\d.]+s$", tests, re.MULTILINE)
    assert match and tests.rstrip().endswith("OK")
    assert any(row["benchmark"] == BENCHMARK for row in prompts["rows"])
    counts = {name: info["count"] for name, info in hotpot["splits"].items()}
    cells = {"hotpotqa": {"split_counts": counts, "paragraphs_per_reader": hotpot["splits"]["train"]["paragraphs_per_reader"],
                         "width": hotpot["width"], "manifest": source(HOTPOT_PLAN)},
             "browsecomp_plus": {**compact_sources(retrieval), "sample_seed": split["seed"],
                                 "population": split["population"], "population_order": split["population_order"],
                                 "paragraphs_per_reader": next(row["paragraphs_per_reader"] for row in prompts["rows"]
                                                               if row["benchmark"] == BENCHMARK),
                                 "retrieval": source(RETRIEVAL), "sample": source(SPLIT)},
             "qwen38_prompt_preflight": source(PROMPT_REPORT),
             "cpu_tests": {"passed": int(match.group(1)), "log": source(TEST_LOG)},
             "inputs": [source(AMENDMENT), source(ROOT / "code/swarm/ours_a27_report.py")]}
    data = ROOT / "results/report_data.json"
    machine = read(data)
    grid = machine.setdefault("amendment_27", {})
    grid["cpu_preparation"] = cells
    fits, fit_section = fit_results()
    if fits:
        grid["fit_smokes"] = fits
    write_json(data, machine)

    text = f"""# Amendment 27 generalization grid

## CPU preparation

| Benchmark | Training tasks | Development | Held out | Paragraphs or documents per reader |
|---|---:|---:|---:|---|
| HotpotQA distractor | {counts['train']} | {counts['dev']} | {counts['test']} | Readers 1–10 receive one paragraph each. Readers 11–16 receive empty hands. |
| BrowseComp-Plus | — | — | {retrieval['count']} | All {hotpot['width']} readers receive two documents each. |

HotpotQA follows the Amendment 22 task schedule in manifest order. Stage D retains all {hotpot['width']} wave-1 reader calls. Supporting-fact titles label woken holders at evaluation only. Q44 starts every HotpotQA training rollout with an empty board. [HotpotQA manifest](plan/a27_hotpot.json)

The Qwen3.8-27B prompt preflight rendered Stage D reader, final-answerer and single-agent reference prompts on representative rows from all three benchmarks and on the MuSiQue fit-smoke cohort. The full CPU suite passed {cells['cpu_tests']['passed']} tests, including byte-for-byte MuSiQue replay against two saved Amendment 22 S updates. [Prompt counts](results/a27/qwen38_prompts.json) · [CPU test log](logs/a27_cpu_tests.log)

## BrowseComp-Plus retrieval

| Queries | BM25 depth | Mean per-query evidence recall | Evidence documents retrieved | Queries with any evidence | Queries with all evidence |
|---:|---:|---:|---:|---:|---:|
| {retrieval['count']} | {retrieval['top_k']} | {retrieval['mean_recall']:.2%} | {retrieval['evidence_hits']}/{retrieval['evidence_document_count']} | {retrieval['queries_with_any_evidence']}/{retrieval['count']} | {retrieval['queries_with_all_evidence']}/{retrieval['count']} |

The sample used seed {split['seed']} after sorting the {split['population']} query IDs numerically. Retrieval used the raw query text against the existing SQLite FTS5 BM25 index. Recall uses the dataset's `evidence_docs` field. [Frozen query sample](plan/a27_browsecomp_plus.json) · [Per-query retrieval recall](results/a27/browsecomp_recall.json)
"""
    REPORT.write_text(text + fit_section)


if __name__ == "__main__":
    guarded(main)
