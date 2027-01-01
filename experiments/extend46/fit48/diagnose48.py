"""Summarize the CPU verifier output and charge recorded update costs, without identifiers."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path, pin=None):
    b = path.read_bytes() if path.is_file() else gzip.decompress(Path(str(path)+".gz").read_bytes())
    h = sha256(b).hexdigest()
    check(pin in (None, h), "changed input " + str(path))
    return json.loads(b), h


def forecast(arms, seeds):
    # No extrapolation of wall time from the old eager backend.
    runs = arms * seeds
    return dict(runs=runs, updates=8*runs, optimizer_steps=64*runs, training_question_visits=128*runs,
                trajectories=512*runs, max_policy_calls=67*512*runs,
                max_prompted_policy_completion_tokens=2096*512*runs,
                alias_boards_per_rollout={"group": "1", "single_removal": "1 + posts",
                                          "paired": "1 + posts + changed recursive edits"})


def aggregate(root, audit, run, allow_partial):
    r, signature = read(audit)
    check(r["status"] in ("pass","incomplete") and not r["errors"] and not r["review"],
          "training errors or review unresolved")
    check(r["retokenized_factual_prompts"] > 0, "tokenizer replay required")
    check(r["status"] == "pass" or run or allow_partial, "complete audit required")
    check(r["verifier_sha256"] == sha256((root/"train/verify_train.py").read_bytes()).hexdigest(),
          "wrong verifier")
    selected = {run:r["runs"][run]} if run else r["runs"]
    runs = {}
    durations = []
    for name, details in selected.items():
        check(re.fullmatch(r"(F-GS|F-GP|F-CS|S|R0|RD|MATCH|SHUFFLE)-s[1-5]", name), "unexpected run")
        updates = details["updates"]
        if not updates and allow_partial:
            continue
        check((details["status"] == "complete" and len(updates) == 8) or
              (allow_partial and details["status"] == "incomplete"), "run not complete")
        folder = root / "results/clean_train" / name
        counts = Counter()
        for i, result in enumerate(updates, 1):
            summary, _ = read(folder/f"update_{i}/summary.json", result["summary_sha256"])
            check(summary["step"] == result["step"] == i and
                  f"{summary['arm']}-s{summary['seed_index']}" == name, "run mismatch")
            credit = result["credit"]
            d = credit["diagnostics"]
            check(credit["path"] == "trainer_forward48" and result["optimizer_steps"] == 8 and
                  result["rollouts"] == d["rollouts"] == 64 and
                  credit["boards"] == 64 + credit["edits"] + d.get("corrections", 0), "audit mismatch")
            elapsed = summary["elapsed_this_attempt"]
            check(math.isfinite(elapsed) and elapsed > 0, "invalid timing")
            durations.append(elapsed)
            counts.update(d)
            counts.update(updates=1, optimizer_steps=8, zero_gradient_steps=result["zero_grad_steps"],
                          boards=credit["boards"], edits=credit["edits"],
                          prompt_tokens=result["tokens"]["prompt_tokens"],
                          completion_tokens=result["tokens"]["completion_tokens"],
                          elapsed_this_attempt=elapsed, rollout_seconds=summary["rollout_cost"]["gpu_seconds"],
                          credit_seconds=summary["credit"]["gpu_seconds"])
        runs[name] = dict(counts)
    check(runs, "no verified run")
    fitted = sum(c["updates"] for c in runs.values())
    total = len(selected) * 8
    return dict(report_sha256=signature, status=r["status"], runs=runs,
                summarized_updates=fitted, planned_selected_updates=total,
                additional_update_hours_at_median_speed=(total-fitted)*median(durations)/3600,
                logged_update_hours=sum(durations)/3600,
                limitations="Update times exclude setup, separate evaluation and failed attempts. "
                            "Rollout and credit times can span retries. Do not sum the three timers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--audit", type=Path, help="consume an existing verified report instead of running again")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--run", help="require a specific completed arm-seed, e.g. RD-s1")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        root = args.worker.resolve()
        report = args.audit or root / "results/verify_diagnostics46.json"
        if not args.audit:
            command = [sys.executable, "-B", "train/verify_train.py", "--out", str(report)]
            if args.tokenizer:
                command.extend(["--tokenizer",str(args.tokenizer.resolve())])
            rc = subprocess.run(command,cwd=root,stdout=sys.stderr,check=False).returncode
            check(rc in (0,2), "verification failed")
        obj = aggregate(root, report, args.run, args.allow_partial)
    else:
        check(not args.audit and not args.run, "use --worker with --audit or --run")
        obj = {"musique_full":forecast(8,5), "musique_full_three_seeds":forecast(8,3),
               "per_target":forecast(6,3), "musique_controls_only":forecast(4,3)}
    result = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(result)
    else:
        print(result,end="")


if __name__ == "__main__":
    main()
