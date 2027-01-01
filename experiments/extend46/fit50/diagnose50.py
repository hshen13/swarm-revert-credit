"""Summarize fit50 CPU verification and independently charge committed update costs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit50"))
from cost import BACKEND, MODE, TOKENS, check, finite, inspect_update, read


def forecast(arms, seeds, caps):
    runs = arms * seeds
    return dict(runs=runs, updates=8*runs, optimizer_steps=64*runs, training_question_visits=128*runs,
                trajectories=512*runs, max_policy_calls=67*512*runs, caps=caps,
                max_prompted_policy_completion_tokens=(64*caps[0]+3*caps[1])*512*runs)


def verify_report(r, root):
    check(r["status"] in ("pass", "incomplete") and not r["errors"] and not r["review"],
          "training errors or review unresolved")
    check(r["verifier_sha256"] == sha256((root/"train/verify_train.py").read_bytes()).hexdigest()
          and r["retokenized_factual_prompts"] > 0, "wrong verifier or missing tokenizer replay")
    check(root.name in ("wiki", "musique", "hotpot"), "unknown dataset")
    source = root.name == "musique"
    expected = {f"{arm}-s{i}" for arm in MODE if source or arm not in ("SHUFFLE", "MATCH")
                for i in range(1, 6 if source else 4)}
    check(set(r["runs"]) == expected and r["expected_runs"] == len(expected), "wrong run inventory")
    updates = complete = 0
    for details in r["runs"].values():
        n = len(details["updates"])
        check((n == 8 and details["status"] == "complete") or
              (n < 8 and details["status"] == "incomplete") or
              (n == 0 and details["status"] == "pending"), "invalid run status")
        updates += n
        complete += n == 8
    check(r["verified_updates"] == updates and r["verified_rollouts"] == 64*updates and
          r["verified_optimizer_steps"] == 8*updates and r["complete_runs"] == complete and
          (r["status"] == "pass") == (complete == len(expected)), "wrong verifier totals")


def reconcile(g, result, step, arm):
    credit = result["credit"]
    d = credit["diagnostics"]
    check(result["step"] == step and result["optimizer_steps"] == g["optimizer_steps"]
          and result["zero_grad_steps"] == g["zero_gradient_steps"]
          and result["rollouts"] == d["rollouts"] == g["policy_trajectories"]
          and result["calls"] == g["policy_calls"] and d["posted"] == g["posts"]
          and d["reader_calls"] == g["reader_calls"] and d["empty"] == g["empty"]
          and credit["path"] == BACKEND and credit["boards"] == g["scored_boards"]
          and credit["edits"] == g["edits"], "verification and cost logs disagree")
    tokens = result["tokens"]
    check(tuple(tokens[k] for k in TOKENS) == (g["policy_input"], g["policy_output"],
          g["policy_cached_input"]), "rollout token mismatch")
    if MODE[arm] == "P":
        for key, measured in (("cascades", "hard_cascades"), ("corrections", "rd_cascades"),
                              ("full_rescues", "avoided_cascades")):
            check(d.get(key, 0) == g[measured], "incorrect cascade diagnostics")
        for key in ("saved_descendants", "lost_descendants", "r0_insertions", "rd_insertions",
                    "r0_repaired", "rd_repaired", "r0_candidates", "rd_candidates"):
            check(d.get(key, 0) == g[key], "incorrect repair diagnostics")
    # Retain the fit48 report names. Shared counters appear once, never twice.
    merged = dict(g, updates=1, boards=credit["boards"], **tokens)
    for key, value in d.items():
        check(finite(value) and merged.get(key, value) == value, "inconsistent diagnostic")
        merged[key] = value
    return merged


def aggregate(root, audit, run, allow_partial):
    report, signature = read(audit)
    verify_report(report, root)
    check(report["status"] == "pass" or run or allow_partial, "complete audit required")
    selected = {run: report["runs"][run]} if run else report["runs"]
    runs, first, durations = {}, {}, []
    caps = None
    for name, details in selected.items():
        updates = details["updates"]
        if not updates and allow_partial:
            continue
        check(details["status"] == "complete" or allow_partial, "run not complete")
        folder = root / "results/clean_train" / name
        config, _ = read(folder/"config.json")
        current = config["reader_cap"], config["answerer_cap"]
        check(caps in (None, current), "inconsistent policy caps")
        caps = current
        counts = Counter()
        for step, result in enumerate(updates, 1):
            g, h = inspect_update(folder/f"update_{step}", config, result["summary_sha256"])
            if step == 1:
                check(first.setdefault(config["seed_index"], h) == h, "initial scoring union differs")
            counts.update(reconcile(g, result, step, config["arm"]))
            durations.append(g["elapsed_this_attempt"])
        runs[name] = dict(counts)
    check(runs, "no verified run")
    total = len(selected) * 8
    return dict(backend=BACKEND, dataset=root.name, caps=caps, report_sha256=signature,
                status=report["status"], runs=runs, summarized_updates=len(durations),
                planned_selected_updates=total, logged_update_hours=sum(durations)/3600,
                additional_update_hours_at_median_speed=(total-len(durations))*median(durations)/3600,
                accounting="alias_sequences, teacher_input and teacher_target charge the deduplicated "
                           "physical union once per update. teacher_padded_positions includes padding. "
                           "logical_* and boards describe the selected projection including paired diagnostics. "
                           "prompt_tokens and completion_tokens repeat policy_input and policy_output. "
                           "Old-policy scoring and optimizer replay are separate unpadded token counts.",
                limitations="Only selected verified commits are costed. Initial unions are compared within "
                            "selected runs by seed. Update times exclude setup, evaluation and failed attempts. "
                            "Rollout and credit timers may span retries. Do not sum the three timers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--audit", type=Path, help="consume an existing tokenizer-verified report")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--run", help="select a specific arm and seed, e.g. RD-s1")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        root = args.worker.resolve()
        report = args.audit or root / "results/verify_diagnostics50.json"
        if not args.audit:
            command = [sys.executable, "-B", "train/verify_train.py", "--out", str(report)]
            if args.tokenizer:
                command.extend(["--tokenizer", str(args.tokenizer.resolve())])
            rc = subprocess.run(command, cwd=root, stdout=sys.stderr, check=False).returncode
            check(rc in (0, 2), "verification failed")
        obj = aggregate(root, report, args.run, args.allow_partial)
    else:
        check(not any((args.audit, args.run, args.allow_partial, args.tokenizer)), "use --worker")
        obj = dict(wiki=forecast(6, 3, (32, 16)), hotpot=forecast(6, 3, (64, 32)),
                   musique=forecast(8, 5, (64, 32)),
                   assumptions="Conditional on development eligibility and fit50 worker caps. "
                               "Physical teacher cost depends on realized boards and alias overlap.")
    result = json.dumps(obj, indent=2, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
