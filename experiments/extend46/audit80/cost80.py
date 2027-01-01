"""Read-only MuSiQue control cost check against archived fit50 receipts.

python -B -I -S audit80/cost80.py --scan 80 SCAN_SHA256 --head MATCH-s1 --cost COST_SHA256
Use independently recorded pins. Later scans must preserve the accepted prefix.
Exit 0 checks one control and its same-seed S reference. Exit 2 means no accepted
receipt for that control in this snapshot. Exit 1 rejects inconsistent evidence.
Only anonymous metadata and counters are read. No group credit or efficacy test.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "96e95ea65b387d2559ba310f36e7928c80d773695bf533d4043ef04f7847792c"
CONTROL = "e7a26e7473e8e0f865bcaa1a441dd7f6da49eb6cace77a38cc4947b80a1b7b98"
SCAN80 = "e625fcb8b26345094022da4d1bf488c9409a089db2ad9817a8a5f8366a542e6a"
MATCH80 = "f70c5cdb12f71a84a88eadb2fcfe65c694012c1805888269c480aac50c0a46d2"
TIMES = {"elapsed_this_attempt", "credit_seconds", "rollout_seconds"}
COUNTS = set("""steps questions policy_trajectories optimizer_steps zero_gradient_steps
    no_action_steps train_em zero_factual empty unparsable final_cut reader_calls
    answerer_calls posts policy_cuts policy_calls policy_input policy_output
    policy_cached_input edits scored_boards union_plan_corrections microbatches
    alias_sequences all_plans_alias_sequences teacher_input teacher_target
    teacher_padded_positions teacher_padding logical_alias_sequences
    logical_teacher_input logical_teacher_target old_policy_prompt_tokens
    old_policy_completion_tokens optimizer_prompt_tokens optimizer_completion_tokens""".split())
EVENT = set("""update epoch batch samples actions posts proposed cut em_count
    zero_factual binary_rollouts""".split())
BUDGET = """reader_calls answerer_calls policy_calls policy_input policy_output policy_tokens
    policy_uncached_tokens teacher_tokens_before_padding teacher_padded_positions
    old_policy_tokens optimizer_tokens nonzero_gradient_steps""".split()


def require(condition, why):
    if not condition:
        raise ValueError(why)


def load_control():
    path = ROOT / "audit78/control78.py"
    require(path.resolve(strict=True) == path, "helper path")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == CONTROL, "receipt helper drift")
    ns = dict(__name__="control78", __file__=str(path))
    exec(compile(data, str(path), "exec"), ns)
    return SimpleNamespace(**ns)


def archive(c):
    pins = c.manifest(ROOT / "audit79/evidence.sha256", ARCHIVE)
    require(pins["audit78/control78.py"] == CONTROL, "helper not in archive")
    for path in ("audit50/cost.py", "audit61/groups8.py", "audit62/run_cost.py", "audit65/effective65.py"):
        c.s.raw(ROOT / path, pins[path])
    return pins


def strict_counts(x, fields):
    require(type(x) is dict and set(x) == fields and
            all(type(x[k]) is int and x[k] >= 0 for k in fields), "count schema")


def optimizer(t, events, all_readers):
    require(type(events) is list and len(events) == t["zero_gradient_steps"] <= 64,
            "zero-gradient event count")
    seen = {}
    for x in events:
        strict_counts(x, EVENT)
        pos = u, e, b = x["update"], x["epoch"], x["batch"]
        require(1 <= u <= 8 and 1 <= e <= 2 and 1 <= b <= 4 and pos not in seen, "optimizer position")
        seen[pos] = x
        require(x["samples"] == 16 and x["binary_rollouts"] == 0 and
                max(x["em_count"], x["zero_factual"]) <= 16 and
                max(x["posts"], x["cut"], 16 * 16) <= x["proposed"] <= 64 * 16 and
                x["actions"] <= 16 + x["proposed" if all_readers else "posts"], "zero batch")
    require(list(seen) == sorted(seen), "event order")
    # Same tasks and active set in the two epochs. A zero gradient with actions
    # need not recur, whereas a batch without actions is empty in both epochs.
    for (u, e, b), x in seen.items():
        other = seen.get((u, 3-e, b))
        if other is not None or x["actions"] == 0:
            require(other == dict(x, epoch=3-e), "inconsistent optimizer replay")
    require(sum(x["actions"] == 0 for x in events) == t["no_action_steps"], "no-action count")
    for epoch in (1, 2):
        rows = [x for x in events if x["epoch"] == epoch]
        for name, total in (("em_count", "train_em"), ("posts", "posts"),
                            ("zero_factual", "zero_factual"), ("proposed", "reader_calls")):
            require(sum(x[name] for x in rows) <= t[total], "per-epoch exposures")
        require(sum(x["cut"] for x in rows) <= t["policy_cuts"] - t["final_cut"], "reader cuts")
    max_readers = t["reader_calls" if all_readers else "posts"]
    # Only the final answerer per trajectory can have nonzero advantage.
    for kind in ("prompt", "completion"):
        old = t["old_policy_" + kind + "_tokens"]
        require(t["optimizer_" + kind + "_tokens"] == 2*old, "replay token multiplicity")
        require((old == 0) == (t["no_action_steps"] == 64), "missing active tokens")
    require(t["old_policy_prompt_tokens"] <= t["policy_input"] and
            t["old_policy_completion_tokens"] <= min(64*max_readers + 32*512,
                t["policy_output"] - (t["policy_calls"] - max_readers - 512)), "active token bounds")


def teacher(t, projection, first):
    posted = t["posts"]
    corrections = t["union_plan_corrections"]
    logical, physical = t["logical_alias_sequences"], t["alias_sequences"]
    total = t["all_plans_alias_sequences"]
    require(corrections <= posted and t["edits"] == (posted if projection == "H" else 0)
            and t["scored_boards"] == 512 + t["edits"], "logical projection")
    require(8 <= t["microbatches"] <= physical <= 8*t["microbatches"] and
            physical <= min(total, t["teacher_input"], t["teacher_target"]) and
            t["teacher_input"] + t["teacher_target"] + t["teacher_padding"]
            == t["teacher_padded_positions"] <= 40960 * t["microbatches"], "physical teacher")
    require(t["scored_boards"] <= logical <= min(t["logical_teacher_input"], t["logical_teacher_target"])
            and t["logical_teacher_input"] + t["logical_teacher_target"] <= 40960 * logical,
            "logical teacher")
    # D, H, P repeat each factual alias list on every edit. G is factual only.
    # P also has a nonempty alias list for every correction, even for G controls.
    lower = 3*logical + 512 if projection == "H" else 4*logical + 3*posted
    require(total >= lower + corrections, "all-plan alias count")
    phys, plans = first["physical"], first["logical"]
    plan = plans[projection]
    require(t["alias_sequences"] >= phys["sequences"] + 7 and
            t["microbatches"] >= phys["microbatches"] + 7 and
            t["teacher_input"] >= phys["prompt_tokens"] + 7 and
            t["teacher_target"] >= phys["completion_tokens"] + 7 and
            posted >= plans["H"]["boards"] - 64 and
            corrections >= plans["P"]["boards"] - plans["H"]["boards"] and
            logical >= plan["sequences"] + 448 and
            t["logical_teacher_input"] >= plan["prompt_tokens"] + 448 and
            t["logical_teacher_target"] >= plan["completion_tokens"] + 448,
            "first-union projection exceeds run totals")


def charge(arm, row, r, first):
    t = row["totals"]
    require(type(t) is dict and set(t) == COUNTS | TIMES, "total schema")
    strict_counts({k: t[k] for k in COUNTS}, COUNTS)
    require(all(type(t[k]) in (int, float) and isfinite(t[k]) and t[k] >= 0 for k in TIMES) and
            t["credit_seconds"] + t["rollout_seconds"] <= t["elapsed_this_attempt"] == r["elapsed"],
            "timing")
    n = t["policy_trajectories"]
    require(t["steps"] == 8 and t["questions"] == 128 and n == r["rollouts"] == 512 and
            t["optimizer_steps"] == r["optimizer_steps"] == 64, "scheduled exposure")
    readers, answers, calls = t["reader_calls"], t["answerer_calls"], t["policy_calls"]
    require(max(t[k] for k in ("train_em", "unparsable", "final_cut", "empty", "zero_factual")) <= n and
            n - t["empty"] <= t["posts"] <= min(readers, 64*(n-t["empty"])) and
            16*n <= readers <= 64*n and n <= answers <= 3*n and calls == readers + answers, "episode counts")
    cuts = t["policy_cuts"]
    answer_cuts = t["final_cut"] + answers - n
    require(t["policy_input"] >= calls and t["policy_cached_input"] <= t["policy_input"] and
            t["final_cut"] <= cuts <= readers + answer_cuts and
            calls + 31*cuts + 32*max(0, cuts-answer_cuts) <= t["policy_output"] <= 64*readers + 32*answers,
            "rollout tokens")
    teacher(t, "G" if arm in ("F-GS", "F-GP") else "H", first)
    optimizer(t, row["zero_steps"], arm == "F-GS")
    return dict(t, policy_tokens=t["policy_input"] + t["policy_output"],
                policy_uncached_tokens=t["policy_input"] + t["policy_output"] - t["policy_cached_input"],
                teacher_tokens_before_padding=t["teacher_input"] + t["teacher_target"],
                old_policy_tokens=t["old_policy_prompt_tokens"] + t["old_policy_completion_tokens"],
                optimizer_tokens=t["optimizer_prompt_tokens"] + t["optimizer_completion_tokens"],
                nonzero_gradient_steps=t["optimizer_steps"] - t["zero_gradient_steps"])


def validate(pair, head, doc, r, receipt, script):
    arm, seed = head.rsplit("-s", 1)
    require(all(type(pair[k]) is int for k in ("seed_index", "step", "rollouts")) and
            (pair["dataset"], pair["seed_index"], pair["step"], pair["rollouts"],
             pair["stage"], pair["backend"], pair["violations"]) ==
            ("musique", int(seed), 1, 64, "completed", "trainer_union50", []) and
            all(pair[k] is True for k in ("passed", "same_initial_weights",
                                          "same_sampled_calls_and_final_boards", "same_union")),
            "four-arm reference")
    require(type(doc) is dict and set(doc) == {"runs", "runtime", "scope", "script"} and
            doc["scope"] == "MuSiQue training only" and doc["runtime"] == r["runtime"] and
            doc["script"] == script and type(doc["runs"]) is dict and set(doc["runs"]) == {head},
            "cost scope or provenance")
    row = doc["runs"][head]
    require(type(row) is dict and set(row) == {"first_union", "receipt", "totals", "zero_steps"} and
            row["receipt"] == receipt and r["run"] == head and
            row["first_union"] == r["union_sha256"] == pair["union_sha256"], "receipt or union mismatch")
    return charge(arm, row, r, pair["cost"])


def audit(rev, scan_pin, head, cost_pin):
    require(re.fullmatch(r"(MATCH|SHUFFLE|F-GP|F-GS)-s[1-5]", head), "invalid control")
    require(type(rev) is int and 80 <= rev <= 999 and (rev != 80 or scan_pin == SCAN80), "invalid scan")
    c = load_control()
    pins = archive(c)
    require(c.s.valid_hash(cost_pin) and (head != "MATCH-s1" or cost_pin == MATCH80), "cost pin")
    scans = [(79, pins["evidence/audit79/files79.json"]), (80, SCAN80)]
    if rev > 80:
        scans.append((rev, scan_pin))
    status = c.audit(scans)
    seed = head.rsplit("-s", 1)[1]
    missing = status["missing_for_groups8"][seed]
    out = dict(head=head, training_only=True, dataset="musique", scan=rev, scan_sha256=scan_pin,
               archive_sha256=ARCHIVE, accepted_receipts=status["accepted"], dev_seal=status["dev_seal"],
               missing_for_groups8=missing, ready_for_groups8=not missing, groups8_verified=False,
               sampled_action_pair_checked=False, credit_assignment_checked=False, heldout_checked=False)
    if "musique/" + head in status["pending"]:
        return dict(out, status="pending", cost_checked=False)
    scan = c.decode(c.s.raw(ROOT / f"evidence/audit{rev}/files{rev}.json", scan_pin))
    pair_path = f"evidence/audit50/paired-musique-s{seed}.json"
    pair = c.decode(c.s.raw(ROOT / pair_path, pins[pair_path]))

    def read_one(run, pin=None):
        receipt = scan["runs"]["musique/" + run]["receipt"]
        receipt_path = f"evidence/fit50/verified/musique/{run}.json"
        cost_path = f"evidence/audit62/cost-musique-{run}.json"
        if pin is None:
            require(receipt == pins[receipt_path], "archived S receipt")
            pin = pins[cost_path]
        r = c.decode(c.s.raw(ROOT / receipt_path, receipt))
        data = c.s.raw(ROOT / cost_path, pin)
        doc = c.decode(data)
        require(data == (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n").encode(),
                "noncanonical cost")
        t = validate(pair, run, doc, r, receipt, pins["audit62/run_cost.py"])
        return t, r, receipt, doc["runs"][run]["zero_steps"]

    reference = "S-s" + seed
    s, prior, _, _ = read_one(reference)
    ledger = c.decode(c.s.raw(ROOT / "audit79/ledger.json", pins["audit79/ledger.json"]))
    require(ledger["status"] == "checked" and ledger["training_only"] is True and
            all(ledger["by_seed"][seed]["arms"]["S"][k] == v for k, v in s.items()), "S ledger")
    t, r, receipt, zeros = read_one(head, cost_pin)
    require(all(r[k] == prior[k] for k in ("dev", "initial", "runtime", "backend", "caps",
                                          "rollouts", "optimizer_steps", "union_sha256")), "control settings")
    return dict(out, status="checked", cost_checked=True, cost_sha256=cost_pin, receipt=receipt,
                reference=reference, first_summary=r["files"][f"results/clean_train/{head}/update_1/summary.json"],
                first_union=r["union_sha256"], first_union_matches=True,
                development_report=r["dev"], caps=r["caps"], same_scheduled_exposure=True,
                totals=t, zero_steps=zeros, reference_cost={k:s[k] for k in BUDGET},
                control_minus_reference={k:t[k]-s[k] for k in BUDGET},
                measured_counts_match=all(t[k] == s[k] for k in BUDGET),
                scope="One accepted control vs same-seed S. Training counters only. Receipt readiness "
                      "does not verify eight-arm credits, actions, equal compute or held-out performance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", nargs=2, required=True, metavar=("REV", "SHA256"))
    parser.add_argument("--head", required=True)
    parser.add_argument("--cost", required=True, metavar="SHA256")
    args = parser.parse_args()
    try:
        result = audit(int(args.scan[0]), args.scan[1], args.head, args.cost)
    except (ValueError, KeyError, AttributeError, TypeError, OSError, OverflowError, IndexError, RecursionError) as e:
        print(json.dumps(dict(status="rejected", reason=str(e) if type(e) is ValueError else type(e).__name__)))
        return 1
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["cost_checked"] else 2


if __name__ == "__main__":
    sys.exit(main())
