"""Local cross-check of MuSiQue seed 1 against the earlier per-run exports.

No arguments checks the six references frozen by round 81 only. After groups8
use --scan N SHA256 --report SHA256 --gs-cost SHA256 --gp-cost SHA256. The
pins must be recorded independently of the local files. No worker access.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "dff5ad4f215155051500c167d14c7885e1da345d2edd2925b23f69e7c3f73fbd"
EXTRA_FIELDS = {"train_em", "zero_factual", "no_action_steps"}
FROZEN = ("R0", "RD", "F-CS", "S", "MATCH", "SHUFFLE")


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def exact(a, b):
    # Python's == would silently accept False for 0.
    def encode(x):
        return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return encode(a) == encode(b)


def archive():
    path = ROOT / "audit81/evidence.sha256"
    need(path.resolve(strict=True) == path, "archive path")
    data = path.read_bytes()
    need(sha256(data).hexdigest() == ARCHIVE, "archive changed")
    lines = [line.split("  ", 1) for line in data.decode().splitlines()]
    pins = {key:h for h,key in lines}
    need(len(lines) == len(pins), "duplicate path")
    key = "audit79/control_extra79.py"
    path = ROOT / key
    need(path.resolve(strict=True) == path, "helper path")
    data = path.read_bytes()
    need(sha256(data).hexdigest() == pins[key], "changed count checker")
    ns = dict(__name__="control_extra79", __file__=str(path))
    exec(compile(data, str(path), "exec"), ns)
    extra = SimpleNamespace(**ns)
    h = extra.helper()  # Checks worker source hashes only. Never imports groups8.
    h.s.raw(ROOT / "audit62/run_cost.py", pins["audit62/run_cost.py"])
    return pins, extra, h


def load_cost(h, pins, arm, pin=None):
    # Seed 1's two readmission arms were exported together in one file.
    tag = "2" if arm in ("R0", "RD") else arm
    key = f"evidence/audit62/cost-musique-{tag}-s1.json"
    data = h.decode(h.s.raw(ROOT/key, pins[key] if pin is None else pin))
    head = arm + "-s1"
    need(data["scope"] == "MuSiQue training only" and data["script"] == pins["audit62/run_cost.py"]
         and set(data["runs"]) == ({"R0-s1", "RD-s1"} if tag == "2" else {head}), "wrong cost source")
    ref = data["runs"][head]
    path = f"evidence/fit50/verified/musique/{head}.json"
    receipt = h.decode(h.s.raw(ROOT/path, pins[path] if pin is None else ref["receipt"]))
    need((pin is not None or ref["receipt"] == pins[path]) and receipt["run"] == head and
         receipt["runtime"] == data["runtime"] and receipt["union_sha256"] == ref["first_union"],
         "cost receipt")
    return ref


def bind_cost(row, ref, union):
    """groups8 and run_cost both sum inspect_update in update order."""
    t = ref["totals"]
    need(ref["receipt"] == row["receipt"] and ref["first_union"] == union, "receipt mismatch")
    need(EXTRA_FIELDS <= set(t) and exact(row["cost"], {k:v for k,v in t.items() if k not in EXTRA_FIELDS}),
         "run_cost differs from groups8")
    need(exact(ref["zero_steps"], row["zero_gradient_steps"]) and
         sum(e["actions"] == 0 for e in ref["zero_steps"]) == t["no_action_steps"], "zero-step details")
    need(t["train_em"] == row["audit"]["correct"] and
         t["policy_calls"] == row["audit"]["action_seeds_checked"], "action or training counts")
    # zero_factual has no full-run counterpart in groups8, so do not infer it
    # from the number of four-rollout groups whose scores are all zero.


def bind_steps(arm, row, prior):
    """Cross-check the independent pair exports at their original update resolution."""
    label = {"MATCH":"match", "SHUFFLE":"shuffle", "S":"ewr"}[arm]
    need(row["receipt"] == prior["receipt"], "paired source")
    for step, old in zip(row["steps"], prior["steps"], strict=True):
        c, a, u = step["counts"], step["audit"], old["counts"]
        # A permutation preserves the multiset of signed weights, even when
        # individual locations differ. MATCH weights are binary.
        negatives = 0 if arm == "MATCH" else u.get("hit_negative", 0) + u.get("other_negative", 0)
        need(step["summary"] == old["summary"] and a["correct"] == old["em"]
             and a["action_seeds_checked"] == old["calls"] and a["empty"] == u["empty"]
             and c["posted"] == u["posts"] and c["answerer"] == u["answerers"]
             and c["posted_nonzero"] == u[label+"_active_readers"] and c["posted_negative"] == negatives
             and c["answerer_nonzero"] == u["active_answers"], "paired update mismatch")
        if arm == "SHUFFLE":
            need(a["changed_assignments"] == u.get("shifted", 0) and
                 a["changed_rollouts"] == u["changed_by_shuffle"] and
                 a["permutable_rollouts"] == u["moved"], "permutation totals")


def audit(scans=(), report=None, gs=None, gp=None):
    pins, extra, h = archive()
    def read(key):
        return h.decode(h.s.raw(ROOT/key, pins[key]))
    refs = {arm:load_cost(h, pins, arm) for arm in FROZEN}
    pairs = read("evidence/audit80/paired-MATCH-s1.json")["records"]
    later = read("evidence/audit81/paired-SHUFFLE-s1.json")["records"]
    need(exact(pairs["S"], later["S"]), "S changed between exports")
    pairs["SHUFFLE"] = later["SHUFFLE"]
    baseline = read("evidence/audit65/effective-musique-s1.json")["runs"]
    for arm, r in (*pairs.items(), *baseline.items()):
        need(refs[arm]["receipt"] == r["receipt"], "archive receipt mismatch")
    need(len({x["first_union"] for x in refs.values()}) == 1, "reference union")
    out = dict(training_only=True, seed=1, dataset="musique", archive=ARCHIVE,
               archived_references=len(refs), heldout_checked=False)
    if not scans and report is gs is gp is None:
        return dict(out, status="round81_references_only", eight_checked=False)
    need(scans and all(h.s.valid_hash(x) for x in (report, gs, gp)), "provide scan, report and both cost pins")
    chain = [(n, pins[f"evidence/audit{n}/files{n}.json"]) for n in (79, 80, 81)]
    # The existing checker gates on eight accepted receipts before opening the report.
    result = extra.audit((1, report), [*chain, *scans])
    data = h.decode(h.s.raw(ROOT/"evidence/audit61/groups8-musique-s1.json", report))
    refs.update({arm:load_cost(h, pins, arm, pin) for arm,pin in (("F-GS",gs), ("F-GP",gp))})
    for arm, row in data["arms"].items():
        bind_cost(row, refs[arm], data["step_one"]["same_union"])
        if arm in pairs:
            bind_steps(arm, row, pairs[arm])
        if arm in baseline:
            old = baseline[arm]["counts"]
            now = result["by_arm"][arm]
            need(old["active"] == now["active_actions"] and old["active_reader"] == now["nonzero_reader"],
                 "main-arm exposure mismatch")
    return dict(out, status="checked", eight_checked=True, scan=result["scan"],
                scan_sha256=result["scan_sha256"], report=report, gs_cost=gs, gp_cost=gp,
                exact_cost_rows=len(refs), signed_updates_checked=sum(len(v["steps"]) for v in pairs.values()),
                zero_events_checked=sum(len(v["zero_steps"]) for v in refs.values()),
                first=result["per_seed"][0]["first"])


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--scan", nargs=2, action="append", default=[], metavar=("N","SHA256"))
    p.add_argument("--report")
    p.add_argument("--gs-cost")
    p.add_argument("--gp-cost")
    args = p.parse_args()
    try:
        result = audit(args.scan, args.report, args.gs_cost, args.gp_cost)
    except (ValueError, TypeError, OSError, KeyError, IndexError, AttributeError, OverflowError) as e:
        print(json.dumps(dict(status="rejected", reason=str(e) if type(e) is ValueError else type(e).__name__)))
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
