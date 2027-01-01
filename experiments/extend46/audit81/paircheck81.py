"""Read-only, seed-1 MuSiQue training accounting for the S, MATCH and SHUFFLE runs.

python -B -I -S audit81/paircheck81.py --pair PAIR_SHA256 --cost COST_SHA256
The two pins come from the independent transfer record. No worker imports, task
text, model data or labels. The action comparisons are within one rollout source.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE80 = "841ec5ec560ec59055a0e90a147043a3c6de47f2bcd493fc0ff3caab1094dbe2"
SCAN81 = "685daff6f43c8582c84b6f1586dbd4206b73e5de9a7f22a053536f8af5934679"
PAIR81 = "e5688152ec49383fa651597cf19257865ad2ec2b42b99bd137d2378018ff2af2"
COST81 = "ce7f064f64c3b480f8b1645c64999c087eb863ae97cbcdfb63d61dd49270b70a"
LABEL = {"S": "ewr", "MATCH": "match", "SHUFFLE": "shuffle"}
CELLS = {a+"_"+b for a in ("hit", "other") for b in ("positive", "negative", "zero")}
FIXED = set("""posts answerers rollouts empty active_answers answer_prompt answer_completion
    same_signed_total same_support moved changed_by_shuffle""".split())
FIXED.update(k+"_"+key for k in LABEL.values() for key in
             ("active_readers", "reader_prompt", "reader_completion", "hit_active", "nonhit_active"))


def need(cond, why):
    if not cond:
        raise ValueError(why)


def raw(name, pin):
    p = ROOT / name
    need(p.resolve(strict=True) == p and ROOT in p.parents, "noncanonical input")
    data = p.read_bytes()
    need(sha256(data).hexdigest() == pin, "digest mismatch")
    return data


def archive():
    pins = {}
    for line in raw("audit80/evidence.sha256", ARCHIVE80).decode().splitlines():
        pin, name = line.split("  ", 1)
        need(name not in pins and re.fullmatch("[0-9a-f]{64}", pin), "bad archive")
        pins[name] = pin
    for name in ("audit80/paired80.py", "audit65/mask65.py", "audit50/cost.py", "audit61/groups8.py"):
        raw(name, pins[name])
    path = "audit80/cost80.py"
    ns = dict(__name__="cost80", __file__=str(ROOT / path))
    exec(compile(raw(path, pins[path]), str(ROOT / path), "exec"), ns)
    return pins, SimpleNamespace(**ns)


def count(n):
    return type(n) is int and n >= 0


def shape(d, expected):
    need(type(d) is dict and set(d) == set(expected), "field inventory")


def check_counts(z, n):
    """Check signed bins, activation and tokens, independently of the worker."""
    need(type(z) is dict and all(count(v) for v in z.values()), "noninteger count")
    u = Counter(z)
    keys = FIXED | ({"shifted"} if u["posts"] else set())
    for key in CELLS:
        if u[key]:
            keys.update((key, key+"_tokens"))
        need(u[key] <= u[key+"_tokens"] <= 64*u[key], "signed-bin completions")
    shape(z, keys)
    p, empty, moved = u["posts"], u["empty"], u["moved"]
    singleton = n - empty - moved
    need(u["rollouts"] == u["same_signed_total"] == n and
         singleton >= 0 and 2*moved <= p-singleton <= 64*moved and
         sum(u[k] for k in CELLS) == p, "rollout or post counts")
    need(n <= u["answerers"] <= 3*n and u["active_answers"] <= n and
         u["active_answers"] <= u["answer_completion"] <= 32*u["active_answers"] and
         u["answer_prompt"] >= u["active_answers"] and
         bool(u["answer_prompt"]) == bool(u["active_answers"]), "answer tokens")
    hit = {k for k in CELLS if k.startswith("hit_")}
    active = {k for k in CELLS if not k.endswith("_zero")}
    for label, bins in (("match", hit), ("ewr", active)):
        need(sum(u[k] for k in bins) == u[label+"_active_readers"] and
             sum(u[k] for k in bins & hit) == u[label+"_hit_active"] and
             sum(u[k+"_tokens"] for k in bins) == u[label+"_reader_completion"], "sign or hit accounting")
    hits = u["match_active_readers"]
    for label in LABEL.values():
        a = u[label+"_active_readers"]
        need(u[label+"_hit_active"] <= hits and u[label+"_nonhit_active"] <= p-hits and
             u[label+"_hit_active"] + u[label+"_nonhit_active"] == a and
             a <= u[label+"_reader_completion"] <= 64*a and
             a <= u[label+"_reader_prompt"] and bool(a) == bool(u[label+"_reader_prompt"]),
             "active reader accounting")
    # paired80's same_support is MATCH vs S, never SHUFFLE vs S.
    diff = u["hit_zero"] + u["ewr_nonhit_active"]
    need(empty <= u["same_support"] <= n and
         n-u["same_support"] <= diff <= 64*(n-u["same_support"]), "MATCH vs EWR support")
    changed, shifted = u["changed_by_shuffle"], u["shifted"]
    a = u["ewr_active_readers"]
    need(u["shuffle_active_readers"] == a and changed <= min(moved, a) and
         2*changed <= shifted <= min(64*changed, 2*a, p-singleton), "permutation accounting")
    # Equal support sizes constrain possible exchanges, not their identities.
    # One exchange replaces a reader by one with a completion of length 1..64.
    minimum = max(abs(u["ewr_hit_active"] - u["shuffle_hit_active"]),
                  (abs(u["ewr_reader_completion"] - u["shuffle_reader_completion"])+62)//63,
                  int(u["ewr_reader_prompt"] != u["shuffle_reader_prompt"]))
    maximum = min(shifted//2, a, p-a,
                  min(u["ewr_hit_active"], hits-u["shuffle_hit_active"]) +
                  min(u["ewr_nonhit_active"], p-hits-u["shuffle_nonhit_active"]))
    need(minimum <= maximum, "infeasible permutation support")
    return u


def metadata(pair, control, pins, runtime):
    shape(pair, "control script groups cost runtime records seed matched_first training_only scope".split())
    shape(pair["records"], {"S", control})
    need(pair["control"] == control and count(pair["seed"]) and pair["seed"] == 1 and
         pair["matched_first"] is True and pair["training_only"] is True and pair["runtime"] == runtime and
         pair["script"] == pins["audit80/paired80.py"] and pair["groups"] == pins["audit61/groups8.py"]
         and pair["cost"] == pins["audit50/cost.py"], "pair provenance")


def first_view(step):
    return {k:step[k] for k in ("calls", "em", "counts")}


def join(old, new, first):
    """The S entry occurs twice. Bind it once, never count it twice."""
    need(old["records"]["S"] == new["records"]["S"], "reference changed")
    records = dict(old["records"], SHUFFLE=new["records"]["SHUFFLE"])
    need(all(first_view(r["steps"][0]) == first for r in records.values()), "first batch differs")
    return records


def tokens(u, label):
    reader = u[label+"_active_readers"]
    prompt = u[label+"_reader_prompt"] + u["answer_prompt"]
    completion = u[label+"_reader_completion"] + u["answer_completion"]
    return dict(active_readers=reader, active_actions=reader+u["active_answers"],
                active_hit=u[label+"_hit_active"], active_nonhit=u[label+"_nonhit_active"],
                reader_completion=u[label+"_reader_completion"], reader_prompt=u[label+"_reader_prompt"],
                old_prompt=prompt, old_completion=completion, optimizer_tokens=2*(prompt+completion))


def profile(steps, source=None):
    u = Counter()
    for step in steps:
        u.update(step["counts"])
    out = dict(rollouts=u["rollouts"], posts=u["posts"], policy_calls=sum(x["calls"] for x in steps),
               train_em=sum(x["em"] for x in steps), active_answerers=u["active_answers"],
               match_ewr_same_support_rollouts=u["same_support"],
               match_only=u["hit_zero"], ewr_only_vs_match=u["ewr_nonhit_active"],
               ewr_signs={k:u[k] for k in sorted(CELLS)},
               permutable_rollouts=u["moved"], shuffle_changed_rollouts=u["changed_by_shuffle"],
               shuffle_changed_weights=u["shifted"], shuffle_preserved_signed_total=u["same_signed_total"],
               rules_on_these_calls={a:tokens(u, label) for a, label in LABEL.items()})
    if source:
        out["trained_rule"] = source
    return out


def link(arm, entry, proof, receipt, t, union):
    shape(entry, ("steps", "receipt", "union", "counts"))
    head = arm+"-s1"
    need(entry["receipt"] == receipt and entry["union"] == proof["union_sha256"] == union and
         proof["dataset"] == "musique" and proof["run"] == head and
         type(entry["steps"]) is list and len(entry["steps"]) == 8, "receipt or update bounds")
    steps = entry["steps"]
    aggregate = Counter()
    for i, step in enumerate(steps, 1):
        shape(step, ("calls", "counts", "summary", "em"))
        need(step["summary"] == proof["files"][f"results/clean_train/{head}/update_{i}/summary.json"],
             "summary binding")
        u = check_counts(step["counts"], 64)
        need(count(step["em"]) and step["em"] <= 64 and count(step["calls"]) and
             max(64*16, u["posts"]) <= step["calls"]-u["answerers"] <= 64*64, "calls or EM")
        aggregate.update(u)
    z = check_counts(entry["counts"], 512)
    need(dict(aggregate) == entry["counts"], "update reconciliation")
    need(sum(x["calls"] for x in steps) == t["policy_calls"] and
         sum(x["em"] for x in steps) == t["train_em"] and z["answerers"] == t["answerer_calls"] and
         z["posts"] == t["posts"] and z["empty"] == t["empty"] and
         z["rollouts"] == t["policy_trajectories"], "cost reconciliation")
    posts_output = sum(z[k+"_tokens"] for k in CELLS)
    need(posts_output + z["answer_completion"] + t["policy_calls"] - z["posts"] - z["active_answers"]
         <= t["policy_output"], "output coverage")
    actual = tokens(z, LABEL[arm])
    for kind in ("completion", "prompt"):
        value = actual["old_"+kind]
        need(t[f"old_policy_{kind}_tokens"] == value and
             t[f"optimizer_{kind}_tokens"] == 2*value, "optimizer tokens")
    need(actual["optimizer_tokens"] == t["optimizer_tokens"], "total optimizer tokens")
    if arm == "S":
        need(actual["active_readers"] == t["active_reader_actions"] and
             actual["active_actions"] == t["active_actions"], "sealed action count")
    return dict(receipt=receipt, updates_2_to_8=profile(steps[1:], arm), all_updates=profile(steps, arm),
                measured_cost={k:t[k] for k in ("policy_tokens", "teacher_padded_positions",
                    "optimizer_tokens", "zero_gradient_steps", "nonzero_gradient_steps", "no_action_steps")})


def reference_mask(mask, pins, runtime, record):
    """All or no posted readers active per trajectory implies shuffle preserves
    the support on that source. Equal token totals alone do not imply this."""
    row = mask["runs"]["S"]
    need(mask["script"] == pins["audit65/mask65.py"] and mask["helper"] == pins["audit61/groups8.py"]
         and mask["runtime"] == runtime and mask["seed"] == 1 and row["receipt"] == record["receipt"],
         "reference mask provenance")
    yes, no = row["groups"]["alias_present"], row["groups"]["no_alias"]
    z = record["counts"]
    need(yes["rollouts"] + no["rollouts"] == z["rollouts"] and
         yes["posts"] + no["posts"] == z["posts"] and
         yes["nonzero_readers"] == yes["posts"] == z["ewr_active_readers"] and
         no["nonzero_readers"] == 0 and all(z["ewr_"+k] == z["shuffle_"+k] for k in
             ("reader_prompt", "reader_completion", "hit_active", "nonhit_active")), "reference mask totals")
    return dict(active_posts=yes["posts"], inactive_posts=no["posts"],
                same_nonzero_reader_positions_on_S=True, shared_first_update_included=True,
                basis="All posted readers active on each alias-present S rollout and none on every "
                      "alias-absent S rollout. Permutations stay within a rollout.")


def audit(pair_pin, cost_pin):
    need(pair_pin == PAIR81 and cost_pin == COST81, "independent transfer pins required")
    pins, cost = archive()
    c = cost.load_control()

    def read(path, pin=None):
        return c.decode(raw(path, pins[path] if pin is None else pin))

    def paired(path, control, runtime, pin=None):
        data = raw(path, pins[path] if pin is None else pin)
        doc = c.decode(data)
        need(data == (json.dumps(doc, sort_keys=True, allow_nan=False)+"\n").encode(), "pair encoding")
        metadata(doc, control, pins, runtime)
        return doc

    prior_cost = pins["evidence/audit62/cost-musique-MATCH-s1.json"]
    earlier = cost.audit(80, pins["evidence/audit80/files80.json"], "MATCH-s1", prior_cost)
    current = cost.audit(81, SCAN81, "SHUFFLE-s1", cost_pin)
    need(earlier == read("audit80/counts.json") and earlier["cost_checked"] and current["cost_checked"]
         and current["accepted_receipts"] == 40 and current["missing_for_groups8"] == ["F-GS", "F-GP"]
         and earlier["first_union"] == current["first_union"] and
         earlier["reference_cost"] == current["reference_cost"], "cost and receipt status")
    scans = read("evidence/audit81/files81.json", SCAN81)["runs"]
    sr = read("evidence/fit50/verified/musique/S-s1.json")
    runtime = sr["runtime"]
    previous = "evidence/audit80/paired-MATCH-s1.json"
    old = paired(previous, "MATCH", runtime)
    new = paired("evidence/audit81/paired-SHUFFLE-s1.json", "SHUFFLE", runtime, pair_pin)
    first = read("audit80/pair.json")
    need(first["input_sha"] == pins[previous] and first["matched_updates"] == [1]
         and first["training_only"] is True, "prior pairing")
    records = join(old, new, first["first"])
    costs = dict(S=read("audit79/ledger.json")["by_seed"]["1"]["arms"]["S"],
                 MATCH=earlier["totals"], SHUFFLE=current["totals"])
    runs = {}
    for arm, record in records.items():
        key = "musique/"+arm+"-s1"
        receipt = scans[key]["receipt"]
        proof = read(f"evidence/fit50/verified/{key}.json", receipt)
        need(all(proof[k] == sr[k] for k in ("runtime", "dev", "caps", "initial", "backend")),
             "different training settings")
        runs[arm] = link(arm, record, proof, receipt, costs[arm], current["first_union"])
    basis = reference_mask(read("evidence/audit65/mask-musique-s1.json"), pins, runtime, records["S"])
    return dict(status="checked", dataset="musique", seed=1, training_only=True, matched_updates=[1],
                heldout_checked=False, groups8_verified=False, missing_for_groups8=current["missing_for_groups8"],
                archive_sha256=ARCHIVE80, scan_sha256=SCAN81, pair_sha256=pair_pin, cost_sha256=cost_pin,
                shared_first=profile([first["first"]]), reference_support=basis, runs=runs,
                scope="One shared first batch. Later updates follow each arm's own training trajectories. "
                      "Rules evaluated on another arm's calls are arithmetic reassignments. "
                      "Changed weights can retain the same nonzero positions. The control trajectories "
                      "after update one have no position-level support comparison in these aggregates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pair", required=True, metavar="SHA256")
    parser.add_argument("--cost", required=True, metavar="SHA256")
    args = parser.parse_args()
    try:
        result = audit(args.pair, args.cost)
    except (ValueError, TypeError, AttributeError, OSError, KeyError, OverflowError, IndexError, RecursionError) as e:
        print(json.dumps(dict(status="rejected", reason=str(e) if type(e) is ValueError else type(e).__name__)))
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
