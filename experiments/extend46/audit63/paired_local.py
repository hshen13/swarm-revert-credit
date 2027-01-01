"""Offline, read-only first-update verification. python -B paired_local.py [musique|wiki] [seed]

Exit 2 indicates no formal four-arm first-update report, even when the completed
arms agree. Exit 0 covers the first-update report plus available references.
Full-run coverage is separately flagged. This cannot replay private samples.
"""
import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
ARMS = ("F-CS", "S", "R0", "RD")
INITIAL = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
CONFIG = {
    "wiki": (3, [32, 16], "b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6",
             "e2b35d83ba20d4d061ea6bb46e4f4e59c56b4a38019a6ceabaf7e2e17ac006dd"),
    "musique": (5, [64, 32], "8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9",
                "8454efbb2719ec79225c1eb45db0ff5996c1b109a7b30a6012423d8222fae228")}
WIKI = ("94462f4180c32aa24bfb28c6c0afc1019255e4400085b2684887231c6750834c",
        "5d3a5041d9f4e91579ebd95e70dc0344ff79f305237dfb1f8ac79b0c0afd00cd",
        "b3937fa01a9c586f4ec357b27e6d631ff6276aac9c5a48453b9720e67308b39c")
SHADOW = "29740bfe508206f6cbd32b43aa0239062ffb6ae229b0efe743a51dcf403fbcc5"
COUNTS = ("n", "changed", "gt_1e_6", "gt_1e_3", "gt_1e_2")
FLOATS = ("sum_abs", "sum_signed", "max_abs")
EXTRA = ("zero_to_nonzero", "nonzero_to_zero", "sign_reversals", "affected_episodes", "affected_questions")
TEACHER = ("board_groups", "groups_all_inputs_same", "sequences", "same_input", "different_input")
PARTS = ("factual", "edit_non_cascade", "edit_cascade", "correction")


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def nat(n):
    return type(n) is int and n >= 0


def sig(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s)


def exact(m, fields):
    need(type(m) is dict and set(m) == set(fields), "missing or unexpected fields")


def unique(items):
    need(len(dict(items)) == len(items), "duplicate key")
    return dict(items)


def read(path):
    need(path.resolve() == path, "unexpected path alias")
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=unique), sha256(raw).hexdigest()


def delta(x, advantage=False):
    extra = EXTRA if advantage else ()
    exact(x, COUNTS + FLOATS + extra)
    need(all(nat(x[k]) for k in COUNTS + extra) and
         all(type(x[k]) in (int, float) and isfinite(x[k]) for k in FLOATS), "invalid differences")
    n = x["changed"]
    need(x["gt_1e_2"] <= x["gt_1e_3"] <= x["gt_1e_6"] <= n <= x["n"], "threshold counts")
    need(0 <= x["max_abs"] <= x["sum_abs"] <= n*x["max_abs"] + 1e-12
         and abs(x["sum_signed"]) <= x["sum_abs"] + 1e-12 and bool(n) == bool(x["max_abs"]),
         "difference magnitudes")
    if advantage:
        q, a = x["affected_questions"], x["affected_episodes"]
        need(q <= 16 and q <= a <= min(n, 4*q) and bool(q) == bool(n)
             and sum(x[k] for k in EXTRA[:3]) <= n, "advantage support")
    else:
        need(n == 0, "matched log-probability drift")


def teachers(rows, expected, allow_cascade):
    exact(rows, ("all", *PARTS))
    for k, r in rows.items():
        need(all(nat(r[j]) for j in TEACHER), "invalid teacher count")
        n, same, seq, hit, miss = (r[j] for j in TEACHER)
        need(n == expected[k] and n <= seq == hit + miss and same <= min(hit, n)
             and n - same <= miss and bool(n) == bool(seq), "alias/board mismatch")
        if not (allow_cascade and k in ("all", "edit_cascade")):
            need(miss == 0, "unexpected different scoring input")
        delta(r["same_input_logp"])
        delta(r["same_input_token_logp"])
        ts = r["same_input_token_logp"]["n"]
        need(hit == r["same_input_logp"]["n"] and hit <= ts and bool(hit) == bool(ts),
             "alias token count mismatch")
        for tag in ("shape_changed", "row_changed", "ordered_batch_inputs_changed"):
            exact(r[tag], ("same_input", "logp_changed", "any_token_changed"))
            need(all(nat(v) and v == 0 for v in r[tag].values()), "matched microbatch drift")
        need(r["same_input_sequences_any_token_changed"] == r["same_input_groups_any_token_changed"] == 0,
             "token drift")
    need(all(rows["all"][k] == sum(rows[t][k] for t in PARTS) for k in TEACHER)
         and rows["all"]["same_input_token_logp"]["n"] ==
         sum(rows[t]["same_input_token_logp"]["n"] for t in PARTS), "teacher partition")


def costs(cost, roots, repaired):
    exact(cost, ("physical", "logical"))
    phys, plans = cost["physical"], cost["logical"]
    exact(plans, ("D", "H", "P", "G"))
    token = ("sequences", "prompt_tokens", "completion_tokens")
    exact(phys, token + ("microbatches",))
    need(all(nat(v) and v for v in phys.values()) and
         phys["microbatches"] <= phys["sequences"] <= 8*phys["microbatches"], "physical batching")
    for tag, c in plans.items():
        exact(c, token + ("boards", "multi_alias_boards"))
        need(all(nat(v) for v in c.values()), "cost type")
        boards, multi = c["boards"], c["multi_alias_boards"]
        need(boards == 64 + (0 if tag == "G" else roots) + (repaired if tag == "P" else 0)
             and multi <= boards and boards + multi <= c["sequences"]
             and bool(multi) == (boards < c["sequences"]), "logical aliases")
    for c in [phys, *plans.values()]:
        need(min(c["prompt_tokens"], c["completion_tokens"]) >= c["sequences"] and
             c["prompt_tokens"] + c["completion_tokens"] <= c["sequences"]*40960, "teacher tokens")
    d, h, p, g = (plans[k] for k in ("D", "H", "P", "G"))
    for name in ("sequences", "completion_tokens", "multi_alias_boards"):
        need(g[name] <= d[name] == h[name] <= p[name], "logical projection mismatch")
    extra = p["multi_alias_boards"] - d["multi_alias_boards"]
    need(extra <= repaired and extra <= d["multi_alias_boards"]-g["multi_alias_boards"] <= roots
         and bool(extra) == (p["sequences"]-d["sequences"] > repaired)
         and (bool(g["multi_alias_boards"]) or not d["multi_alias_boards"]), "extra alias boards")
    need(all(phys[k] <= sum(c[k] for c in plans.values()) for k in token), "deduplication totals")
    return plans


def comparison(pair, c, roots, plans, direct, shadow):
    a, t = pair["advantages"], pair["teacher"]
    need(pair["same_microbatch_indices"] is True and type(pair["same_after_update"]) is bool,
         "paired microbatch metadata")
    joint = pair["noncascade_joint_occurrence_with_changed_sequence_logp"]
    exact(joint, ("both", "factual_only", "edit_only", "neither"))
    need(all(nat(n) and not n for n in joint.values()), "unexpected noncascade change")
    n, nr, na = (a[k]["n"] for k in ("all", "readers", "answerers"))
    need(64 <= na <= 192 and nr >= 16*64 and nr + na == n, "call partition")
    sizes = dict(all=n, readers=nr, answerers=na, posted_cascade=c, posted_non_cascade=roots-c,
                 unposted=nr-roots, all_except_cascades=n-c, posted_non_cascade_or_answerer=roots-c+na)
    exact(a, sizes)
    cascade = a["posted_cascade"]
    for key, row in a.items():
        delta(row, True)
        need(row["n"] == sizes[key], "action count")
        if key in ("all", "readers", "posted_cascade"):
            need(all(row[j] == cascade[j] for j in row if j != "n"), "cascade concentration")
        else:
            need(not row["changed"], "noncascade advantage drift")
    frac = pair["noncascade_fraction_of_abs_delta"]
    need((frac == 0 and type(frac) in (int, float)) if cascade["changed"] else frac is None,
         "noncascade mass")
    if shadow:
        effect = shadow["contrasts"]["S_vs_FCS" if direct else "RD_vs_R0"]
        flips = shadow["counts"]["hard_sign_flips" if direct else "repaired_sign_flips"]
        need(cascade["changed"] == effect["changed"] and cascade["gt_1e_3"] == effect["gt_1em3"]
             and cascade["affected_questions"] == effect["affected_questions"]
             and cascade["affected_episodes"] == effect["affected_rollouts"]
             and cascade["sign_reversals"] == flips and
             all(isclose(cascade[k], effect[k], rel_tol=0, abs_tol=1e-12)
                 for k in ("sum_abs", "sum_signed")), "shadow contrast mismatch")
    path = plans["D" if direct else "P"]
    teachers(t, dict(all=path["boards"], factual=64, edit_non_cascade=roots-c,
                     edit_cascade=c, correction=0 if direct else c), direct)
    allrow, fact = t["all"], t["factual"]
    nt = allrow["same_input_token_logp"]["n"]
    need(allrow["sequences"] == path["sequences"] and fact["sequences"] == plans["G"]["sequences"]
         and fact["same_input_token_logp"]["n"] == plans["G"]["completion_tokens"]
         and path["completion_tokens"] - nt >= allrow["different_input"]
         and bool(path["completion_tokens"]-nt) == bool(allrow["different_input"]), "alias totals")
    if not direct:
        need(t["correction"]["sequences"] == t["edit_cascade"]["sequences"]
             == path["sequences"] - plans["D"]["sequences"] and
             t["correction"]["same_input_token_logp"]["n"] ==
             path["completion_tokens"] - plans["D"]["completion_tokens"], "correction projection")
    return dict(actions=n, readers=nr, answerers=na, cascade=c,
                noncascade=n-c, noncascade_changes=0, posted_noncascade=roots-c,
                matched_sequences=allrow["same_input"], different_sequences=allrow["different_input"],
                matched_tokens=nt, matched_token_changes=0, **{k:v for k,v in cascade.items() if k!="n"})


def verify_report(p, ds, seed, union, shadow):
    need(p["dataset"] == ds and nat(p["seed_index"]) and p["seed_index"] == seed and
         nat(p["step"]) and p["step"] == 1 and p["rollouts"] == 64 and p["backend"] == "trainer_union50"
         and p["stage"] == "completed" and p["violations"] == [] and
         all(p[k] is True for k in ("passed", "same_initial_weights", "same_union",
                                    "same_sampled_calls_and_final_boards")), "paired release gate")
    need(p["definitions"] == dict(F_CS_vs_S="original cone", R0_vs_RD="surviving cascade after re-admission",
                                   plans="D direct, H recursive, P paired, G factual only") and
         p["delta"] == "Right minus left. Exact comparisons of recorded log probabilities and advantages."
         and p["scope"] == "Four committed first updates. Logical likelihoods count every target alias.",
         "changed contrast definitions")
    hard, repaired = p["hard_cascades"], p["after_readmission_cascades"]
    roots = p["cost"]["logical"]["D"]["boards"] - 64
    need(nat(hard) and nat(repaired) and repaired <= hard <= roots and sig(p["union_sha256"])
         and (union is None or union == p["union_sha256"]), "trigger or union mismatch")
    if shadow:
        z = shadow["counts"]
        need((roots, hard, repaired) == (z["roots"], z["hard_cascades"], z["repaired_cascades"])
             and shadow["physical"] == p["cost"]["physical"]["sequences"], "shadow denominator")
    plans = costs(p["cost"], roots, repaired)
    direct = comparison(p["F_CS_vs_S"], hard, roots, plans, True, shadow)
    repair = comparison(p["R0_vs_RD"], repaired, roots, plans, False, shadow)
    need(all(direct[k] == repair[k] for k in ("actions", "readers", "answerers")) and
         p["F_CS_vs_S"]["teacher"]["factual"] == p["R0_vs_RD"]["teacher"]["factual"], "pair alignment")
    return dict(roots=roots, S_minus_F_CS=direct, RD_minus_R0=repair, cost_per_arm=p["cost"])


def references(ds, seed):
    _, caps, runtime, dev = CONFIG[ds]
    coverage, signatures, shadows = {}, set(), []
    for arm in ARMS:
        head = f"{arm}-s{seed}"
        rfile = E/"fit50"/"verified"/ds/(head+".json")
        shfile = E/"audit50"/f"shadow-{ds}-{head}-1.json"
        dfile = E/"audit51"/f"decomp-{ds}-{head}.json"
        status = coverage[arm] = dict(receipt=False, shadow=False, decomp=False)
        if rfile.exists():
            r, rh = read(rfile)
            need((r["run"],r["dataset"],r["backend"],r["caps"],r["runtime"],r["initial"],r["dev"],
                  r["review"],r["rollouts"],r["optimizer_steps"]) ==
                 (head,ds,"trainer_union50",caps,runtime,INITIAL,dev,[],512,64), "receipt mismatch")
            need(sig(r["union_sha256"]), "missing receipt union")
            signatures.add(r["union_sha256"])
            status["receipt"] = True
        if not shfile.exists():
            continue
        s, sh = read(shfile)
        need(s["dataset"] == ds and s["head"] == head and s["runtime"] == runtime and
             s["training_only"] is True and s["script"] == SHADOW and s["step"] == 1 and
             sig(s["source"]) and sig(s["union_sha256"]) and nat(s["physical"]) and s["physical"] > 0,
             "shadow profile mismatch")
        if status["receipt"]:
            need(s["source"] == r["files"][f"results/clean_train/{head}/update_1/summary.json"],
                 "receipt source mismatch")
        if dfile.exists():
            d, _ = read(dfile)
            need(d["head"] == head and d["dataset"] == ds and d["steps"][0]["step"] == 1 and
                 d["steps"][0]["shadow"] == sh and (not status["receipt"] or d["receipt"] == rh)
                 and all(d["steps"][0]["counts"][k] == v for k,v in s["counts"].items()),
                 "decomposition binding mismatch")
            status["decomp"] = True
        signatures.add(s["union_sha256"])
        status["shadow"] = True
        z = s["counts"]
        need(all(nat(v) for v in z.values()) and z["roots"] >= z["hard_cascades"] >= z["repaired_cascades"]
             and z["hard_cascades"] - z["repaired_cascades"] <= z["roots_with_rescue"] <=
             min(z["hard_cascades"], z["saved_original_descendants"], z["roots_with_insertion"])
             and z["roots_with_insertion"] <= min(z["inserted"],z["roots"]), "shadow trigger bounds")
        for k, upper in (("S_vs_FCS",z["hard_cascades"]), ("RD_vs_R0",z["repaired_cascades"]),
                         ("interaction",z["hard_cascades"])):
            x = s["contrasts"][k]
            n,q,t,g = (x[v] for v in ("changed","affected_questions","affected_rollouts","gt_1em3"))
            need(all(nat(v) for v in (n,q,t,g)) and g <= n <= upper and q <= 16 and
                 q <= t <= min(4*q,n) and bool(n) == bool(t) and abs(x["sum_signed"]) <= x["sum_abs"]+1e-12
                 and isfinite(x["sum_abs"]) and bool(n) == bool(x["sum_abs"]), "shadow effect bounds")
        shadows.append({k:s[k] for k in ("physical","counts","contrasts")})
    need(len(signatures) <= 1 and all(x == shadows[0] for x in shadows), "cross-arm first-step mismatch")
    return coverage, next(iter(signatures),None), shadows[0] if shadows else None


def audit(ds="musique", seed=1):
    need(ds in CONFIG and nat(seed) and 1 <= seed <= CONFIG[ds][0], "undeclared seed")
    coverage, union, shadow = references(ds, seed)
    name = E/"audit50"/f"paired-{ds}-s{seed}.json"
    out = dict(dataset=ds,seed=seed,step=1,coverage=coverage,static_shadow=shadow,
               receipts_present_for_all=all(x["receipt"] for x in coverage.values()),
               shadow_comparison_available=sum(x["shadow"] for x in coverage.values()) >= 2,
               status="waiting_for_four_arm_report",
               scope="Anonymous training summaries only. No raw replay, downstream evaluation or full-run audit.")
    if not name.exists():
        return out
    p, h = read(name)
    if ds == "wiki":
        need(h == WIKI[seed-1], "historical reference changed")
    out["paired"] = verify_report(p, ds, seed, union, shadow)
    out["report_sha256"] = h
    out["status"] = ("first_update_checked" if shadow and any(
        x["receipt"] and x["shadow"] for x in coverage.values()) else "waiting_for_bound_reference")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=CONFIG, default="musique")
    parser.add_argument("seed", nargs="?", type=int, default=1)
    args = parser.parse_args()
    try:
        result = audit(args.dataset, args.seed)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "first_update_checked" else 2
    except (KeyError, ValueError, IndexError, TypeError, OSError, OverflowError) as exc:
        print(json.dumps(dict(status="failed", reason=type(exc).__name__)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
