"""MuSiQue first update of four arms at each of five seeds. No raw records.

Run python -B audit78/paired78.py. Require all five pinned paired reports.
Recompute exposure and paired contrasts directly, then reconcile with audit74
and the linked first-step R0 summaries. Never add replicated shadow copies.
These are recorded advantages before optimizer weighting, not EM, gradients
or a comparison of one-hop versus full recursion.
"""
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
CHECKER = "05b57b033b6ea841ace3f32c4ec1aae8f0a349d315fd596b0c9f83409868c77d"
PAIRED = (
    "43ddc7d518a06e8f03e0911ebcd5e5f1e41c9e011c920244919f5c643a3e5a78",
    "8c3be4271fa7742e56784e9b696fa1fe713c7dc1281123ce6b0bdf4960acf6e6",
    "a55f1dc8a47b987ecb8e7f991467e681582b585b35d8c64b617b03da9ebc4579",
    "0933569fc57e7875f530fe6ce418771097c4814c38a59233c7b14cf949985668",
    "7d1782e9718b2414e86fb97ea7c517891e93efd2755fdf46bdff656f8cd3bb6c",
)
SHADOW = (
    "3e7586d497d5577a26b968c30ab73c4f75d5d22a0730d3883712a6a41164414f",
    "cf48e5667da181bf78119fccc7accc8bee5a33aa19370a146ba9e55a570a5475",
    "34dafbe235bd55731f87b2dc455fd91511f4b3e9d4bd11cf508a3e9051313059",
    "3667c411eaefdb50474846776e22b8982c58d17186bcb0bb604c65eea77ef2a3",
    "6d974ab725b4d00713d84312adbfec387b781778f92a10b8a85f645776cf6ec8",
)
X, Y = "S_vs_FCS", "RD_vs_R0"
EPS = 1e-11
SEEDS = range(1, 6)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, pin):
    raw = path.read_bytes()
    need(path.resolve() == path and sha256(raw).hexdigest() == pin, "unrecognized evidence")
    return raw


def audit74():
    path = ROOT/"audit74/paired74.py"
    checker = ModuleType("paired74")
    checker.__file__ = str(path)
    exec(compile(pinned(path, CHECKER), str(path), "exec"), vars(checker))
    return checker.verify(5, pin5=PAIRED[-1])


def totals(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def layout(cost, different, missed_targets):
    """Necessary constraints on a deduplicated union, not a token-level replay."""
    u, plans = cost["physical"], cost["logical"]
    seq, batches = u["sequences"], u["microbatches"]
    tokens = u["prompt_tokens"] + u["completion_tokens"]
    # At most floor((8B-N)/7) batches can be singletons. Only singletons
    # can exceed 3584 nonpadding positions under the locked packing rule.
    need(batches <= seq <= 8*batches and 2*seq <= tokens <=
         batches*3584 + (8*batches-seq)//7*(40960-3584), "packing capacity")
    d, h, p, g = (plans[k] for k in "DHPG")
    # G projects into all three plans. Only unmatched H positions can add
    # to D. P may add non-factual requests, counted with multiplicity here.
    for k, extra in (("sequences", different), ("completion_tokens", missed_targets)):
        need(d[k] == h[k] and u[k] <= d[k] + extra + p[k] - g[k], "union projection")
    need(u["prompt_tokens"] <= sum(x["prompt_tokens"] for x in (d,h,p))-2*g["prompt_tokens"],
         "union factual projection")
    return dict(u)


def contrast(pair, plan, roots, cascade, repair):
    need(pair["same_microbatch_indices"] is True, "different microbatch indices")
    a, t = pair["advantages"], pair["teacher"]
    # Rebuild disjoint denominators, ignoring all precomputed summaries.
    others = ("posted_non_cascade", "unposted", "answerers")
    n = sum(a[k]["n"] for k in others)
    d = a["posted_cascade"]
    need(d["n"] == cascade and a["posted_non_cascade"]["n"] == roots-cascade and
         n + cascade == a["all"]["n"] and n == a["all_except_cascades"]["n"], "action partition")
    need(all(a[k]["changed"] == a[k]["sum_abs"] == a[k]["sum_signed"] == 0
             for k in (*others, "all_except_cascades")), "noncascade drift")
    need(all(v == a["all"][k] == a["readers"][k] for k,v in d.items() if k != "n"),
         "cascade residual")
    groups = [t[k] for k in ("factual", "edit_non_cascade", "edit_cascade", "correction")]
    need([z["board_groups"] for z in groups] == [64, roots-cascade, cascade, cascade if repair else 0],
         "logical board partition")
    for z in (*groups, t["all"]):
        need(z["same_input"] + z["different_input"] == z["sequences"] and
             z["same_input_logp"]["n"] == z["same_input"], "alias partition")
        for key in ("shape_changed", "row_changed", "ordered_batch_inputs_changed"):
            need(not any(z[key].values()), "physical layout drift")
        for key in ("same_input_token_logp", "same_input_logp"):
            need(z[key]["changed"] == z[key]["max_abs"] == z[key]["sum_abs"] == 0, "teacher drift")
    match = sum(z["same_input"] for z in groups)
    miss = sum(z["different_input"] for z in groups)
    tokens = sum(z["same_input_token_logp"]["n"] for z in groups)
    unmatched = plan["completion_tokens"]-tokens
    need(match + miss == plan["sequences"] and miss == (0 if repair else groups[2]["different_input"])
         and unmatched >= miss and bool(miss) == bool(unmatched), "unmatched alias projection")
    return dict(cascades=cascade, other_actions=n, other_changes=sum(a[k]["changed"] for k in others),
                same_input=match, different_input=miss, matched_tokens=tokens,
                unmatched_target_tokens=unmatched, same_after_update=pair["same_after_update"],
                **{k:v for k,v in d.items() if k != "n"})


def one(seed, doc, shadow):
    need((doc["dataset"], doc["seed_index"], doc["step"], doc["rollouts"], doc["backend"]) ==
         ("musique", seed, 1, 64, "trainer_union50") and doc["passed"] is True and not doc["violations"]
         and all(doc[k] is True for k in ("same_initial_weights", "same_sampled_calls_and_final_boards",
                                         "same_union")), "incomplete paired report")
    u, cost = doc["union_sha256"], doc["cost"]
    plans = cost["logical"]
    roots = plans["D"]["boards"] - 64
    x, y = doc["F_CS_vs_S"], doc["R0_vs_RD"]
    a = x["advantages"]
    need(all(v["n"] == y["advantages"][k]["n"] for k,v in a.items()
             if k in ("readers", "answerers", "all", "unposted")), "unpaired action denominators")
    inventory = dict(actions=a["all"]["n"], roots=roots, readers=a["readers"]["n"],
                     unposted=a["unposted"]["n"], answerers=a["answerers"]["n"])
    hard, rd = doc["hard_cascades"], doc["after_readmission_cascades"]
    need(0 <= rd <= hard <= roots, "nested cascades")
    dx = contrast(x, plans["D"], roots, hard, False)
    dy = contrast(y, plans["P"], roots, rd, True)
    physical = layout(cost, dx["different_input"], dx["unmatched_target_tokens"])
    need(shadow["union_sha256"] == u and shadow["physical"] == physical["sequences"] and
         shadow["head"] == f"R0-s{seed}" and shadow["step"] == 1, "wrong shadow")
    joint = shadow["contrasts"]["interaction"]
    need(isclose(dy["sum_signed"]-dx["sum_signed"], joint["sum_signed"], abs_tol=EPS, rel_tol=0),
         "interaction mass")
    return dict(seed=seed, union_sha256=u, inventory=inventory, physical_per_arm=physical,
                logical=plans, contrasts={X:dx, Y:dy}, interaction=joint)


def sensitivity(rows):
    """Certify as many global leading events as possible from per-seed maxima.

    A seed's absolute and signed mass fix its total positive and negative
    magnitudes. If only one side can hold its peak, that peak's sign is known.
    Bound every residual event in that seed by its larger residual sign mass.
    Stop before the first ambiguous sign or unprovable global rank.
    """
    signed = fsum(r["sum_signed"] for r in rows)
    mass = fsum(r["sum_abs"] for r in rows)
    order = sorted(enumerate(rows, 1), key=lambda t:t[1]["max_abs"], reverse=True)
    curve, residual, removed, removed_abs = [], 0., 0., 0.
    for j,(i,r) in enumerate(order):
        peak = r["max_abs"]
        runner = order[j+1][1]["max_abs"] if j+1 < len(order) else 0.
        pos, neg = ((r["sum_abs"]+s*r["sum_signed"])/2 for s in (1,-1))
        need(max(pos,neg)+EPS >= peak and min(pos,neg)>=-EPS, "impossible sign masses")
        if min(pos,neg)+EPS >= peak:
            break
        residual = max(residual, max(pos,neg)-peak, min(pos,neg))
        if max(residual,runner)+EPS >= peak:
            break
        value = peak if pos > neg else -peak
        removed += value
        removed_abs += peak
        curve.append(dict(rank=j+1, seed=i, signed_peak=value, cumulative_abs_share=removed_abs/mass,
                          remaining_signed=signed-removed))
    return dict(full_signed=signed, full_abs=mass, certified_removal_prefix=curve,
                leave_one_seed_signed=[signed-r["sum_signed"] for r in rows])


def verify():
    base = ROOT/"evidence/audit50"
    docs = [json.loads(pinned(base/f"paired-musique-s{i}.json", PAIRED[i-1])) for i in SEEDS]
    shadows = [json.loads(pinned(base/f"shadow-musique-R0-s{i}-1.json", SHADOW[i-1])) for i in SEEDS]
    rows = [one(i, docs[i-1], shadows[i-1]) for i in SEEDS]
    need(len({r["union_sha256"] for r in rows}) == 5, "duplicate union across seeds")
    ref = audit74()
    for i, r in enumerate(rows, 1):
        prev = ref["by_seed"][str(i)]
        need(prev["pinned"] and prev["sha256"] == PAIRED[i-1] and
             prev["inventory"] == r["inventory"], "inventory cross-check")
        for label in (X,Y):
            expected = {**prev[label], **prev[label]["teacher"]}
            need(all(expected[k] == v for k,v in r["contrasts"][label].items()), "contrast cross-check")
        need(all(prev["interaction"][k] == v for k,v in r["interaction"].items()), "joint cross-check")
    pooled = ref["pooled"]
    need(pooled["inventory"] == totals([r["inventory"] for r in rows]), "inventory totals")
    physical = totals([r["physical_per_arm"] for r in rows])
    pooled.update(physical_per_arm=physical,
                  physical_four_arm_charges={k:4*v for k,v in physical.items()},
                  logical={k:totals([r["logical"][k] for r in rows]) for k in "DHPG"})
    for label in (X,Y):
        summary = pooled["contrasts"][label]
        z = [r["contrasts"][label] for r in rows]
        summary["sensitivity"] = sensitivity(z)
        need(summary["sum_signed"] == summary["sensitivity"]["full_signed"] and
             summary["sum_abs"] == summary["sensitivity"]["full_abs"], "signed totals")
        summary["equal_seed_changed_per_cascade"] = fsum(t["changed"]/t["cascades"] for t in z)/5
        summary["pooled_changed_per_cascade"] = summary["changed"]/summary["cascades"]
        summary["per_all_actions"] = summary["changed"]/pooled["inventory"]["actions"]
    return dict(status="checked", by_seed={str(r["seed"]):r for r in rows}, pooled=pooled,
                scope=[
                    "First update only. Same initialization, sampled actions, boards and scoring union within seed.",
                    "Each seed uses the same 16 train questions, four rollouts each. Matched actions counted once.",
                    "Physical charges per arm before padding. Logical D/H/P/G alias positions overlap. G is a projection.",
                    "Matched layout, sequence and token log-probability drift and noncascade changes all zero.",
                    "X=S minus F-CS. Y=RD minus R0. P scores both alternatives. Matching teacher inputs need not imply equal advantages.",
                    "Peaks describe sensitivity only. No root identities, QA, training completion or significance inference."])


def cli():
    try:
        out = verify()
    except FileNotFoundError:
        print(json.dumps(dict(status="incomplete")))
        return 2
    except (ValueError, TypeError, IndexError, KeyError, ArithmeticError, OSError):
        print(json.dumps(dict(status="failed")))
        return 1
    print(json.dumps(out, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
