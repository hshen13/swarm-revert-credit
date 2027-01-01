"""Local check of anonymous MuSiQue seed-1 depth summaries, without raw replay.

Default needs the four-arm depth file. --prior-only checks the frozen three-arm
reference without representing it as a four-arm result. Exit 2 = incomplete.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

J = Path(__file__).resolve().parents[1]
E = J / "evidence"
sys.path[:0] = [str(J / "audit62"), str(J / "audit63")]
import check as runs62
import validate as signal62
import paired_local as pair63
import timing63

HEADS = ["R0-s1", "RD-s1", "F-CS-s1", "S-s1"]
STATES = ("none", "next_only", "deep")
MODES = ("hard", "rd")
OLD = "dd8a43ad39ddd1fac190a40bd995b6c98225923790bbc7e28db4844a8b4ee5d9"
SCRIPT = "60dfdd24c6aa389ce59034e7a73a24565bc12580495f40c2877548432302c955"
SIGNAL = "3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f"
PAIR = "43ddc7d518a06e8f03e0911ebcd5e5f1e41c9e011c920244919f5c643a3e5a78"
METRICS = set("""roots no_loss cascade next_only deep later_original_available lost next_lost
later_lost one_inserted full_inserted changed_insertions board_changed exact visible_only
missing matched visible_changed gate_changed one_gate_off full_gate_off both_gates_off
changed gt_1em3 sign_flip positive negative exact_changed""".split())


def need(test, message):
    if not test:
        raise ValueError(message)


def load(path):
    return pair63.read(path)[0]


def digest(path):
    return sha256(runs62._raw(path)).hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def natural(*values):
    need(all(type(v) is int and v >= 0 for v in values), "noninteger or negative count")


def bounds(value, parts):
    need(max(parts) <= value <= min(128, sum(parts)), "invalid question union")


def sample(roots, q, eps, n):
    natural(roots, q, eps)
    need(bool(roots) == bool(q) and q <= 128 and q <= eps <= min(4*n*q, roots), "incidence")


def metric(row, mode, part, n):
    z, q = row["counts"], row["questions"]
    need(set(z) == set(q) == METRICS, "metric fields")
    natural(*z.values(), *q.values())
    r = z["roots"]
    sample(r, q["roots"], row["rollouts"], n)
    need(all(bool(v) == bool(q[k]) and q[k] <= min(v, q["roots"]) for k,v in z.items()), "question counts")
    need(z["no_loss"] + z["cascade"] == r and z["next_only"] + z["deep"] == z["cascade"]
         and z["lost"] == z["next_lost"] + z["later_lost"] and z["next_lost"] >= z["cascade"]
         and z["changed_insertions"] <= z["deep"] == z["board_changed"] <= z["later_lost"]
         and z["deep"] <= z["later_original_available"] <= r and
         q["deep"] == q["later_lost"] == q["board_changed"] <= q["later_original_available"]
         and q["lost"] == q["next_lost"] == q["cascade"], "depth decomposition")
    if part != "all":
        need(z["no_loss" if part == "none" else part] == r, "wrong stratum")
    if mode == "hard":
        need(z["one_inserted"] == z["full_inserted"] == z["changed_insertions"] == 0, "hard insertion")
    need(z["exact"] + z["visible_only"] == z["matched"] == r - z["missing"]
         and z["changed"] == z["positive"] + z["negative"] <= z["matched"]
         and z["changed"] + z["missing"] <= z["visible_changed"] <= z["deep"]
         and max(z["sign_flip"], z["gt_1em3"], z["exact_changed"]) <= z["changed"]
         and z["exact_changed"] <= z["exact"] and z["changed"]-z["exact_changed"] <= z["visible_only"]
         and z["visible_only"] + z["missing"] <= z["deep"], "matching or change count")
    a, b, both = (z[k] for k in ("one_gate_off", "full_gate_off", "both_gates_off"))
    need(both <= min(a,b) and a+b-both <= r and a+b-2*both <= z["gate_changed"]
         <= min(z["visible_changed"], r-both) and z["changed"] <= r-both, "gate accounting")


def section(s, n):
    natural(*(s[k] for k in ("questions","training_rollouts","runs","roots","either_deep_questions","both_deep_questions")))
    need((s["questions"], s["training_rollouts"], s["runs"]) == (128, 512*n, n), "training denominators")
    mat = s["hard_to_rd"]
    need(set(mat) == {a+"__"+b for a in STATES for b in STATES}, "transition keys")
    for key, cell in mat.items():
        sample(cell["roots"],cell["questions"],cell["rollouts"],n)
        a,b = key.split("__")
        need(STATES.index(a) >= STATES.index(b) or not cell["roots"], "repair added depth")
    for mode in MODES:
        m = s[mode]
        need(set(m) == {"all",*STATES} and m["all"]["counts"]["roots"] == s["roots"], "strata")
        for part,row in m.items():
            metric(row,mode,part,n)
            if part == "all":
                continue
            cells = [mat[part+"__"+k if mode=="hard" else k+"__"+part] for k in STATES]
            need(sum(v["roots"] for v in cells) == row["counts"]["roots"], "transition marginal")
            bounds(row["questions"]["roots"], [v["questions"] for v in cells])
            need(max(v["rollouts"] for v in cells) <= row["rollouts"] <= sum(v["rollouts"] for v in cells),
                 "rollout union")
        for k in METRICS:
            need(m["all"]["counts"][k] == sum(m[g]["counts"][k] for g in STATES), "nonpartition")
            bounds(m["all"]["questions"][k], [m[g]["questions"][k] for g in STATES])
    h,d = s["hard"],s["rd"]
    need(s["either_deep_questions"] == h["deep"]["questions"]["roots"] and
         s["both_deep_questions"] == d["deep"]["questions"]["roots"], "deep questions")
    for k in ("roots","later_original_available"):
        for field in ("counts","questions"):
            need(h["all"][field][k] == d["all"][field][k], "different risk population")
    need(h["all"]["rollouts"] == d["all"]["rollouts"] and all(
         h["all"]["counts"][k] >= d["all"]["counts"][k] for k in ("next_lost","later_lost")), "loss subsets")


def pooled(s, parts):
    section(s,len(parts))
    for mode in MODES:
        for part in ("all", *STATES):
            rows = [x[mode][part] for x in parts]
            target = s[mode][part]
            need(target["rollouts"] == sum(z["rollouts"] for z in rows), "pool rollout sum")
            for k in METRICS:
                need(target["counts"][k] == sum(z["counts"][k] for z in rows), "pool metric sum")
                bounds(target["questions"][k], [z["questions"][k] for z in rows])
    for k,total in s["hard_to_rd"].items():
        cells = [z["hard_to_rd"][k] for z in parts]
        need(all(total[v] == sum(c[v] for c in cells) for v in ("roots","rollouts")), "pool transitions")
        bounds(total["questions"], [c["questions"] for c in cells])


def cross(head, run, profile, union, timing, missing):
    section(run["summary"], 1)
    s = run["summary"]
    expected = signal62.validate(head,profile)
    z = profile["structural"]
    h, d = (s[k]["all"]["counts"] for k in MODES)
    need(run["receipt"] == profile["pins"]["receipt"] and
         run["signal"] == digest(E/f"audit62/signal-musique-{head}.json"), "source bindings")
    need(s["roots"] == z["roots"] and h["cascade"] == z["hard_cascades"] and
         d["cascade"] == profile["static_credit"]["repaired_cascades"] and
         h["lost"] == z["hard_lost"] == d["lost"] + z["saved_original_descendants"] and
         h["later_lost"]-d["later_lost"] == z["saved_beyond_next"] and d["full_inserted"] == z["inserted"]
         and h["deep"] == expected["deep"]["counts"]["roots"]
         and s["either_deep_questions"] == expected["deep"]["questions"]["roots"], "rescue or signal totals")
    route = E/f"audit61/rescue-musique-{head}.json"
    record = load(route)
    steps = run["steps"]
    need(len(steps) == 8 and all(sum(x[k+"_deep"] for x in steps) == s[k]["deep"]["counts"]["roots"]
                               for k in MODES) and sum(x["roots"] for x in steps) == s["roots"], "step totals")
    for i, (row, ref) in enumerate(zip(steps,record["steps"],strict=True),1):
        natural(*row.values())
        b = Counter(ref["counts"])
        need(row["step"] == i and row["roots"] == b["roots"] and row["hard_deep"] == b["deep"]
             and 0 <= row["hard_deep"]-row["rd_deep"] <= b["saved_beyond_next"], "depth steps")
    cost = "2-s1" if head in HEADS[:2] else head
    path = E/f"audit62/cost-musique-{cost}.json"
    if path.exists():
        doc = load(path)
        need(doc["runtime"] == runs62.RUNTIME and doc["script"] == digest(J/"audit62/run_cost.py"), "cost source")
        item = doc["runs"][head]
        t = item["totals"]
        need(item["receipt"] == run["receipt"] and item["first_union"] == union and
             (t["steps"], t["optimizer_steps"], t["policy_trajectories"]) == (8,64,512)
             and t["alias_sequences"] == profile["teacher_sequences"] and t["posts"] == s["roots"]
             and t["union_plan_corrections"] == d["cascade"] and
             t["zero_gradient_steps"] == len(item["zero_steps"]), "cost binding")
    else:
        missing.append(path.name)
    path = E/f"audit63/timing-musique-{head}.json"
    if path.exists():
        doc = load(path)
        need(doc["script"] == digest(J/"audit63/timing63.py") and doc["rescue"] == digest(route)
             and set(doc["heads"]) == {head}, "timing source")
        stats = runs62._counts(doc["heads"][head])
        timing63.verify(stats,record["baseline"])
        need(sum(n for k,n in stats.items() if k.startswith("delay_")) == stats["too_late"]
             and stats["direct"]+stats["indirect"] == z["saved_original_descendants"], "timing totals")
        timing.update(stats)
    else:
        missing.append(path.name)


def file(heads):
    return E/"audit63"/("depth-musique-"+"+".join(heads)+".json")


def short(s):
    out = dict(roots=s["roots"],at_risk=s["hard"]["all"]["counts"]["later_original_available"])
    for k in MODES:
        m = s[k]["deep"]["counts"]
        q = s[k]["deep"]["questions"]["roots"]
        out[k] = dict(deep=m["roots"],questions=q,later_lost=m["later_lost"],
                      matched=m["matched"],visible_only=m["visible_only"],missing=m["missing"],
                      observed_changes=m["changed"],gate_changed=m["gate_changed"],both_off=m["both_gates_off"],
                      change_bounds=[m["changed"],min(m["changed"]+m["missing"],m["roots"]-m["both_gates_off"])])
    return out


def verify(prior_only=False):
    need(__debug__, "assertions required by timing63")
    prior, pin = pair63.read(file(HEADS[:3]))
    need(pin == OLD and prior["heads"] == HEADS[:3] and set(prior["runs"]) == set(HEADS[:3]), "prior digest")
    heads = HEADS[:3] if prior_only else HEADS
    doc, release = (prior, pin) if prior_only else pair63.read(file(heads))
    need(doc["dataset"] == "musique" and doc["training_only"] is True and doc["runtime"] == runs62.RUNTIME
         and doc["script"] == SCRIPT == digest(J/"audit63/depth63.py")
         and doc["signal_script"] == SIGNAL == digest(J/"audit62/credit_signal.py")
         and doc["heads"] == heads and set(doc["runs"]) == set(heads), "depth provenance")
    invariant = lambda d: {k:v for k,v in d.items() if k not in ("heads","runs","pooled")}
    need(canon(invariant(prior)) == canon(invariant(doc)) and all(
        canon(prior["runs"][h]) == canon(doc["runs"][h]) for h in HEADS[:3]), "prior run or protocol changed")
    paired = pair63.audit()
    need(paired["status"] == "first_update_checked" and paired["report_sha256"] == PAIR, "first update")
    main = runs62.check(heads)
    first = doc["runs"][heads[0]]["steps"][0]
    need(first["roots"] == paired["static_shadow"]["counts"]["roots"], "initial roots")
    timing, missing = Counter(), []
    for head in heads:
        run = doc["runs"][head]
        need(first == run["steps"][0], "first-step mismatch")
        cross(head,run,main["runs"][head],main["first_update"]["1"]["union_sha256"],timing,missing)
    summaries = [doc["runs"][h]["summary"] for h in heads]
    pooled(prior["pooled"],summaries[:3])
    if not prior_only:
        # Distinct question sets are absent. Verify union bounds against the
        # frozen three-arm union as well as the individual arms.
        pooled(doc["pooled"],summaries)
        old, new, extra = prior["pooled"], doc["pooled"], summaries[-1]
        for mode in MODES:
            for part in ("all",*STATES):
                a,b,c = (s[mode][part]["questions"] for s in (old,new,extra))
                for key in METRICS:
                    bounds(b[key], [a[key],c[key]])
        for k,t in new["hard_to_rd"].items():
            bounds(t["questions"], [z["hard_to_rd"][k]["questions"] for z in (old,extra)])
    return dict(status="incomplete" if missing else "prior_only" if prior_only else "four_arms_checked",
                missing=missing,sha256=release,unchanged_prior_runs=None if prior_only else 3,
                scope="Fixed proposals in training. Repeated root exposures, 128 distinct questions. "
                      "Only bounds on cross-arm question unions. No credit imputation for missing views.",
                runs={h:short(s) for h,s in zip(heads,summaries)},pooled=short(doc["pooled"]),
                timing=None if missing else dict(timing))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-only",action="store_true")
    try:
        result = verify(p.parse_args().prior_only)
    except FileNotFoundError as exc:
        print(json.dumps(dict(status="incomplete",missing=Path(exc.filename).name)))
        return 2
    print(json.dumps(result,allow_nan=False,separators=(",",":")))
    return 2 if result["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(cli())
