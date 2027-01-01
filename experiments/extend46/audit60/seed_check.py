"""Read-only 2Wiki fit50 verification. python -B audit60/seed_check.py [--seeds 12]

Only accepted training summaries. No evaluation, raw trajectories, checkpoints
or private sources. stdout only. No report.py main, historical recount, model,
pilot, or export checks. Never estimate pooled distinct questions by addition.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import math
from pathlib import Path
import sys

J = Path(__file__).resolve().parents[1]
E = J / "evidence"
ARMS = ("F-CS", "S", "R0", "RD")
ALL = (*ARMS, "F-GS", "F-GP")
RT = "b361c9490f57fdf45a899602b0b9823a327dd6d61cfddcca7e857a7a012681d6"
INITIAL = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
DEV = "e2b35d83ba20d4d061ea6bb46e4f4e59c56b4a38019a6ceabaf7e2e17ac006dd"
POLICY = "097a6fd76773adc496551c55c8fff7b273bee930053dc1d9b1a45e78959fb717"
VERIFIER = "de01b5bf37744743818f2f0a475b13e3372d3417ed3d9c55ae921cc4bafcdc35"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON key")
    return dict(items)


def read(p):
    return json.loads(p.read_bytes(), object_pairs_hook=unique)


def inputs(seeds):
    for s in seeds:
        for stage, keys in [(50, ["paired"]), (53, ["availability", "timing", "coverage"]),
                            (54, ["groups", "outcome", "gates"])]:
            for k in keys:
                yield E / f"audit{stage}/{k}-wiki-s{s}.json"
        for pair in ("direct", "readmit"):
            yield E / f"audit55/surface-wiki-s{s}-{pair}.json"
        for a in ALL:
            run = f"{a}-s{s}"
            yield E / f"fit50/verified/wiki/{run}.json"
            if a in ARMS:
                yield E / f"audit51/decomp-wiki-{run}.json"
                for n in range(1, 9):
                    yield E / f"audit50/shadow-wiki-{run}-{n}.json"


def helper(folder, filename, pin):
    """Import only pinned definitions. Entry points of old scripts are never run."""
    path = J / folder / filename
    if sha(path) != pin:
        raise ValueError("changed checker " + folder + "/" + filename)
    before = sys.path.copy()
    try:
        sys.path.insert(0, str(path.parent))
        spec = spec_from_file_location("_offline60_" + folder, path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = before


def check_seed(s, depth, helpers):
    summary, gates, surface = helpers
    suffix = f"wiki-s{s}.json"
    av = E / "audit53" / ("availability-" + suffix)
    clock = E / "audit53" / ("timing-" + suffix)
    gfile = E / "audit54" / ("groups-" + suffix)
    a, t, g = map(read, (av, clock, gfile))
    x = read(E / "audit54" / ("outcome-" + suffix))
    gate = read(E / "audit54" / ("gates-" + suffix))
    pair = read(E / "audit50" / ("paired-" + suffix))
    assert a["seed"] == g["seed"] == pair["seed_index"] == int(s)
    assert a["dataset"] == g["dataset"] == pair["dataset"] == "wiki"
    assert a["runtime"] == g["runtime"] == RT and a["verifier"] == g["verifier"] == VERIFIER
    assert a["script"] == sha(J/"audit53/availability.py") and t["availability"] == sha(av)
    assert t["script"] == sha(J/"audit53/timing.py") and g["script"] == sha(J/"audit54/groups.py")
    assert a["cost"] == g["cost"] == sha(J/"audit50/cost.py") and g["policy_step"] == POLICY
    assert g["same_tasks_and_replicates"] and set(g["arms"]) == set(x["arms"]) == set(ALL)
    assert set(a["runs"]) == set(t["heads"]) == {f"{arm}-s{s}" for arm in ARMS}
    assert pair["backend"] == "trainer_union50" and pair["stage"] == "completed" and not pair["violations"]
    assert pair["step"] == 1 and pair["rollouts"] == 64 and all(pair[k] is True for k in
            ("passed", "same_union", "same_initial_weights", "same_sampled_calls_and_final_boards"))
    aligned = g["step_one"]
    assert all(aligned[k] for k in ("same_sampled_actions", "same_answers_credit", "same_boards", "same_factual"))
    report = dict(availability=sha(av), arms={})
    results, initial = {}, []
    for arm in ALL:
        name = f"{arm}-s{s}"
        file = E / f"fit50/verified/wiki/{name}.json"
        receipt = read(file)
        info = g["arms"][arm]
        b, c = info["cost"], Counter(info["counts"])
        assert receipt["run"] == name and receipt["dataset"] == "wiki" and not receipt["review"]
        assert receipt["runtime"] == RT and receipt["initial"] == INITIAL and receipt["dev"] == DEV
        assert receipt["caps"] == [32, 16] and receipt["backend"] == "trainer_union50"
        assert receipt["union_sha256"] == aligned["same_union"] == pair["union_sha256"]
        assert sha(file) == info["receipt"]
        assert b["questions"] == c["questions"] == 128 and b["optimizer_steps"] == receipt["optimizer_steps"] == 64
        assert b["policy_trajectories"] == receipt["rollouts"] == 512 and b["steps"] == len(info["steps"]) == 8
        assert b["policy_calls"] == b["reader_calls"] + b["answerer_calls"]
        assert b["reader_calls"] == c["posted"] + c["unposted"] and b["answerer_calls"] == c["answerer"]
        assert b["posts"] == c["posted"] and b["zero_gradient_steps"] == len(info["zero_gradient_steps"])
        assert math.isclose(b["elapsed_this_attempt"], receipt["elapsed"], abs_tol=.001)
        assert b["teacher_input"] + b["teacher_target"] + b["teacher_padding"] == b["teacher_padded_positions"]
        assert all(math.isfinite(v) and v >= 0 for v in b.values())
        agg = Counter()
        for n, step in enumerate(info["steps"], 1):
            assert step["step"] == n and step["summary"] == receipt["files"][f"results/clean_train/{name}/update_{n}/summary.json"]
            assert step["counts"]["questions"] == 16
            agg.update(step["counts"])
        assert agg == c and (arm == "F-GS" or not c["unposted_nonzero"])
        obs = x["arms"][arm]
        score = Counter(obs["binary"]) + Counter(obs["other"])
        assert score["rollouts"] == 512 and score["answerer_calls"] == c["answerer"]
        assert score["final_zero_advantage"] + c["answerer_nonzero"] == 512
        assert score["credited"] + score["correct_missing_exact_value"] == score["em"]
        if arm not in ARMS:
            continue
        record = a["runs"][name]
        assert record["budget"] == b and record["receipt"] == info["receipt"]
        counts, timing = Counter(record["totals"]), Counter(t["heads"][name])
        dec = read(E / f"audit51/decomp-wiki-{name}.json")
        assert sum((Counter(z["counts"]) for z in dec["steps"]), Counter()) == Counter(dec["totals"])
        assert sum((Counter(z["counts"]) for z in record["steps"]), Counter()) == counts
        initial.append(record["steps"][0]["counts"])
        tally, physical = Counter(), 0
        for n, (step, part) in enumerate(zip(record["steps"], info["steps"], strict=True), 1):
            assert step["step"] == n and step["summary"] == part["summary"]
            sh = read(E / f"audit50/shadow-wiki-{name}-{n}.json")
            physical += sh["physical"]
            u = sh["contrasts"]
            tally.update(hard=u["S_vs_FCS"]["changed"], repaired=u["RD_vs_R0"]["changed"],
                         interaction=u["interaction"]["changed"], over_001=u["interaction"]["gt_1em3"],
                         interaction_questions=u["interaction"]["affected_questions"])
        assert physical == b["alias_sequences"] and counts["roots"] == b["posts"]
        d = Counter(dec["totals"])
        assert counts["hard_cascades"] == d["hard_cascades"] == timing["cascades"]
        assert counts["hard_lost"] == timing["descendants"]
        assert counts["descendants_with_insertion"] == timing["joint_lost"]
        assert timing["rescued"] == d["saved_original_descendants"] == counts["saved_direct"] + counts["saved_indirect"]
        assert b["union_plan_corrections"] == d["repaired_cascades"]
        assert tally["interaction"] == d["positive"] + d["negative"]
        assert timing["joint_lost"] == sum(timing[k] for k in ("too_late","too_early","mixed_time","self","direct","no_match"))
        report["arms"][arm] = dict(budget=b, availability=dict(counts), timing=dict(timing), signals=dict(tally))
        results[arm] = dict(budget=b, training_em=score["em"], posted_nonzero=c["posted_nonzero"],
                            roots=counts["roots"], hard_cascades=counts["hard_cascades"],
                            rescued=timing["rescued"], deep=depth[name]["deep"], further=depth[name]["further"],
                            no_alias_cascades=gate["arms"][arm]["no_alias"]["cascades"], **tally)
    assert all(z == initial[0] for z in initial)
    # Reconstruct report fields in memory. Old summary helpers only read their inputs.
    old_file = J / "audit53" / ("report-" + suffix)
    if old_file.is_file():
        prior = read(old_file)
        assert prior["timing"] == sha(clock) and prior["availability"] == sha(av)
        assert prior["paired"] == sha(E / "audit50" / ("paired-" + suffix))
        assert all(prior["arms"][arm][k] == v for arm, record in report["arms"].items() for k,v in record.items())
    summary.read = gates.read = lambda path: report if path == old_file else read(path)
    summary.main("wiki", int(s))
    gates.main("wiki", s)
    for pair_name in ("direct", "readmit"):
        f = E / f"audit55/surface-wiki-s{s}-{pair_name}.json"
        assert read(f)["pair"] == pair_name
        surface.check_record(f)
    return results


def verify(seeds):
    if not __debug__:
        raise RuntimeError("normal Python with assertions required")
    if seeds not in ("12", "123"):
        raise ValueError("unsupported seed list")
    groups = [seeds]
    if seeds == "123" and not (E/"audit58/depth-wiki-s123.json").exists():
        groups = ["12", "3"]
    files = list(inputs(seeds)) + [E/f"audit58/depth-wiki-s{k}.json" for k in groups]
    missing = [p.relative_to(E).as_posix() for p in files if not p.is_file()]
    if missing:
        return dict(verified=False, seeds=seeds, missing=missing)
    pins = {p: sha(p) for p in files}
    helpers = (
        helper("audit53", "verify_summary.py", "d7a6d1a0546a26c0e126720fa63f4cf8d4b0600b2f7c192a943271033efc02c8"),
        helper("audit54", "check_gates.py", "11892d771d7f98aa3fcb222d93431e66af982df1f1978c5eb33af9463bed5152"),
        helper("audit55", "check.py", "8a9788e2cc5ccffc1f4ee4d55b212d46e385cb6cbde80ee0b18075bdd1404405"))
    checker = helper("audit58", "check.py", "4d019ef3aa17c9f8a603495a8947ca2ffa3c068886be95a7d83e54fa05c86e0e")
    depth = {}
    with redirect_stdout(StringIO()):
        for k in groups:
            checker.depth(k)
            z = read(E/f"audit58/depth-wiki-s{k}.json")["runs"]
            assert set(z) == {f"{a}-s{s}" for a in ARMS for s in k}
            depth.update(z)
        per_seed = {s: check_seed(s, depth, helpers) for s in seeds}
    assert pins == {p: sha(p) for p in files}

    def span(values):
        return dict(min=min(values), mean=math.fsum(values)/len(values), max=max(values))

    ranges = {}
    total, by_seed = Counter(), {}
    for s, by_arm in per_seed.items():
        costs = Counter()
        for record in by_arm.values():
            costs.update(record["budget"])
        by_seed[s] = dict(costs)
        total.update(costs)
    for a in ARMS:
        records = [per_seed[s][a] for s in seeds]
        metrics = {k: span([v[k] for v in records]) for k in records[0] if k != "budget"}
        fields = set.union(*(set(v["budget"]) for v in records))
        metrics["budget"] = {k: span([v["budget"].get(k, 0) for v in records]) for k in sorted(fields)}
        ranges[a] = metrics
    return dict(verified=True, seeds=seeds, depth_files=groups, inputs=len(pins),
                evidence_digest=sha256(json.dumps({p.relative_to(E).as_posix(): x for p,x in pins.items()},
                                      sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                scope="2Wiki fit50 four main training arms only. EM counts per 512 training rollouts. "
                      "Ranges across seeds, not intervals. Costs exclude aborted attempts and other jobs. "
                      "Teacher physical totals and per-plan logical counters are separate. "
                      "Question counts are exposures, not unique across seeds or arms.",
                arms=per_seed, ranges=ranges, four_arm_cost_by_seed=by_seed, total_cost=dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", choices=("12", "123"), default="123")
    result = verify(parser.parse_args().seeds)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
    if not result["verified"]:
        raise SystemExit(2)
