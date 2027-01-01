"""Anonymous 2Wiki training diagnostics. Stdout only, no generation or private inputs.

Default requires the complete four-arm three-seed release. --previous checks only
the independently pinned two-seed baseline and does not claim complete coverage.
Count occurrences unless explicitly marked as deduplicated questions/structures.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

J = Path(__file__).resolve().parents[1]
E = J / "evidence"
PAIRS = {"direct": ("F-CS", "S"), "readmit": ("R0", "RD")}
ARMS = ("F-CS", "S", "R0", "RD")
PREVIOUS = {
    "prompts": "88ae72608cc5e9a2ffe4cbc50d553cb24a691a2d4c58da0d61aa245e1275d728",
    "cross": "2b6c9067867e7a8ea95e952e138ad403c1ee01e7c697f23d377217428748158f",
    "recount": "717520c128ed104b84e6a3166bc77e2296456753fd99530ff6bf4050ca33519d"}
OLD_DEPTH = "d6cc08f7425ffabb8346b8fdbe3d571dd8a6f09f08d646469ef9f0292ebdd50e"
PAIRED_PRIOR = {
    "F-CS": "6a348a00ee614b501c7dd86bbd0860df96dd6846fff27a8321fd7619db9461b3",
    "RD": "47e5bdcc024faba8665fdcce4e4da6999d84393dbd840af2dd076133c7f21450",
    "R0": "e87d0bc5f81bb9e4faac65672356c3e6ae2bb4564e46bf23015f6b81ace1ba17"}
EXACT = "hard_lost_correct_absent_question"
CHANGES = ("new_trigger_set", "reordered", "same_trigger_new_text")


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return dict(pairs)


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def counts(data):
    assert type(data) is dict and all(type(n) is int and n >= 0 for n in data.values())
    return Counter(data)


def bounds(whole, children):
    """Distinct-question unions, accounting for sparse counters."""
    dims = set(whole).union(*(x.keys() for x in children))
    for key in dims:
        n = [c.get(key, 0) for c in children]
        assert max(n) <= whole.get(key, 0) <= min(sum(n), 128), (key, whole, n)


def inventory(seeds):
    full = seeds == "123"
    stage = "audit60" if full else "audit57"
    paths = {k: E / stage / f"{k}-wiki-s{seeds}.json" for k in PREVIOUS}
    old, new = {}, {}
    for name, pin in PREVIOUS.items():
        f = E / f"audit57/{name}-wiki-s12.json"
        assert h(f) == pin
        old[name] = read(f)
        new[name] = read(paths[name])
        suffix = ("12" if full else "8") if name == "recount" else ""
        assert new[name]["script"] == h(J/stage/f"{name}{suffix}.py")
        if full:
            assert new[name]["previous"] == pin
    p, c, r = (new[k] for k in ("prompts", "cross", "recount"))
    names = {a+"-s"+s for s in seeds for a in ARMS}
    assert set(p["runs"]) == set(r["runs"]) == names
    assert set(p["availability"]) == set(seeds)
    assert set(r["sources"]) == {f"{s}-{pair}" for s in seeds for pair in PAIRS}
    assert p["runtime"] == r["runtime"] == old["prompts"]["runtime"]
    assert p["inputs"] == old["prompts"]["inputs"]
    assert c["verifier"] == r["verifier"] == old["cross"]["verifier"]
    assert c["reference"] == h(paths["prompts"]) and c["runs"] == len(names)
    assert c["counts_and_questions_reproduced"] is True
    for topic, columns in (("prompts", ("availability", "runs", "distinct")),
                           ("recount", ("sources", "runs", "distinct"))):
        for col in columns:
            for k, prior in old[topic][col].items():
                if k != "all":
                    assert new[topic][col][k] == prior, (topic, col, k)
    prior = old["cross"]
    assert all(c["unique_any"].get(k, 0) >= v for k, v in prior["unique_any"].items())
    assert c["distinct_training_questions_joint"] >= prior["distinct_training_questions_joint"]
    f = E/"audit58/depth-wiki-s12.json"
    assert h(f) == OLD_DEPTH
    olddepth = read(f)
    dp = E/f"audit58/depth-wiki-s{seeds}.json"
    depth = read(dp)
    assert depth["script"] == h(J/"audit58/depth.py") and depth["paths"] == h(J/"audit58/paths.py")
    assert depth["refs"] == p["availability"] and set(depth["runs"]) == names
    for col in ("runs", "refs", "questions", "board_root_cut"):
        for k, v in olddepth[col].items():
            if k != "pooled":
                assert depth[col][k] == v
    return p, c, r, depth, old, {k: h(path) for k, path in dict(paths, depth=dp).items()}


def prompt_check(z):
    assert z["roots_with_changed_retained_prompt"] <= z["roots_with_next_post"] <= z["roots"]
    assert z["next_other"] == z["linked"] + z["other"]
    assert z["new_route"] <= z["linked_removed"] and not z["other_removed"]
    for prefix in ("linked", "other"):
        key = prefix + "_"
        assert z[prefix] == sum(z[key+k] for k in (*CHANGES, "same_trigger_same_text", "removed"))
        z[key+"retained"] = z[prefix] - z[key+"removed"]
        z[key+"changed_prompt"] = sum(z[key+k] for k in CHANGES)
    assert z["roots_with_changed_retained_prompt"] <= z["linked_changed_prompt"] + z["other_changed_prompt"]


def lexical_check(r, surface, g):
    inactive = counts(surface["stats"]["no_alias"])
    for k in ("rollouts", "roots", "correct", "cascades"):
        assert inactive[k] == g["no_alias"][k]
    assert inactive["episodes_cascades"] == g["no_alias"]["with_cascades"]
    assert not g["no_alias"]["hard_changed"] and not inactive["hard_admitted_alias"]
    for k in ("rollouts", "correct", "visible", "visible_correct", "cascades",
              *(m+t for m in ("hard", "repaired") for t in
                ("_last_span_lost", "_lost_correct", "_lost_correct_absent_question"))):
        assert r[k] == inactive[k]
    assert inactive["visible"] + inactive["not_visible"] == inactive["rollouts"]
    assert inactive["visible_correct"] + inactive["not_visible_correct"] == inactive["correct"]
    assert sum(v for k, v in r.items() if k.startswith("exact_return_")) == r[EXACT]
    assert r[EXACT] <= r["hard_lost_correct"] <= r["hard_last_span_lost"] <= r["cascades"]
    return inactive


def structural(z, a, t, d):
    assert z["roots"] == a["roots"] == t["roots"] == d["roots"]
    assert a["hard_cascades"] == t["cascades"] == d["hard_cascades"] == d["one_only"] + d["deep"]
    assert a["hard_lost"] == t["descendants"] == d["hard_lost"] == d["immediate"] + d["further"]
    assert max(d["deep_self"], d["deep_other"]) <= d["deep"] <= min(
        d["further"], d["deep_self"] + d["deep_other"])
    assert a["hard_lost"] == a["no_insert"] + a["descendants_with_insertion"]
    assert a["descendants_with_insertion"] == t["joint_lost"]
    assert a["inserted"] == a["insert_same_wave"] + a["insert_later"]
    assert a["rescued_roots"] <= t["rescued"] == a["saved_direct"] + a["saved_indirect"]
    assert t["direct"] == a["saved_direct"]
    assert t["joint_lost"] == sum(t[k] for k in ("direct", "self", "too_late", "too_early", "mixed_time", "no_match"))
    assert t["too_late"] == sum(v for k, v in t.items() if k.startswith("delay_"))
    # The prompts table counts next-wave edges only. Shared children can also
    # occur farther downstream. Retained RD edges can include rescued originals.
    shared_next = z["linked"] - d["immediate"]
    assert 0 <= shared_next <= a["shared_children"]
    assert 0 <= d["immediate"] - z["linked_removed"] <= t["rescued"]
    assert z["linked_new_trigger_set"] <= a["shared_set_changed"] + t["rescued"]
    assert a["shared_set_changed"] <= z["linked_new_trigger_set"] + a["shared_children"] - shared_next


def paired_arm(arm, p, c):
    f = E/f"audit60/paired-wiki-{arm}.json"
    if arm in PAIRED_PRIOR:
        assert h(f) == PAIRED_PRIOR[arm]
    doc = read(f)
    assert doc["runtime"] == p["runtime"] and doc["verifier"] == c["verifier"]
    assert not doc["held_questions"] and not doc["generated_replies"]
    for k, src in (("script", "audit60/paired_traces.py"), ("paths", "audit58/paths.py"),
                   ("shadow", "audit50/shadow.py"), ("decomposer", "audit51/decompose.py")):
        assert doc[k] == h(J/src)
    names = {f"{arm}-s{s}" for s in "123"}
    assert set(doc["refs"]) == names and set(doc["runs"]) == names | {"pooled"}
    for name, ref in doc["refs"].items():
        dec = E/f"audit51/decomp-wiki-{name}.json"
        decomp = read(dec)
        assert ref["receipt"] == p["runs"][name]["receipt"] == decomp["receipt"]
        assert ref["decomp"] == h(dec) and decomp["head"] == name
        assert ref["steps"] == [v["shadow"] for v in decomp["steps"]] and len(ref["steps"]) == 8
        assert all(pin == h(E/f"audit50/shadow-wiki-{name}-{i}.json")
                   for i, pin in enumerate(ref["steps"], 1))
    pooled = doc["runs"]["pooled"]
    assert set(pooled["counts"]) == set.union(*(set(doc["runs"][n]["counts"]) for n in names))
    for tag, values in pooled["counts"].items():
        assert counts(values) == sum((counts(doc["runs"][n]["counts"].get(tag, {})) for n in names), Counter())
        bounds(pooled["distinct_questions"][tag],
               [doc["runs"][n]["distinct_questions"].get(tag, {}) for n in names])
    return doc["runs"]


def paired_check(row, z, a, t, d, gate):
    parts = row["counts"]
    b = counts(parts["all"])
    deep = counts(parts.get("deep", {}))
    assert deep["roots"] == d["deep"]
    assert b["next_wave_lost"] == d["immediate"] and b["deeper_lost"] == d["further"]
    assert b["rd_next_wave_lost"] == z["linked_removed"]
    assert b["saved_original_descendants"] == t["rescued"] == b["saved_next_wave"] + b["saved_deeper"]
    assert b["saved_next_wave"] == d["immediate"] - b["rd_next_wave_lost"]
    assert b["saved_deeper"] == d["further"] - b["rd_deeper_lost"]
    assert b["roots_with_rescue"] == a["rescued_roots"]
    assert b["roots_with_insertion"] == a["with_insert"] and b["inserted"] == a["inserted"]
    assert a["joint"] <= b["joint"] <= b["hard_cascades"]
    assert b["joint"] == parts.get("joint", {}).get("roots", 0)
    assert b["interaction_changed"] == b["positive"] + b["negative"] <= b["joint"]
    for left, right in (("roots", "roots"), ("hard_cascades", "cascades"),
                        ("repaired_cascades", "repaired_cascades"), ("S_minus_Card_changed", "hard_changed"),
                        ("RD_minus_R0_changed", "repaired_changed"), ("interaction_changed", "interaction")):
        assert b[left] == gate[right], (left, b[left], right, gate[right])
    return b, deep


def seed_bundle(s, p, c, r, depth, paired):
    def path(stage, name):
        return E/f"audit{stage}/{name}-wiki-s{s}.json"

    av, tm, cov = [read(path(53, k)) for k in ("availability", "timing", "coverage")]
    groups, gates, outcomes = [read(path(54, k)) for k in ("groups", "gates", "outcome")]
    for stage, name, doc in ((53,"availability",av), (53,"timing",tm), (53,"coverage",cov),
                             (54,"groups",groups), (54,"gates",gates), (54,"outcome",outcomes)):
        assert doc["script"] == h(J/f"audit{stage}/{name}.py")
    assert av["dataset"] == groups["dataset"] == "wiki" and av["seed"] == groups["seed"] == int(s)
    assert av["runtime"] == groups["runtime"] == p["runtime"] and av["inputs"] == p["inputs"]
    assert av["verifier"] == groups["verifier"] == c["verifier"]
    assert h(path(53, "availability")) == p["availability"][s] == tm["availability"] == cov["availability"]
    assert h(path(54, "groups")) == outcomes["groups"] == gates["groups"]
    assert gates["norm"] == outcomes["script"]
    assert set(gates["arms"]) == set(ARMS)
    names = {f"{a}-s{s}" for a in ARMS}
    assert set(av["runs"]) == set(tm["heads"]) == set(cov["heads"]) == names
    assert cov["training_questions"] == 128 and groups["same_tasks_and_replicates"]
    if s in "12":
        ref = read(J/f"audit53/report-wiki-s{s}.json")
        assert ref["availability"] == p["availability"][s] and ref["timing"] == h(path(53, "timing"))
        prior = read(E/"audit56/groups-wiki-s12.json")
        for a in ("F-GS", "F-GP"):
            g = groups["arms"][a]
            old = prior["runs"][a+"-s"+s]
            assert g["receipt"] == old["receipt"] and g["counts"] == old["counts"]
            assert old["zero_steps"] == len(g["zero_gradient_steps"])
    else:
        for a in ("F-GS", "F-GP"):
            inactive = read(E/f"audit58/inactive-wiki-{a}.json")
            old = inactive["runs"][a+"-s"+s]
            g = groups["arms"][a]
            assert g["receipt"] == old["receipt"] and g["counts"] == old["counts"]
            assert old["zero_steps"] == len(g["zero_gradient_steps"])
    for metric, distinct in cov["all_arms"].items():
        hist = counts(distinct["by_number_of_arms"])
        assert sum(hist.values()) == 128 and distinct["distinct"] == 128 - hist["0"]
        assert sum(cov["heads"][k][metric]["questions"] for k in names) == sum(int(i)*v for i, v in hist.items())
        for k in names:
            hw = cov["heads"][k][metric]
            assert 0 <= hw["questions"] <= hw["episodes"] <= min(512, av["runs"][k]["totals"].get(metric, 0))
    rows = {}
    for label, arms in PAIRS.items():
        tag = f"{s}-{label}"
        f = E/f"audit55/surface-wiki-s{tag}.json"
        surface = read(f)
        assert h(f) == r["sources"][tag] and surface["script"] == h(J/"audit55/surface.py")
        assert surface["norm"] == gates["norm"] and surface["runtime"] == p["runtime"]
        assert surface["verifier"] == c["verifier"] and surface["seed"] == int(s) and surface["pair"] == label
        assert set(surface["runs"]) == {a+"-s"+s for a in arms}
        assert r["distinct"].get(tag, {}).get("correct_no_question", 0) == surface["distinct"].get("no_alias", {}).get(EXACT, 0)
        for arm in arms:
            k = arm+"-s"+s
            sr, g, run = surface["runs"][k], groups["arms"][arm], av["runs"][k]
            receipt = E/f"fit50/verified/wiki/{k}.json"
            proof = read(receipt)
            assert h(receipt) == sr["receipt"] == g["receipt"] == run["receipt"] == p["runs"][k]["receipt"]
            assert proof["run"] == k and proof["runtime"] == p["runtime"] and proof["dataset"] == "wiki"
            assert proof["backend"] == "trainer_union50" and not proof["review"] and proof["rollouts"] == 512
            assert proof["union_sha256"] == groups["step_one"]["same_union"]
            assert g["cost"] == run["budget"]
            a, t, d = map(counts, (run["totals"], tm["heads"][k], depth["runs"][k]))
            z = counts(p["runs"][k]["counts"])
            prompt_check(z)
            structural(z, a, t, d)
            if s in "12":
                assert a == Counter(ref["arms"][arm]["availability"]) and t == Counter(ref["arms"][arm]["timing"])
            by = gates["arms"][arm]
            gate = sum((counts(v) for v in by.values()), Counter())
            assert a["roots"] == g["counts"]["posted"] == gate["roots"]
            assert gate["cascades"] == a["hard_cascades"] and gate["rollouts"] == 512
            obs = outcomes["arms"][arm]
            assert gate["correct"] == sum(obs[b].get("em", 0) for b in ("binary", "other"))
            assert by["no_alias"]["rollouts"] == obs["other"]["rollouts"] - obs["other"]["any_alias"]
            assert by["no_alias"]["correct"] <= obs["other"]["correct_missing_exact_value"]
            rec = counts(r["runs"][k])
            lex = lexical_check(rec, sr, by)
            assert r["distinct"].get(k, {}).get("correct_no_question", 0) == sr["distinct"].get("no_alias", {}).get(EXACT, 0)
            for field, column in (("exact_return", None), ("in_value", "value"), ("in_sentence", "sentence"), ("in_title", "key")):
                count = sum(v for tag, v in rec.items() if tag.startswith("exact_return_")
                            and tag != "exact_return_absent" and (not column or column in tag.split("_")))
                n = r["distinct"].get(k, {}).get(field, 0)
                assert bool(n) == bool(count) and n <= min(128, count)
            row = dict(prompt=z, availability=a, timing=t, depth=d, eligibility=gate,
                       no_alias=counts(by["no_alias"]), lexical=lex, recount=rec)
            if paired:
                row["paired"], row["deep"] = paired_check(paired[arm][k], z, a, t, d, gate)
            rows[k] = row
    return rows


def summarize(rows):
    return {k: sum((r[k] for r in rows.values()), Counter()) for k in next(iter(rows.values()))}


def compact(totals):
    # Explicit zeros are especially important when deeper rescues are absent.
    columns = dict(
        prompt="roots roots_with_next_post roots_with_changed_retained_prompt next_other linked linked_removed linked_retained linked_changed_prompt linked_new_trigger_set linked_reordered linked_same_trigger_new_text linked_same_trigger_same_text other other_removed other_retained other_changed_prompt other_same_trigger_new_text other_same_trigger_same_text new_route",
        availability="shared_roots shared_children shared_set_changed retained_later retained_trigger_set_changed with_insert inserted joint descendants_with_insertion rescued_roots saved_direct saved_indirect lost_reachable_on_new_route",
        timing="descendants joint_lost direct self too_late delay_1 too_early mixed_time no_match rescued",
        depth="roots hard_cascades one_only deep deep_self deep_other hard_lost immediate further",
        eligibility="rollouts correct roots cascades hard_changed repaired_changed interaction",
        no_alias="rollouts correct roots cascades with_cascades hard_changed repaired_changed",
        lexical="visible visible_correct not_visible not_visible_correct visible_outside_question visible_outside_question_correct sentence_only sentence_only_correct hard_last_span_lost hard_lost_correct hard_lost_correct_absent_question episodes_hard_lost_correct_absent_question repaired_last_span_lost repaired_lost_correct repaired_lost_correct_absent_question",
        paired="joint roots_with_rescue joint_insertion_asymmetry saved_original_descendants saved_next_wave saved_deeper interaction_changed opposite_sign_delta S_minus_Card_changed RD_minus_R0_changed",
        deep="roots joint roots_with_rescue interaction_changed S_minus_Card_changed RD_minus_R0_changed")
    out = {k: {field: totals[k][field] for field in cols.split()} for k, cols in columns.items() if k in totals}
    out["exact_return"] = {k: n for k, n in totals["recount"].items() if k.startswith("exact_return_")}
    return out


def empirical(previous=False):
    if not __debug__:
        raise RuntimeError("normal Python with assertions required")
    seeds = "12" if previous else "123"
    p, c, r, depth, old, pins = inventory(seeds)
    paired = {} if previous else {arm: paired_arm(arm, p, c) for arm in ARMS}
    for arm in paired:
        pins[arm] = h(E/f"audit60/paired-wiki-{arm}.json")
    rows, by_seed = {}, {}
    for s in seeds:
        part = seed_bundle(s, p, c, r, depth, paired)
        rows.update(part)
        by_seed[s] = compact(summarize(part))
        bounds(p["distinct"][s], [p["distinct"][k] for k in part])
        bounds(r["distinct"].get("seed_"+s, {}), [r["distinct"].get(k, {}) for k in part])
        for field in ("questions", "board_root_cut"):
            whole = depth[field][s]
            components = [depth[field][k] for k in part]
            for key, n in whole.items():
                vals = [v[key] for v in components]
                assert max(vals) <= n <= sum(vals)
    summed = summarize(rows)
    assert summed["depth"] == counts(depth["pooled"])
    for key, total in summed["depth"].items():
        q = depth["questions"]["pooled"][key]
        structures = depth["board_root_cut"]["pooled"][key]
        assert q <= min(128, structures) and structures <= total
        for field in ("questions", "board_root_cut"):
            arr = [depth[field][s][key] for s in seeds]
            assert max(arr) <= depth[field]["pooled"][key] <= sum(arr)
    bounds(p["distinct"]["all"], [p["distinct"][s] for s in seeds])
    bounds(r["distinct"].get("all", {}), [r["distinct"].get("seed_"+s, {}) for s in seeds])
    for a, topics in ((p, "prompts"), (r, "recount")):
        if not previous:
            new = a["distinct"].get("3" if a is p else "seed_3", {})
            bounds(a["distinct"]["all"], [old[topics]["distinct"]["all"], new])
    both = old["recount"]["both_seeds"]
    assert r["distinct"]["seed_1"]["correct_no_question"] + r["distinct"]["seed_2"]["correct_no_question"] - both == old["recount"]["distinct"]["all"]["correct_no_question"]
    if not previous:
        assert r["first_two"] == both
        third = r["distinct"].get("seed_3", {}).get("correct_no_question", 0)
        old_union = old["recount"]["distinct"]["all"]["correct_no_question"]
        overlap = third + old_union - r["distinct"]["all"]["correct_no_question"]
        assert max(0, overlap - (old_union-both)) <= r["all_three"] <= min(both, overlap)
    unique_any = counts(c["unique_any"])
    assert unique_any["roots"] == unique_any["roots_with_next_post"]
    assert all(n <= summed["prompt"][k] for k, n in unique_any.items())
    assert 0 <= c["distinct_training_questions_joint"] <= min(128, summed["availability"]["joint"])
    return dict(seeds=seeds, n_runs=len(rows), inputs_sha256=pins, by_seed=by_seed, pooled=compact(summed),
                distinct_prompt_questions=p["distinct"]["all"], distinct_next_wave_structures=unique_any,
                distinct_questions_RD_loss_and_insert=c["distinct_training_questions_joint"],
                distinct_return_questions=r["distinct"]["all"], return_intersection_first_two=both,
                return_intersection_all_three=r.get("all_three"),
                distinct_depth_questions=depth["questions"]["pooled"],
                distinct_depth_structures=depth["board_root_cut"]["pooled"],
                notes=["Training exposures only. No new answers or held-out evaluation.",
                       "Prompt counts compare original and RD for other readers posting in the next wave.",
                       "Distinct structures count each flag once per structure, not independent trials.",
                       "Availability joint requires hard loss and RD insertion. Paired joint allows either reconstruction to differ.",
                       "Exact return describes an original correct answer span, not correctness after an intervention.",
                       "Deep effects compare full rules within deep roots, not the isolated value of the extra wave."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", action="store_true", help="only the pinned two-seed release")
    args = parser.parse_args()
    try:
        result = empirical(args.previous)
    except FileNotFoundError as exc:
        raise SystemExit("Incomplete release, missing " + str(exc.filename)) from None
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2))
