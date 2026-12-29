"""Audit anonymous numerical outcomes from four single-agent evaluation modes.

Usage: python -B audit_solo_closed.py --old ../followup/observations.json --derived derived

The original scorer checked raw question order and identifiers before removing
them. Here we verify published file digests, the ordered prompt-length vectors
for each mode against the corresponding reference, and the reference aggregate
and paired statistics. This is an offline check of numeric observations.
No training, generation, or access to the original texts or labels occurs.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("direct-512", "default-1024", "default-8192", "thinking-8192")
SWARMS = ("S", "F-CS", "F-GS", "F-GP", "base", "BL-CCPO", "BL-SHARP", "BL-LEAD-8")
SEEDS = (1, 2, 3)
SIZE = 300
BOOT_SEED = 20261221
DRAWS = 10_000
OLD_HASH = "eb6c428a5b5ddd94a63f7a0ff79521ed4f30fddcfb02d47c07e39133f2b278ac"
RECEIPT = "2e0803404531203b15d7ee61848ae5e2ca5b417de317205afb94539f0be9e8e5"
HASHES = {
    "gate_observations.json": "bb26eff6fbac8388e975c01fc21b83854a2ce4ddddfc7faef8de2ac286255062",
    "solo_observations.json": "eeb46ff6d7c4c198cb4882747f9a2c627a551e488be07d473ca89e0f46d8f042",
    "solo_summary.json": "6fab2034cfccf8349581c9f92ec051ca47fd5e9bdae587efd5339959d3026cb6",
}
FIELDS = ("em", "f1", "cut", "parsable", "calls", "cut_calls", "prompt_tokens",
          "completion_tokens", "cached_prompt_tokens", "wall_seconds_per_item")
EXTRA = ("unclosed_reasoning",)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path, expected):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, "Digest mismatch for " + path.name)
    return json.loads(raw)


def find_prior(path):
    if path:
        return load(path, OLD_HASH)
    for root in (HERE.parent, HERE, Path.cwd(), HERE.parent.parent):
        p = root / "followup/observations.json"
        if p.is_file():
            return load(p, OLD_HASH)
    # A development checkout can contain a previous release in a sibling folder.
    for p in sorted(HERE.parent.glob("*/replication/followup/observations.json")):
        if hashlib.sha256(p.read_bytes()).hexdigest() == OLD_HASH:
            return load(p, OLD_HASH)
    raise FileNotFoundError("Pass --old /path/to/followup/observations.json")


def check_close(a, b, label):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, err_msg=label)


def columns(rows, mode=None):
    check(len(rows) == SIZE, "Wrong question count")
    fields = FIELDS + EXTRA if mode else FIELDS
    v = {k: np.array([r[k] for r in rows], dtype=float) for k in fields}
    for key, x in v.items():
        check(np.isfinite(x).all() and x.min() >= 0, "Invalid " + key)
        if key in ("em", "parsable", "cut", "unclosed_reasoning"):
            check(set(x) <= {0.0, 1.0}, "Nonbinary " + key)
        elif key not in ("f1", "wall_seconds_per_item"):
            check(np.all(x == np.floor(x)), "Non-integer count " + key)
    check(np.all(v["f1"] <= 1) and np.all(v["em"] <= v["parsable"]), "Invalid score")
    check(np.array_equal(v["cut"], v["cut_calls"] > 0), "Cap-hit flag")
    check(np.all(v["cut_calls"] <= v["calls"]), "Cap-hit count")
    check(np.all(v["cached_prompt_tokens"] <= v["prompt_tokens"]), "Cache count")
    if mode:
        cap = int(mode.split("-")[1])
        length = v["completion_tokens"]
        check(np.all(v["calls"] == 1), "Expected one call for every single agent")
        check(np.all((length > 0) & (length <= cap)), "Invalid single-agent length")
        check(np.all(length[v["cut"] == 1] == cap), "Cap hit below limit")
        check(np.all(v["unclosed_reasoning"] + v["parsable"] <= 1), "Parse inconsistency")
        if not mode.startswith("thinking"):
            check(not v["unclosed_reasoning"].any(), "Unexpected reasoning marker")
    else:
        w = np.array([r["exact_first_wave"] for r in rows])
        v.update(first=(w == 1).astype(float), ever=(w > 0).astype(float))
    return v


def summarize(v):
    # Each array is checkpoints x questions.
    out = dict(n=int(v["em"].size), means={k: float(x.mean()) for k, x in v.items()})
    out.update(correct=int(v["em"].sum()), truncated=int(v["cut"].sum()),
               unparsable=int((1 - v["parsable"]).sum()),
               correct_when_truncated=int((v["cut"] * v["em"]).sum()),
               unparsable_when_truncated=int((v["cut"] * (1 - v["parsable"])).sum()),
               total_prompt_tokens=int(v["prompt_tokens"].sum()),
               total_completion_tokens=int(v["completion_tokens"].sum()))
    if "unclosed_reasoning" in v:
        out["unclosed"] = int(v["unclosed_reasoning"].sum())
        out["unclosed_when_truncated"] = int((v["unclosed_reasoning"] * v["cut"]).sum())
    return out


def extract(prior, gate, solo):
    check(set(gate) == {f"F-GP-s{i}" for i in SEEDS}, "Missing masked group")
    check(set(solo) == {f"RLOO-s{i}-{m}" for i in SEEDS for m in MODES}, "Missing fit or mode")
    sets = {}
    for method in SWARMS:
        source = gate if method == "F-GP" else prior["runs"]
        names = ["base"] if method == "base" else [f"{method}-s{i}" for i in SEEDS]
        sets[method] = [columns(source[n]) for n in names]
    for mode in MODES:
        sets[mode] = [columns(prior["runs"][mode], mode)]
        tag = "solo-" + mode
        sets[tag] = [columns(solo[f"RLOO-s{i}-{mode}"], mode) for i in SEEDS]
        for v in sets[tag]:
            check(np.array_equal(v["prompt_tokens"], sets[mode][0]["prompt_tokens"]),
                  "Question order or prompt length mismatch for " + mode)
    return {tag: {k: np.stack([r[k] for r in runs]) for k in runs[0]}
            for tag, runs in sets.items()}


def validate_summary(tables, ref):
    check(ref["receipt"] == RECEIPT, "Receipt mismatch")
    expected = set(("S", "base", "F-CS", "F-GS", *MODES, *("solo-" + m for m in MODES)))
    check(set(ref["means"]) == expected, "Incorrect set of summary means")
    for method, cell in ref["means"].items():
        vals = tables[method]
        check(list(vals["em"].sum(1)) == cell["correct_counts"], "Correct counts for " + method)
        for key, x in cell.items():
            if key != "correct_counts":
                check_close(vals[key].mean(), x, method + ": " + key)


def intervals(vectors, ids):
    # Columns hold one contrast each. Resample whole components, giving each
    # included question equal weight, including repeated copies of a component.
    member = (np.unique(ids)[:, None] == np.asarray(ids)).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    n = len(member)
    draws = rng.integers(n, size=(DRAWS, n))
    weights = np.array([np.bincount(r, minlength=n) for r in draws], dtype=np.float64)
    estimates = (weights @ (member @ vectors)) / (weights @ member.sum(1))[:, None]
    return np.percentile(estimates, [2.5, 97.5], axis=0).T


def differences(tables, ref, clusters):
    reported = []
    for m in MODES:
        tag = "solo-" + m
        reported.extend([(tag, m), ("S", tag), ("F-CS", tag), ("F-GS", tag)])
    check(set(ref["contrasts"]) == {a + " - " + b for a, b in reported}, "Contrast set")
    extras = [(a, "solo-" + m) for m in MODES for a in SWARMS if a not in ("S", "F-CS", "F-GS")]
    for prefix in ("", "solo-"):
        for u, v in (("default-8192", "default-1024"), ("thinking-8192", "default-8192"),
                     ("default-1024", "direct-512"), ("default-8192", "direct-512"),
                     ("thinking-8192", "direct-512")):
            extras.append((prefix + u, prefix + v))
    labels, deltas, reports = [], [], {}
    for left, right in reported + extras:
        label = left + " - " + right
        reports[label] = {"checked_against_original_summary": (left, right) in reported}
        for k in ("em", "f1", "cut", "parsable", "prompt_tokens", "completion_tokens"):
            # A one-run baseline is shared by all three fitted seed comparisons.
            scale = 1 if k.endswith("_tokens") else 100
            vals = tables[left][k] - tables[right][k]
            delta = vals.mean(0)
            d = {"difference": float(scale * delta.mean()), "by_seed": (scale * vals.mean(1)).tolist()}
            if k == "em":
                d.update(wins=int((delta > 0).sum()), losses=int((delta < 0).sum()))
            reports[label][k] = d
            labels.append((label, k))
            deltas.append(scale * delta)
    matrix = np.stack(deltas, axis=1)
    q, c = intervals(matrix, np.arange(SIZE)), intervals(matrix, clusters)
    for (pair, k), i, j in zip(labels, q, c):
        d = reports[pair][k]
        d.update(ci=i.tolist(), cluster_ci=j.tolist())
        if k == "em" and pair in ref["contrasts"]:
            r = ref["contrasts"][pair]
            check_close([d["difference"], *i, *j], [r["pp"], *r["ci_pp"], *r["cluster_pp"]], pair)
            check(r["wins"] == d["wins"] and r["losses"] == d["losses"], pair + ": ties")
    return reports


def transitions(a, b):
    # Sum matched question-seed events. Counts in this table do not define
    # independent observations for the bootstrap.
    def tally(mask):
        x, y = a["em"][mask], b["em"][mask]
        return dict(n=len(x), correct_before=int(x.sum()), correct_after=int(y.sum()),
                    gains=int((y > x).sum()), losses=int((y < x).sum()),
                    length_changes=int((a["completion_tokens"][mask] != b["completion_tokens"][mask]).sum()),
                    f1_changes=int((a["f1"][mask] != b["f1"][mask]).sum()))
    return dict(total=tally(np.ones_like(a["cut"], dtype=bool)),
                short_hit_limit=tally(a["cut"] == 1), short_finished=tally(a["cut"] == 0))


def subsets(tables, masks, pairs):
    result = {}
    for name, mask in masks.items():
        check(len(mask) == SIZE and set(mask) <= {False, True} and any(mask), "Invalid mask")
        vals = {m: float(x["em"][:, np.asarray(mask, bool)].mean() * 100) for m, x in tables.items()}
        result[name] = dict(n=sum(mask), em_pct=vals, paired_pp={
            label: vals[label.split(" - ")[0]] - vals[label.split(" - ")[1]] for label in pairs})
    return result


def rounded(item):
    # Report to ten decimal places for replay across numerical backends.
    if isinstance(item, float):
        return round(item, 10)
    if isinstance(item, (list, tuple)):
        return [rounded(x) for x in item]
    if isinstance(item, dict):
        return {k: rounded(x) for k, x in item.items()}
    return item


def compare_stored(actual, expected, field="audit"):
    """Allow tiny differences in floating-point reductions across CPUs."""
    check(type(actual) is type(expected), field + ": type differs")
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), field + ": keys differ")
        for k in expected:
            compare_stored(actual[k], expected[k], field + "/" + k)
    elif isinstance(expected, list):
        check(len(actual) == len(expected), field + ": length differs")
        for i, x in enumerate(expected):
            compare_stored(actual[i], x, field + "/" + str(i))
    elif isinstance(expected, float):
        check(abs(actual - expected) <= 1e-9, field + ": numeric result differs")
    else:
        check(actual == expected, field + ": value differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, help="Anonymous followup/observations.json")
    parser.add_argument("--derived", type=Path, default=HERE / "derived")
    parser.add_argument("--check", action="store_true", help="Require an existing report and check it without writing")
    args = parser.parse_args()
    old = find_prior(args.old)
    check(len(old["clusters"]) == SIZE and len(set(old["clusters"])) == 164, "Support clusters")
    check([old["hops"].count(h) for h in (2, 3, 4)] == [156, 94, 50], "Hop counts")
    gate, solo, ref = [load(args.derived / k, h) for k, h in HASHES.items()]
    tables = extract(old, gate, solo)
    validate_summary(tables, ref)
    combined = {m: summarize(x) for m, x in tables.items()}
    individual = {m: [summarize({k: a[i:i+1] for k, a in v.items()}) for i in range(len(v["em"]))]
                  for m, v in tables.items() if len(v["em"]) > 1}
    pairs = differences(tables, ref, old["clusters"])
    check(sum(combined["solo-" + m]["n"] for m in MODES) == 3600, "Expected 3600 predictions")
    caps = {}
    for prefix in ("", "solo-"):
        a, b = [tables[prefix + m] for m in ("default-1024", "default-8192")]
        key = "fitted" if prefix else "untrained"
        caps[key] = transitions(a, b)
        caps[key]["by_seed"] = [
            transitions({k: x[i] for k, x in a.items()}, {k: x[i] for k, x in b.items()})
            for i in range(len(a["em"]))]
    report = rounded(dict(
        meta=dict(n=SIZE, support_clusters=164, new_predictions=3600, draws=DRAWS, pcg64=BOOT_SEED,
                  baseline_digest=OLD_HASH, input_digests=HASHES, solo_receipt=RECEIPT,
                  units="Means are fractions or raw costs. Paired differences and 95% intervals use percentage points or raw tokens.",
                  inference="Average fits within each question. Resample questions or whole support components. Intervals condition on the fixed models and are pointwise.",
                  scope="Exploratory follow-up on the same questions. Direct EM was the training objective. Extra contrasts and subgroups are descriptive.",
                  naming="solo- denotes direct-RLOO fits. Bare prompt-cap names denote single untrained reference runs. base denotes the untrained board system."),
        summary=combined, by_seed=individual, pairs=pairs, cap_transitions=caps,
        archived_masks=subsets(tables, old["masks"], pairs),
        hops=subsets(tables, {str(h): [x == h for x in old["hops"]] for h in (2, 3, 4)}, pairs)))
    target = args.derived / "independent-03.json"
    if args.check or target.exists():
        compare_stored(json.loads(target.read_bytes()), report)
    else:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    print("Replayed 3,600 numerical rows and 16 reference contrasts. No raw text or labels read.")
    for m in MODES:
        tag = "solo-" + m
        print(tag, combined[tag]["correct"], "EM of 900", pairs[tag + " - " + m]["em"])
    print("Fitted cap changes", caps["fitted"]["total"], caps["fitted"]["short_finished"])
    print("Audit digest", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
