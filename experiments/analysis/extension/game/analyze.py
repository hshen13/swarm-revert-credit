"""Offline, block-paired analysis. Run in game/ after the 21 files are sealed."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random
import re

import numpy as np


ARMS = ("base", "group", "card", "repair", "solo")
RUNS = {arm: ([arm] if arm == "base" else [f"{arm}-s{i}" for i in (1, 2, 3)])
        for arm in ARMS}
MODES = ("off", "on")
N_BLOCKS = 64
BOOT_SEED = 2026122603
VOTE_SEED = 2026122604
N_RESAMPLES = 10000


def require(value, detail):
    if not value:
        raise ValueError(detail)


def pack(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result

    def invalid(key):
        raise ValueError("nonfinite JSON value " + key)

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def inventory():
    paths = [f"results/{run}.json" for runs in RUNS.values() for run in runs]
    paths.extend(f"results/long/{run}-{m}.json"
                 for run in RUNS["base"] + RUNS["solo"] for m in MODES)
    return paths


def read_sealed(root):
    """Verify the entire inventory before reading records or importing task."""
    root = Path(root).resolve()
    seal = (root / "results/seal.json").read_bytes()
    manifest = load(seal)["files"]
    require(isinstance(manifest, dict) and set(manifest) == set(inventory()), "expected 21 sealed profiles")
    raw = {}
    for name in inventory():
        path = root / name
        require(path.resolve() == path and path.is_file(), f"missing or indirect file {name}")
        raw[name] = path.read_bytes()
        require(sha(raw[name]) == manifest[name], f"digest mismatch {name}")
    return sha(seal), raw


def index_rows(raw):
    rows = load(raw)["rows"]
    require(isinstance(rows, list) and len(rows) == N_BLOCKS * 4, "expected 256 rows")
    table = {}
    for row in rows:
        k = row["block"], row["request"]
        require(all(type(x) is int for x in k) and k not in table, "invalid or duplicate row ID")
        table[k] = row
    grid = [(b, q) for b in range(N_BLOCKS) for q in range(4)]
    require(set(table) == set(grid), "missing or extraneous row ID")
    return [table[k] for k in grid]


def board(*actions):
    return "d" + "".join(map(str, sorted(set(actions))))


def public_queries(task, x):
    """Reconstruct the complete, label-independent policy input inventory."""
    rec = {}

    def make(key, role, ctx=None, fixed=False):
        p = task.prompt(x, role, ctx)
        if fixed:
            cue = " The North clerk should prefer L and the South clerk should prefer R when available."
            require(p.count("Choose one fact") == 1, "fixed prompt cue not present")
            p = p.replace("Choose one fact", cue + " Choose one fact")
        rec[key] = p, task.allowed(x, role)

    make("dispatch", "A")
    make("solo", "solo")
    for role in "BC":
        for i in (0, 1, 2, 3, None):
            make(role + str(i), role, i)
        for i in range(4):
            make("fixed" + role + str(i), role, i, True)
    for first in range(4):
        for second in range(first, 4):
            make(board(first, second), "D", tuple(sorted({first, second})))
    make("d", "D", ())
    return sha(pack(list(rec.values()))), rec


def verify_profile(rows, queries):
    seen = {}
    for row, (digest, rec) in zip(rows, queries, strict=True):
        out = row["out"]
        require(row["prompts_hash"] == digest and set(out) == set(rec), "changed prompt or action inventory")
        require(re.fullmatch("[0-9a-f]{64}", row["probs_hash"]), "invalid probability digest")
        for name, q in rec.items():
            action = out[name]
            require(type(action) is int and action in q[1], f"illegal action {name}")
            require(seen.setdefault(q, action) == action, f"inconsistent greedy action for {name}")
        p = row["solo_probs"]
        require(isinstance(p, list) and len(p) == 4 and
                all(type(v) in (int, float) and 0 <= v <= 1 for v in p) and
                abs(sum(p) - 1) < 1e-5, "invalid solo probabilities")
        require(max(range(4), key=p.__getitem__) == out["solo"], "solo greedy decision mismatch")


def vote4(p, y, seed):
    """Four independent draws, plurality with ties broken by earliest vote."""
    picks = Random(seed).choices(range(4), weights=p, k=4)
    freq = Counter(picks)
    won = max(picks, key=freq.__getitem__) == y
    # Expected accuracy for this identical voting rule. Separate counts of
    # four, three, two or one draws of the correct destination.
    total = sum(p)
    a = p[y] / total
    others = [v / total for j, v in enumerate(p) if j != y]
    b = sum(others)
    expected = (a**4 + 4*a**3*b + 6*a*a*b*b - 3*a*a*sum(v*v for v in others)
                + 6*a*math.prod(others))
    return int(won), expected


def score_short(task, items, rows, base, seed):
    columns = defaultdict(list)
    for i, (x, rec, old) in enumerate(zip(items, rows, base, strict=True)):
        o = rec["out"]
        q = str(task.route(x))
        truth = set(task.facts(x, int(q)))
        y = task.target(x)
        a = str(o["dispatch"])
        b, c = o["B" + a], o["C" + a]
        b1, c1 = o["B" + q], o["C" + q]
        b0, c0 = old["out"]["B" + q], old["out"]["C" + q]

        def em(*pair):
            return int(o[board(*pair)] == y)

        def covered(north, south):
            return int({north, south} == truth)

        # A within-block cyclic shift, plus a sensitivity check over all
        # three derangements generated by nonzero cyclic shifts.
        wrong = []
        for step in (1, 2, 3):
            other = rows[4*x["block"] + (x["request"] + step) % 4]["out"]
            key = str(other["dispatch"])
            wrong.append((other["B" + key], other["C" + key]))
        rb, rc = wrong[0]
        rr, oo, ro, or_ = covered(b1, c1), covered(b0, c0), covered(b1, c0), covered(b0, c1)
        vote, expected = vote4(rec["solo_probs"], y, VOTE_SEED + seed*1000 + i)
        obs = dict(
            em=em(b, c), dispatch=int(a == q), duplicate=int(b == c),
            true_pair=covered(b, c), no_messages=em(), no_dispatch=em(o["BNone"], o["CNone"]),
            only_b=em(b), only_c=em(c), both_margin=em(b, c)-(em(b)+em(c))/2,
            wrong=em(rb, rc), wrong_all=sum(em(*pair) for pair in wrong)/3,
            wrong_b=em(rb, c), wrong_c=em(b, rc),
            fixed=em(o["fixedB" + a], o["fixedC" + a]),
            fixed_coverage=covered(o["fixedB" + q], o["fixedC" + q]),
            oracle_dispatch_em=em(b1, c1), oracle_board_em=em(*truth),
            oracle_b_true=int(b1 in truth), oracle_c_true=int(c1 in truth),
            oracle_complement=int(b1//2 != c1//2),
            coverage=rr, coverage_00=oo, coverage_R0=ro, coverage_0R=or_,
            interaction=rr + oo - ro - or_, solo_direct=int(o["solo"] == y),
            solo_vote4=vote, solo_vote4_expected=expected,
        )
        for key, value in obs.items():
            columns[key].append(value)

    blocks = {key: np.asarray(values, dtype=float).reshape(N_BLOCKS, 4).mean(axis=1)
              for key, values in columns.items()}
    for key in ("no_messages", "no_dispatch"):
        require(np.all(blocks[key] == 0.25), f"no-information check failed for {key}")
    for key, role in (("only_b", "B"), ("only_c", "C")):
        cap = np.array([len(task.allowed(x, role))/4 for x in items[::4]])
        require(cap.mean() == 0.875 and np.all(blocks[key] <= cap), f"single-clerk bound failed {key}")
    return blocks


def score_long(task, items, rows, mode):
    columns = defaultdict(list)
    for x, rec in zip(items, rows, strict=True):
        answer, cut, tokens, length = (rec[k] for k in ("answer", "cut", "tokens", "prompt_tokens"))
        require(answer is None or (type(answer) is int and answer in range(4)), "invalid long answer")
        require(type(cut) is bool and type(tokens) is int and 0 <= tokens <= 8192 and
                type(length) is int and length > 0, "invalid generation metadata")
        flags = dict(em=int(answer == task.target(x)), cut=int(cut), unparsed=int(answer is None),
                     tokens=tokens, prompt_tokens=length, cut_unparsed=int(cut and answer is None))
        for k, v in flags.items():
            columns["long_" + mode + "_" + k].append(v)
    return {k: np.array(v, dtype=float).reshape(N_BLOCKS, 4).mean(axis=1) for k, v in columns.items()}


def sign_flip(weights):
    """Exact two-sided tail including ties, under independent block sign flips."""
    target = abs(sum(weights))
    counts = Counter({0: 1})
    for d in weights:
        next_counts = Counter()
        for t, count in counts.items():
            next_counts[t + d] += count
            next_counts[t - d] += count
        counts = next_counts
    extreme = sum(v for k, v in counts.items() if abs(k) >= target)
    return extreme, 2**len(weights)


def description(matrix):
    return dict(mean=float(matrix.mean()), by_seed=matrix.mean(axis=1).tolist(),
                by_block=matrix.mean(axis=0).tolist())


def comparison(matrix, draws, primary):
    """Rows index fitted seeds. Columns are paired four-request worlds."""
    diff = matrix.mean(axis=0)
    obs = dict(estimate=float(diff.mean()), by_seed=matrix.mean(axis=1).tolist(), by_block=diff.tolist())
    if primary:
        # Every contrast is a mean over 3 seeds, 4 requests and up to 2
        # single-clerk scores. Work with their integer numerators for ties.
        require(matrix.shape == (3, N_BLOCKS), "primary comparisons require all seeds and blocks")
        integer = np.rint(diff*24).astype(np.int64)
        require(np.allclose(integer, diff*24, atol=1e-10, rtol=0), "nonintegral primary weights")
        a, b = sign_flip(integer.tolist())
        obs.update(p=a/b, extreme=a, possible=b, estimate=int(integer.sum())/(24*N_BLOCKS))
        samples = integer[draws].sum(axis=1)/(24*N_BLOCKS)
    else:
        samples = diff[draws].mean(axis=1)
    obs["ci95"] = np.quantile(samples, [0.025, 0.975], method="linear").tolist()
    return obs


def holm(results):
    ordered = sorted(results.values(), key=lambda x: x["extreme"])
    adjusted = 0
    for left, v in zip(range(len(ordered), 0, -1), ordered):
        adjusted = max(adjusted, left*v["extreme"])
        v["p_holm"] = min(1.0, adjusted/v["possible"])


def summarize(task, items, raw, digest):
    require([(x["block"], x["request"]) for x in items] ==
            [(i//4, i%4) for i in range(N_BLOCKS*4)], "test order changed")
    queries = [public_queries(task, x) for x in items]
    short = {run: index_rows(raw[f"results/{run}.json"]) for runs in RUNS.values() for run in runs}
    for rows in short.values():
        verify_profile(rows, queries)
    long = {(run, mode): index_rows(raw[f"results/long/{run}-{mode}.json"])
            for run in RUNS["base"] + RUNS["solo"] for mode in MODES}
    for j in range(0, len(items), 4):
        require({task.target(x) for x in items[j:j+4]} == set(range(4)), "unbalanced targets")
    scores = {}
    for arm, runs in RUNS.items():
        per_seed = []
        for j, run in enumerate(runs):
            seed = 0 if arm == "base" else j+1
            block = score_short(task, items, short[run], short["base"], seed)
            if arm in ("base", "solo"):
                for mode in MODES:
                    block.update(score_long(task, items, long[run, mode], mode))
            per_seed.append(block)
        scores[arm] = {k: np.stack([v[k] for v in per_seed]) for k in per_seed[0]}

    b, r, c, g, s = (scores[k] for k in ("base", "repair", "card", "group", "solo"))
    primary = dict(
        repair_vs_base=r["em"]-b["em"],
        both_gain=r["both_margin"]-b["both_margin"],
        coverage_gain=r["coverage"]-b["coverage"],
        interaction=r["interaction"],
        repair_vs_card=r["em"]-c["em"],
        repair_vs_solo_direct=r["em"]-s["solo_direct"],
        repair_vs_solo_off=r["em"]-s["long_off_em"],
        repair_vs_solo_on=r["em"]-s["long_on_em"],
    )
    other = dict(
        repair_vs_wrong=r["em"]-r["wrong"], repair_vs_wrong_all=r["em"]-r["wrong_all"],
        wrong_gain=(r["em"]-r["wrong"])-(b["em"]-b["wrong"]),
        repair_vs_only_b=r["em"]-r["only_b"], repair_vs_only_c=r["em"]-r["only_c"],
        repair_vs_fixed_base=r["em"]-b["fixed"], repair_vs_own_fixed=r["em"]-r["fixed"],
        repair_vs_group=r["em"]-g["em"], card_vs_base=c["em"]-b["em"], group_vs_base=g["em"]-b["em"],
        repair_vs_solo_vote4=r["em"]-s["solo_vote4"],
        repair_vs_solo_vote4_expected=r["em"]-s["solo_vote4_expected"],
        card_coverage_gain=c["coverage"]-b["coverage"], group_coverage_gain=g["coverage"]-b["coverage"],
        card_interaction=c["interaction"], group_interaction=g["interaction"],
        solo_direct_gain=s["solo_direct"]-b["solo_direct"],
        solo_off_gain=s["long_off_em"]-b["long_off_em"], solo_on_gain=s["long_on_em"]-b["long_on_em"],
    )
    draws = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(
        N_BLOCKS, size=(N_RESAMPLES, N_BLOCKS))
    tests = {k: comparison(v, draws, True) for k, v in primary.items()}
    holm(tests)
    extra = {k: comparison(v, draws, False) for k, v in other.items()}
    supported = {k: v["estimate"] > 0 and v["p_holm"] < .05 for k, v in tests.items()}
    coordination = all(supported[k] for k in ("repair_vs_base", "both_gain", "coverage_gain", "interaction"))
    coordination = coordination and extra["repair_vs_wrong"]["estimate"] > 0

    strata = {}
    views = [(len(x["fields_B"]), len(x["fields_C"])) for x in items[::4]]
    for name, key in (("both_full", (2, 2)), ("partial_b", (1, 2)), ("partial_c", (2, 1))):
        keep = [v == key for v in views]
        require(sum(keep) == (32 if name == "both_full" else 16), "visibility strata changed")
        strata[name] = dict(blocks=sum(keep), estimates={
            k: float(v[:, keep].mean()) for k, v in primary.items()})

    return dict(
        seal_sha256=digest, inputs=inventory(), blocks=N_BLOCKS, requests_per_block=4, runs=RUNS,
        scale="accuracy and differences in proportion units, lengths in tokens",
        inference=dict(bootstrap_blocks=N_RESAMPLES, pcg64_seed=BOOT_SEED,
                       intervals="pointwise percentile, conditional on fitted checkpoints",
                       adjustment="Holm on eight exact two-sided block sign flips including ties"),
        interventions=dict(
            wrong="both cards from request (q+1) mod 4 in the same block",
            wrong_all="average over the three other requests in the same block",
            both_margin="intact EM minus mean of only_b and only_c EM",
            coverage="both truthful distinct fields with dispatch set to the correct item",
            interaction="coverage of current/current + base/base - current/base - base/current",
            fixed="both clerks prompted to prefer North L and South R when available",
            vote4="four independent draws from direct probabilities, tied plurality goes to earliest",
            vote_seed=VOTE_SEED),
        scores={arm: {k: description(v) for k, v in data.items()} for arm, data in scores.items()},
        tests=tests, exploratory=extra, by_visibility=strata,
        checks=dict(no_messages_per_block=.25, no_dispatch_per_block=.25, single_clerk_upper_bound=.875),
        decision=dict(positive_after_holm=supported, learned_coordination_supported=coordination),
    )


def analyze(root):
    digest, raw = read_sealed(root)
    if __package__:
        from . import task
    else:
        import task
    return summarize(task, task.generate("test"), raw, digest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = analyze(args.root)
    output = args.out or args.root / "results" / "analysis.json"
    data = pack(result)
    if output.exists():
        require(output.read_bytes() == data, "refusing to replace different analysis")
    else:
        with output.open("xb") as f:
            f.write(data)
    for key, stat in result["tests"].items():
        print(key, stat["estimate"], stat["ci95"], stat["p"], stat["p_holm"])
    print("learned_coordination_supported", result["decision"]["learned_coordination_supported"])
    print("report_sha256", sha(data))


if __name__ == "__main__":
    main()
