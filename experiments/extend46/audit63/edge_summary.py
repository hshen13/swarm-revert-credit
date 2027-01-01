"""Anonymous child-level summaries of a complete, independently reviewed replay_edges release.

Pass one writer, dataset and model at a time. sheets and reports are lists in
design.metadata.seeds order. reports[i][protocol] contains replay() outputs in
sheet block order. An external reviewer must pin release_digest(sheets, reports)
after auditing the writer identity and every replay. A checksum alone cannot
authenticate a writer or establish that a trained model was used.
"""
from collections import Counter, defaultdict
from itertools import product
from math import fsum
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit62"))
import replay_edges as bridge
from replay_edges import b, check, digest

RULES = ("one", "hard", "rd")
PAIRS = (("one", "hard"), ("hard", "rd"), ("one", "rd"))
STRATA = ("all", "next", "deep", "exclusive", "shared", "rd_saved", "rd_indirect",
          "rd_root_value_third_timely", "rd_self_only", "rd_late_only")
STATES = ("same", "changed", "rejected", "uncalled")
STATUS = ("posted", "unposted", "uncalled")


def release_digest(sheets, reports):
    return digest(dict(sheets=list(map(digest, sheets)), reports=[
        {p: list(map(digest, blocks)) for p, blocks in by.items()} for by in reports]))


def _metrics(c):
    """Same child denominator for each method. Positive gains favor the later method."""
    n = c["n"]
    check(n > 0 and all(type(x) is int and 0 <= x <= n for x in c.values()), "bad child counts")
    for target in ("actual", "sham"):
        observed = c[target+"_same"]
        check(sum(c[target+"_"+k] for k in STATES) == n, "missing child state")
        for rule in RULES:
            prefix = rule+"_"+target+"_"
            fp, fn = c[prefix+"false_keep"], c[prefix+"false_drop"]
            check(fp <= n-observed and fn <= observed and fp+fn == c[prefix+"error"] and
                  observed+fp-fn == c[rule+"_keep"], "inconsistent prediction counts")
    check(c["sham_noise"] == n-c["sham_same"] and
          c["sham_same_actual_lost"]+c["both_same"] == c["sham_same"] and
          c["sham_lost_actual_same"]+c["both_same"] == c["actual_same"] and
          c["both_lost"]+c["sham_lost_actual_same"] == c["sham_noise"],
          "inconsistent no-op continuation")
    out = {k: c[k] for k in ("sham_noise", "sham_same_actual_lost", "sham_lost_actual_same",
                            *("actual_"+s for s in STATES))}
    for rule in RULES:
        out[rule+"_mismatch"] = c[rule+"_actual_error"]
    for a, z in PAIRS:
        # On a binary outcome exactly one prediction matches whenever they differ.
        d = c[a+"_"+z+"_disagree"]
        gain = out[a+"_mismatch"] - out[z+"_mismatch"]
        check(abs(gain) <= d and (d+gain) % 2 == 0, "invalid paired errors")
        if "hard" in (a, z):
            check(d == abs(c[a+"_keep"]-c[z+"_keep"]), "incompatible hard survivors")
        out[z+"_gain_over_"+a] = gain
    return out


def _validate(slot, i):
    check(set(slot) == {"index", "status", "counts"} and type(slot["index"]) is int and
          slot["index"] == i and slot["status"] in STATUS, "incorrect position")
    x = slot["counts"]
    if slot["status"] != "posted":
        check(x == {}, "inactive position has scored events")
        return
    check(set(x) == {"summary", "children", "edges"}, "incomplete supplement")
    s, table = x["summary"], x["children"]
    n = lambda name: table.get(name, {}).get("n", 0)
    check(all(type(k) is int and k >= 0 for k in s.values()) and s["roots"] == 1 and
          s["children"] == n("all") == n("next")+n("deep") == n("exclusive")+n("shared") and
          s["leaf"] == int(not n("all")) and s["edges"] == x["edges"].get("all", {}).get("n", 0)
          and n("all") <= s["edges"] and s["rd_saved"] == n("rd_saved") <= s["hard_lost"]
          and s["one_lost"] <= s["hard_lost"] == n("exclusive"), "inconsistent root counts")
    for name, raw in table.items():
        c = Counter(raw)
        _metrics(c)
        check(c["n"] <= n("all"), "stratum larger than total")
    base = Counter(table.get("all", {}))
    check(base["one_keep"] == n("all")-s["one_lost"] and base["hard_keep"] == n("shared")
          and base["rd_keep"] == n("shared")+s["rd_saved"], "incorrect retention counts")
    for pair in (("next", "deep"), ("exclusive", "shared")):
        check(sum((Counter(table.get(k, {})) for k in pair), Counter()) == base, "child partition mismatch")


def _inventory(bundle, sheets, reports, design_pin, source_pin):
    check(source_pin == bridge.sources(), "supplement source changed")
    plans = {p: b.design.blocks(bundle, p, commitment_sha256=design_pin) for p in b.design.WAVES}
    m = bundle["metadata"]
    seeds = m["seeds"]
    check(len(sheets) == len(reports) == len(seeds) > 0 and seeds == sorted(set(seeds)), "missing seed")
    out = {p: {} for p in plans}
    archives = set()
    source = b.source_hash()
    for seed, sheet, by in zip(seeds, sheets, reports, strict=True):
        check(sheet["design"] == design_pin and sheet["seed"] == seed and sheet["source"] == source and
              sheet["version"] == 57 and sheet["read_wave"] == 5 and set(by) == set(sheet["blocks"]) == set(plans)
              and sheet["views"] == sheets[0]["views"] and sheet["input_partition"] == sheets[0]["input_partition"],
              "incompatible sheet")
        policy = digest(sheet)
        refs = {}
        for p, blocks in plans.items():
            chosen = [z for z in blocks if z[0]["seed"] == seed]
            check(len(chosen) == len(by[p]) == m["questions"]*len(m["ordinals"]), "missing blocks")
            refs[p] = []
            for plan, doc in zip(chosen, by[p], strict=True):
                b.paired.validate(plan, p)
                check(Counter(z["wave"] for z in plan) ==
                      Counter({k: m["readers_per_wave"] for k in range(1, b.design.WAVES[p]+1)}),
                      "unbalanced positions")
                check(set(doc) == {"schema","source","policy","archive","protocol","plan","rows","bill","positions"}
                      and doc["schema"] == 1 and doc["protocol"] == p and doc["source"] == source_pin
                      and doc["plan"] == digest(plan) and doc["policy"] == policy and b._pin(doc["bill"])
                      and doc["archive"] not in archives, "invalid replay binding")
                archives.add(doc["archive"])
                refs[p].append({k: doc[k] for k in ("plan", "policy", "archive", "rows")})
                for i, (pos, slot) in enumerate(zip(plan, doc["positions"], strict=True)):
                    _validate(slot, i)
                    key = tuple(pos[k] for k in b.paired.KEYS)
                    check(pos["question"] == pos["cluster"] and key not in out[p], "overlap or cluster hint")
                    out[p][key] = slot
        b.inventory(sheet, policy, refs)
    questions = [x[0] for x in sheets[0]["views"]]
    expected = set(product(questions, seeds, m["ordinals"]))
    check(len(set(questions)) == m["questions"] and all({k[:3] for k in d} == expected for d in out.values())
          and {k for k in out["natural"] if k[3] <= 3} == set(out["fixed"]), "assignment coverage")
    return out


def _mean(items):
    return {k: fsum(row[k] for row in items)/len(items) for k in items[0]} if items else None


def _weighted(rows):
    """Average equally over defined source posts, then within block, then within question."""
    blocks, questions = defaultdict(list), defaultdict(list)
    for key, v in rows.items():
        blocks[key[:3]].append(v)
    means = []
    for (q, _, _), items in blocks.items():
        avg = _mean(items)
        means.append(avg)
        questions[q].append(avg)
    return dict(posts=len(rows), blocks=len(blocks), questions=len(questions),
                per_post=_mean(list(rows.values())), per_block=_mean(means),
                per_question=_mean([_mean(v) for v in questions.values()]))


def _rates(c):
    return {k: v/c["n"] for k,v in _metrics(c).items()}


def _stratum(positions, name):
    cells = {k: Counter(s["counts"]["children"][name]) for k,s in positions.items()
             if name in s["counts"].get("children", {})}
    total = Counter()
    for cell in cells.values():
        total.update(cell)
    pairs = {}
    for a,z in PAIRS:
        d = total[a+"_"+z+"_disagree"]
        gain = total[a+"_actual_error"] - total[z+"_actual_error"]
        pairs[z+"_over_"+a] = dict(disagreements=d, wins=(d+gain)//2, losses=(d-gain)//2,
                                   ties=total["n"]-d, gain_when_different=gain/d if d else None)
    return dict(children=total["n"], per_child=_rates(total) if cells else None, paired=pairs,
                **_weighted({k: _rates(v) for k,v in cells.items()}))


def _scope(positions):
    d = Counter(s["status"] for s in positions.values())
    coverage = dict(assigned=len(positions), questions=len({k[0] for k in positions}),
                    blocks=len({k[:3] for k in positions}), **{s:d[s] for s in STATUS})
    roots = [k for k,s in positions.items() if s["status"] == "posted"]
    coverage.update(questions_with_post=len({k[0] for k in roots}), blocks_with_post=len({k[:3] for k in roots}))
    coverage["leaf_posts"] = sum(s["counts"].get("summary", {}).get("leaf", 0) for s in positions.values())
    stats = {name: _stratum(positions, name) for name in STRATA}
    check(coverage["leaf_posts"]+stats["all"]["posts"] == d["posted"], "lost roots")
    coverage.update(blocks_without_children=coverage["blocks"]-stats["all"]["blocks"],
                    questions_without_children=coverage["questions"]-stats["all"]["questions"])
    return dict(coverage=coverage, strata=stats)


def summarize(bundle, sheets, reports, *, design_pin, source_pin, release_pin):
    check(release_digest(sheets, reports) == release_pin, "wrong release")
    data = _inventory(bundle, sheets, reports, design_pin, source_pin)
    nat, fixed = data["natural"], data["fixed"]
    common = {k:nat[k] for k in fixed}
    paired = {}
    for key, x in common.items():
        y = fixed[key]
        if all("all" in r["counts"].get("children", {}) for r in (x, y)):
            a, z = (_rates(Counter(r["counts"]["children"]["all"])) for r in (x, y))
            paired[key] = {k:z[k]-a[k] for k in a}
    return dict(design=design_pin, source=source_pin, release=release_pin,
                scope="Descriptive agreement with a sampled suppression continuation. No claim of correctness or answer EM.",
                target="Original child wave, reader and exact posted value. One observation per root and child.",
                weights="Conditional on defined children. Average within post, block, then question. Undefined means are null.",
                comparison="Gains are paired reductions in mismatch. Sham noise is disagreement with intact posts.",
                caution="Strata overlap. Fixed minus natural pairs source positions only. Descendants may differ.",
                natural_all=_scope(nat), natural_common=_scope(common), fixed_common=_scope(fixed),
                natural_wave4=_scope({k:v for k,v in nat.items() if k[3] == 4}),
                fixed_minus_natural=_weighted(paired))
