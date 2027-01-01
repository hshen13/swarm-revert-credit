"""Read-only MuSiQue fit50 audit. python -B check.py R0-s1 [RD-s1 ...].

Receipts are the trust boundary. No corpus, checkpoints or GPU access.
Matching first batches means matching the union and all reported static
quantities, not an independent replay of action tokens or teacher forwards.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
RUNTIME = "8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9"
INITIAL = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
DEV = "8454efbb2719ec79225c1eb45db0ff5996c1b109a7b30a6012423d8222fae228"
INPUT = "f534206d811b7e783aac29f430d583c686f978194019197cf5aeb8c022e192e6"
SCRIPTS = {"audit50/shadow.py": "29740bfe508206f6cbd32b43aa0239062ffb6ae229b0efe743a51dcf403fbcc5",
           "audit51/decompose.py": "dfdc6dd48d369fa3cc7c1b8a8e8a5c40f324b7f8f248e4decd6b1fa8d6f1fe55",
           "audit61/rescue.py": "cc8ea66907c7b8aa4a1f8d578124ea42c9b7746fdd1fc65ac8f055022e5324d0"}
ANCHOR = {"receipt": "905aeb8a9e4273aab9fe057a77056785ef5130e4dfc8698dfc24c8a60d1f2f79",
          "decomposition": "dc93ff123e3dbcce684427161c86d04b9604d547384fa3a74a9163e8dda90372",
          "rescue": "daf137be3b884de3957f0aaad815a3155e077fb9b959f8c7613f610785cbc7ef"}
CONTRASTS = ("S_vs_FCS", "RD_vs_R0", "interaction")
SHARED = ("roots", "hard_cascades", "inserted", "roots_with_insertion",
          "saved_original_descendants", "roots_with_rescue")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unique(items):
    need(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def _sig(s):
    return type(s) is str and re.fullmatch("[a-f0-9]{64}", s)


def _natural(n):
    return type(n) is int and n >= 0


def _counts(d):
    need(type(d) is dict and all(map(_natural, d.values())), "invalid count field")
    return Counter(d)


def _raw(path):
    need(path.resolve() == path, "unexpected path alias")
    return path.read_bytes()


def _load(head):
    paths = dict(receipt=E/f"fit50/verified/musique/{head}.json",
                 decomposition=E/f"audit51/decomp-musique-{head}.json",
                 rescue=E/f"audit61/rescue-musique-{head}.json")
    paths.update({str(j): E/f"audit50/shadow-musique-{head}-{j}.json" for j in range(1, 9)})
    files = {k: _raw(path) for k, path in paths.items()}
    pins = {k: sha256(v).hexdigest() for k, v in files.items()}
    if head == "R0-s1":
        need(all(pins[k] == v for k, v in ANCHOR.items()), "first full release changed")
    docs = {k: json.loads(v, object_pairs_hook=_unique) for k, v in files.items()}
    if head == "R0-s1":
        first = _raw(E/"audit61/rescue-musique-R0-s1-u6.json")
        need(sha256(first).hexdigest() == "42de7f3c406121ed8eae65cba6fd366302fecb92025e3f7eaa3cb849154ac413"
             and json.loads(first)["steps"] == docs["rescue"]["steps"][:6], "committed prefix changed")
    return docs, pins


def _receipt(head, r):
    need((r["dataset"], r["run"], r["backend"], r["caps"], r["review"]) ==
         ("musique", head, "trainer_union50", [64, 32], []), "not an accepted MuSiQue run")
    need((r["runtime"], r["dev"], r["initial"]) == (RUNTIME, DEV, INITIAL), "wrong training settings")
    need(r["rollouts"] == 512 and r["optimizer_steps"] == 64 and _natural(r["sizes"])
         and r["sizes"] > 0 and math.isfinite(r["elapsed"]) and r["elapsed"] > 0, "bad run denominator")
    need(all(_sig(r[k]) for k in ("report", "after", "union_sha256")), "missing completion hashes")
    files = r["files"]
    need(type(files) is dict and all(_sig(x) for x in files.values()), "malformed file digests")
    dest = f"adapters/clean_train/{head}/update_8/"
    ck = r["checkpoint"]
    need(set(ck) == {"adapter_config.json", "adapter_model.safetensors"} and
         all(files[dest+k] == v for k, v in ck.items()), "unbound final checkpoint")
    prefix = f"results/clean_train/{head}/"
    need(prefix+"config.json" in files and all(
        f"{prefix}update_{j}/{k}.json" in files for j in range(1, 9)
        for k in ("advantages", "scores", "summary", "rollout")), "incomplete training inventory")
    summaries = [files[f"{prefix}update_{j}/summary.json"] for j in range(1, 9)]
    need(len(set(summaries)) == 8, "repeated update")
    return summaries


def _effects(contrasts, d):
    need(set(contrasts) == set(CONTRASTS), "incomplete contrast set")
    hard, repair, interaction = (contrasts[k] for k in CONTRASTS)
    for x, upper in zip((hard, repair, interaction),
                        (d["hard_cascades"], d["repaired_cascades"], d["joint"]), strict=True):
        n, q, t, g = [x[k] for k in ("changed", "affected_questions", "affected_rollouts", "gt_1em3")]
        need(all(map(_natural, (n, q, t, g))) and g <= n <= upper
             and q <= 16 and q <= t <= min(4*q, n) and bool(t) == bool(n), "contrast coverage")
        signed, absolute = x["sum_signed"], x["sum_abs"]
        need(all(type(y) in (float, int) and math.isfinite(y) for y in (signed, absolute))
             and abs(signed) <= absolute + 1e-12 and absolute >= .001*g
             and bool(absolute) == bool(n), "invalid absolute or signed sum")
    need(math.isclose(repair["sum_signed"] - hard["sum_signed"], interaction["sum_signed"],
                      rel_tol=1e-12, abs_tol=1e-12), "signed interaction")
    need(abs(hard["changed"] - repair["changed"]) <= interaction["changed"]
         <= hard["changed"] + repair["changed"], "interaction support")
    need(d["hard_sign_flips"] <= hard["changed"] and d["repaired_sign_flips"] <= repair["changed"],
         "sign flips exceed changes")
    n = interaction["changed"]
    need(d["binary"] == 0 and d["nonbinary"] == n == d["positive"] + d["negative"]
         == d["gate_changed"] + d["gate_unchanged"], "incorrect gate or sign partition")
    for exposed, subset in (("joint_gate_change", "gate_changed"), ("joint_saved", "saved"),
                            ("joint_insertion_asymmetry", "insertions_differ")):
        need(d[subset] <= min(n, d[exposed]) and n-d[subset] <= d["joint"]-d[exposed],
             "interaction stratum exceeds source population")


def _structure(d, z):
    need(all(d[k] == z[k] for k in SHARED), "mismatched structural counts")
    need(z["fully_restored_roots"] <= z["roots_with_rescue"] <= z["joint"]
         <= d["joint"] <= z["hard_cascades"] <= z["roots"], "root bounds")
    need(z["hard_cascades"] - z["fully_restored_roots"] == d["repaired_cascades"]
         and z["roots_with_rescue"] == d["joint_saved"], "rescue accounting")
    need(z["joint"] <= z["roots_with_insertion"] <= min(z["roots"], z["inserted"])
         and d["joint"] - z["joint"] <= d["joint_insertion_asymmetry"] <= d["joint"],
         "inconsistent R0/RD insertion sets")
    need(z["deep"] <= z["hard_cascades"] and z["hard_cascades"] + z["deep"] <= z["hard_lost"]
         and z["joint"] <= z["descendants_with_insertion"] <= z["hard_lost"], "lost descendants")
    need(z["roots_with_rescue"] <= z["saved_original_descendants"]
         == z["saved_direct"] + z["saved_indirect"] <= z["descendants_with_insertion"], "saved descendants")
    need(z["saved_indirect"] <= z["saved_beyond_next"] <= z["saved_original_descendants"]
         and z["saved_direct"] >= max(z["saved_via_third_reader"], z["saved_with_root_value"]),
         "rescue route accounting")
    need(d["joint_gate_change"] <= min(d["joint"], d["any_gate_change"])
         and max(d["any_gate_change"], d["direct_score_changed"], d["recursive_score_changed"]) <= d["roots"],
         "eligibility accounting")


def _baseline(r, z):
    old, q, b = map(_counts, (r["baseline"], r["questions"], r["board_and_root"]))
    need(set(q) == set(b) == set(z) and all(0 < q[k] <= min(128, b[k]) and b[k] <= n for k, n in z.items()),
         "question or board/root incidence")
    for x, y in (("hard_cascades", "hard_lost"), ("roots_with_insertion", "inserted"),
                 ("roots_with_rescue", "saved_original_descendants"), ("joint", "descendants_with_insertion")):
        need(q[x] == q[y] and b[x] == b[y], "incidence denominators")
    need(all(old[k] == z[k] for k in ("roots", "hard_cascades", "hard_lost", "joint", "inserted",
        "descendants_with_insertion", "saved_direct", "saved_indirect")), "independent replay mismatch")
    need(old["rescued_roots"] == z["roots_with_rescue"] and old["with_insert"] == z["roots_with_insertion"]
         and old["inserted"] == old["insert_same_wave"] + old["insert_later"], "insertion counts")
    need(old["hard_lost"] == old["no_insert"] + old["descendants_with_insertion"]
         and old["descendants_with_insertion"] == sum(old[k] for k in
         ("self_only", "wrong_wave_only", "other_value", "normalized_only", "saved_direct", "saved_indirect")),
         "descendant partition")
    return {k: old[k] for k in ("no_insert", "self_only", "wrong_wave_only", "other_value",
            "normalized_only", "lost_reachable_on_new_route", "shared_children", "shared_set_changed")}


def _run(head, docs, pins):
    receipt, d, z = (docs[k] for k in ("receipt", "decomposition", "rescue"))
    summaries = _receipt(head, receipt)
    need(d["receipt"] == z["proof"] == pins["receipt"] and d["dataset"] == "musique"
         and d["head"] == z["head"] == head and z["partial"] is False and z["inputs"] == INPUT
         and z["runtime"] == RUNTIME, "stale or partial evidence")
    need(d["script"] == SCRIPTS["audit51/decompose.py"] and z["script"] == SCRIPTS["audit61/rescue.py"]
         and len(d["steps"]) == len(z["steps"]) == 8, "incomplete or changed diagnostic")
    totals, rescues = Counter(), Counter()
    effects = {k: Counter() for k in CONTRASTS}
    physical = 0
    for j, (a, b, summary) in enumerate(zip(d["steps"], z["steps"], summaries, strict=True), 1):
        x = docs[str(j)]
        need(a["shadow"] == b["shadow"] == pins[str(j)] and b["summary"] == x["source"] == summary,
             "cross-file binding")
        need(x["dataset"] == "musique" and x["head"] == head and x["step"] == a["step"] == j
             and x["training_only"] is True and x["runtime"] == RUNTIME
             and x["script"] == SCRIPTS["audit50/shadow.py"] and _sig(x["union_sha256"])
             and _natural(x["physical"]) and x["physical"] > 0, "wrong shadow")
        sc, dc, rc = map(_counts, (x["counts"], a["counts"], b["counts"]))
        need(set(sc) == {*SHARED, "hard_sign_flips", "repaired_sign_flips", "repaired_cascades"}
             and all(dc[k] == v for k, v in sc.items()), "shadow decomposition mismatch")
        _effects(x["contrasts"], dc)
        _structure(dc, rc)
        for k in CONTRASTS:
            effects[k].update(x["contrasts"][k])
        physical += x["physical"]
        totals.update(dc)
        rescues.update(rc)
        if j == 1:
            need(receipt["union_sha256"] == x["union_sha256"], "first-step union")
            first = (x["union_sha256"], x["physical"], x["counts"], x["contrasts"], a["counts"], b["counts"])
    need(dict(totals) == dict(_counts(d["totals"])) and dict(rescues) == dict(_counts(z["totals"])),
         "wrong full-run totals")
    _structure(totals, rescues)
    baseline = _baseline(z, rescues)
    return dict(
        pins={k: pins[k] for k in ("receipt", "decomposition", "rescue")},
        updates=8, optimizer_steps=64, training_questions=128, rollouts=512, teacher_sequences=physical,
        elapsed_this_attempt=receipt["elapsed"], effects=effects, baseline=baseline,
        joint_either_replay=totals.pop("joint"), joint_RD_insertion=rescues.pop("joint"),
        static_credit=totals, structural=rescues, questions=z["questions"], board_and_root=z["board_and_root"]
    ), first


def check(heads):
    need(type(heads) in (list, tuple) and heads and all(type(h) is str and
         re.fullmatch(r"(?:F-CS|S|RD|R0)-s[1-5]", h) for h in heads)
         and len(set(heads)) == len(heads), "supply distinct main arms with seed 1..5")
    need(all(sha256(_raw(ROOT/k)).hexdigest() == pin for k, pin in SCRIPTS.items()), "script drift")
    profiles, records = {}, {}
    by_seed = defaultdict(list)
    for head in sorted(heads):
        item, initial = _run(head, *_load(head))
        seed = head[-1]
        need(profiles.setdefault(seed, initial) == initial, "first-step drift at seed " + seed)
        by_seed[seed].append(head)
        records[head] = item
    return dict(runs=records, first_update={s:dict(heads=names, compared=len(names) > 1,
                complete_four_arms=len(names) == 4, union_sha256=profiles[s][0])
                for s, names in by_seed.items()}, notes=[
        "MuSiQue training only. The binary shortcut is disabled. All aliases use the board-value eligibility gate.",
        "joint_either_replay counts hard cascades where R0 or RD changes its deletion-only board.",
        "joint_RD_insertion counts hard cascades with an RD insertion. This is the joint in questions and board_and_root.",
        "Interaction is (RD minus R0) minus (S minus Card) in static credit. Gate and sign partitions condition on nonzero interaction.",
        "Source, trajectory and affected-question counts describe training exposures. Never pool as independent questions.",
        "Saved original descendants are structural retention under fixed proposals, not newly generated answers."])


if __name__ == "__main__":
    try:
        result = check(sys.argv[1:])
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit("No release: " + str(exc)) from None
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
