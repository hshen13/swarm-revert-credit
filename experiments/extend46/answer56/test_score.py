"""Synthetic post-seal QA tests. No files, real questions, models or credential access."""
from copy import deepcopy
import hashlib
import json
import unittest

if __package__:
    from .score import score, digest, DRAW, BRANCHES
else:
    from score import score, digest, DRAW, BRANCHES


def canonical_digest(obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def card(wave, reader, value, key="Test Harbor"):
    return dict(wave=wave, reader=reader, share=reader, paragraph=reader,
                key=key, value=value, sentence="The manifest contains " + value + ".")


def example(protocol="natural"):
    """Two posted roots, two unposted and one uncalled. Four distinct questions."""
    plan, rows = [], []
    labels = {0: ["the REDboat", "White_ship"], 1: ["the"], 2: ["YES."], 3: ["Été"]}
    root = card(1, 2, "Zed")
    replacement = card(1, 5, "Zed")
    next_post = card(2, 6, "Coast")
    intact = [root, next_post]

    def add(q, w, r, status, structure, boards, answers):
        p = dict(question=q, rollout=0, seed=1, reader=r, wave=w, cluster=q//2, draw=0)
        plan.append(p)
        rows.append(dict({k: p[k] for k in DRAW}, status=status, structure=structure,
                         protocol=protocol, boards={k: deepcopy(v) for k, v in boards.items()},
                         answers=answers))

    add(0, 1, 2, "posted", "timely",
        dict(factual=intact, repeat=[], sham=intact, actual=[replacement, next_post],
             Card=[next_post], EWR=[], Repair=[replacement],
             R0=[replacement, next_post], RD=[replacement, next_post]),
        dict(factual="The Red-Boat!", repeat=None, sham="Blank", actual="Blank",
             Card="a WHITE_ship", EWR=None, Repair="Blank", R0="The Red-Boat!", RD="The Red-Boat!"))
    add(0, 1, 7, "unposted", "no_root", dict(factual=intact, repeat=[]),
        dict(factual="The Red-Boat!", repeat=None))
    add(1, 2, 0, "uncalled", "no_root", dict(factual=[], repeat=[]),
        dict(factual=None, repeat="The"))
    yes = [card(1, 4, "Yes")]
    add(2, 1, 4, "posted", "other",
        {b: yes if b in ("factual", "repeat", "sham") else [] for b in BRANCHES},
        {b: "YES!" for b in BRANCHES})
    add(3, 1, 3, "unposted", "no_root",
        dict(factual=[card(1, 9, "Été")], repeat=[]), dict(factual="ÉTÉ", repeat="ÉTÉ"))
    return plan, rows, labels, pins(plan, rows, protocol)


def pins(plan, records, protocol="natural"):
    # Test fixture only. Real commitments must be pinned outside of the scorer.
    return dict(plan_sha256=canonical_digest(plan), records_sha256=canonical_digest(records),
                protocol=protocol, binary_policy=True)


class TestScore(unittest.TestCase):
    def test_em_canonicalization_full_denominator_and_anonymity(self):
        for protocol in ("natural", "fixed"):
            p, r, gold, kwargs = example(protocol)
            before = digest([p, r, gold])
            self.assertEqual(kwargs["records_sha256"], digest(r))
            calls = []
            out = score(p, r, lambda: calls.append("opened") or gold, **kwargs)
            self.assertEqual(calls, ["opened"])
            self.assertEqual(digest([p, r, gold]), before)
            self.assertEqual(out["protocol"], protocol)
            self.assertEqual(out["metric"], "em")
            self.assertEqual(out["draws"], [0])
            self.assertNotIn("teacher_sync", out)
            text = json.dumps(out, ensure_ascii=False, allow_nan=False)
            for forbidden in ("Zed", "Red-Boat", "Été", "White_ship", "manifest",
                              kwargs["plan_sha256"], kwargs["records_sha256"]):
                self.assertNotIn(forbidden, text)
            bridge = out["em_bridge"]
            self.assertEqual(bridge["source_rows"], 5)
            self.assertEqual(bridge["questions"], 4)
            self.assertEqual(bridge["original_boards"], 4)
            self.assertEqual(bridge["branches"]["EWR"], dict(assigned=2, parsed=1, unparsed=1))
            self.assertEqual(bridge["branches"]["factual"], dict(assigned=5, parsed=4, unparsed=1))
            full = out["all"]
            self.assertEqual(full["statuses"], dict(posted=2, unposted=2, uncalled=1))
            self.assertEqual(full["assigned"]["support_clusters"], 2)
            self.assertEqual(full["applicable"]["questions"], 2)
            self.assertEqual(full["all_assigned"]["level.factual"], .75)
            self.assertEqual(full["all_assigned"]["level.repeat"], .75)
            self.assertEqual(full["all_assigned"]["posted"], 3/8)
            active = full["posted_only"]["draw_zero"]
            self.assertEqual(active["factual_minus_actual.EWR_minus_Card.mae"], -.5)
            self.assertEqual(active["sham_minus_actual.EWR_minus_Card.mae"], .5)
            self.assertEqual(active["level.Card"], 1)
            self.assertEqual(active["level.EWR"], .5)
            self.assertEqual(active, full["posted_only"]["loss_of_mean"])
            groups = out["postseal_alias_groups"]
            self.assertEqual(groups["no_alias"]["assigned"]["questions"], 2)
            self.assertEqual(groups["no_alias"]["posted_only"]["draw_zero"]["level.factual"], 1)
            self.assertEqual(groups["binary"]["assigned"]["questions"], 1)
            self.assertEqual(groups["alias_present"]["assigned"]["questions"], 1)
            kwargs["binary_policy"] = False
            second = score(p, r, gold, **kwargs)
            self.assertEqual(out["all"], second["all"])
            self.assertEqual(second["postseal_alias_groups"]["binary"]["assigned"]["questions"], 0)
            self.assertEqual(second["postseal_alias_groups"]["alias_present"]["assigned"]["questions"], 2)

    def test_only_nonposts_remain_in_all_assigned(self):
        p, r, gold, _ = example()
        # Independent synthetic plan with no applicable interventions.
        p, r = [p[1], p[2]], [r[1], r[2]]
        out = score(p, r, {0: gold[0], 1: gold[1]}, **pins(p, r))
        self.assertIsNone(out["all"]["posted_only"])
        self.assertEqual(out["all"]["assigned"]["questions"], 2)
        self.assertEqual(out["em_bridge"]["branches"]["actual"]["assigned"], 0)
        self.assertEqual(out["all"]["all_assigned"]["level.factual"], .5)

    def test_loader_cannot_change_the_observations(self):
        p, r, gold, kwargs = example()
        before = score(p, r, gold, **kwargs)

        def loader():
            r[0]["answers"]["EWR"] = "Redboat"
            r[0]["boards"]["factual"].clear()
            p.clear()
            return gold

        self.assertEqual(before, score(p, r, loader, **kwargs))

    def assert_blind_failure(self, p, r, kwargs):
        calls = []
        with self.assertRaises(ValueError):
            score(p, r, lambda: calls.append(True), **kwargs)
        self.assertEqual(calls, [])

    def test_tampered_hash_subset_and_schedule_fail_before_label_access(self):
        for change in ("shorter", "plan", "records", "reorder", "digest", "schedule", "policy"):
            p, r, _, kwargs = example()
            if change == "shorter":
                p.pop()
                r.pop()
            if change == "plan":
                p[0]["cluster"] = p[1]["cluster"] = 55
            if change == "records":
                r[0]["answers"]["RD"] = "New answer"
            if change == "reorder":
                p.reverse()
                r.reverse()
            if change == "digest":
                kwargs["records_sha256"] = None
            if change == "schedule":
                kwargs["protocol"] = "fixed"
            if change == "policy":
                kwargs["binary_policy"] = 1
            with self.subTest(change):
                self.assert_blind_failure(p, r, kwargs)

    def test_schema_and_pairing_fail_even_when_repinned(self):
        for change in ("short", "extra", "duplicate", "label", "answer", "gold", "bad_card",
                       "id", "mixed", "no_actual", "no_repair", "unused", "missing_root",
                       "no_root", "unassigned", "structure", "rescue", "mask", "rd", "repair",
                       "direct", "recursive", "repeat", "sham", "duplicate_card", "malformed",
                       "bad_answer", "empty", "changed_original", "draw", "ancestors", "reuse",
                       "changed_repeat", "firstwave", "unreachable"):
            p, r, _, _ = example()
            row = r[0]
            boards, answers = row["boards"], row["answers"]
            if change == "short": r.pop()
            if change == "extra": r.append(deepcopy(row))
            if change == "duplicate":
                p.append(deepcopy(p[0]))
                r.append(deepcopy(row))
            if change == "label": p[0]["gold"] = True
            if change == "answer": row["em"] = 0
            if change == "gold": boards["repeat"].append(dict(card(1, 2, "Test"), gold="marker"))
            if change == "bad_card": boards["actual"][0]["share"] = False
            if change == "id": row["question"] = False
            if change == "mixed": r[-1]["protocol"] = "fixed"
            if change == "no_actual": del answers["actual"]
            if change == "no_repair": del boards["Repair"]
            if change == "unused":
                r[1]["answers"]["actual"] = None
                r[1]["boards"]["actual"] = []
            if change == "missing_root": row["reader"] = p[0]["reader"] = 0
            if change == "no_root": r[1]["reader"] = p[1]["reader"] = 6; r[1]["wave"] = p[1]["wave"] = 2
            if change == "unassigned": r[1]["reader"] = 6
            if change == "structure": row["structure"] = "other"
            if change == "rescue": row["structure"] = "exclusive"
            if change == "mask": boards["actual"] = boards["factual"]
            if change == "rd": boards["RD"][1]["key"] = "A changed title"
            if change == "repair": boards["Repair"] = boards["RD"]
            if change == "direct": boards["Card"].clear()
            if change == "recursive": boards["EWR"] = boards["factual"]
            if change == "repeat": boards["repeat"] = [card(2, 2, "Alone")]
            if change == "sham": boards["sham"].clear()
            if change == "duplicate_card": boards["R0"].append(boards["R0"][-1])
            if change == "malformed": answers["factual"] = {"em": 1}
            if change == "bad_answer": answers["Card"] = "Alpha\nBeta"
            if change == "empty": answers["Card"] = ""
            if change == "changed_original": r[1]["answers"]["factual"] = None
            if change == "draw": p[0]["draw"] = row["draw"] = 1
            if change == "ancestors": boards["factual"][0]["ancestors"] = []
            if change == "reuse": answers["RD"] = None
            if change == "changed_repeat": r[1]["answers"]["repeat"] = "Blank"
            if change == "firstwave": p[2]["wave"] = r[2]["wave"] = 1
            if change == "unreachable": r[2]["status"] = "unposted"
            with self.subTest(change):
                self.assert_blind_failure(p, r, pins(p, r))

    def test_incomplete_labels_are_never_scored(self):
        for change in ("short", "extra", "bool", "value", "blank", "empty", "raw", "failure"):
            p, r, gold, kwargs = example()
            if change == "short": del gold[3]
            if change == "extra": gold[55] = ["New"]
            if change == "bool": gold[True] = gold.pop(1)
            if change == "value": gold[3] = [None]
            if change == "blank": gold[3] = [" "]
            if change == "empty": gold[3] = []
            if change == "raw": gold[3] = "Été"
            if change == "failure":
                def gold():
                    raise RuntimeError("raw label not for export")
            with self.subTest(change), self.assertRaises(ValueError) as caught:
                score(p, r, gold, **kwargs)
            self.assertNotIn("not for export", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
