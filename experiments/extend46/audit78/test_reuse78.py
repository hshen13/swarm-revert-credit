"""CPU-only invented A13 traces. No model calls, source questions, or labels."""
from copy import deepcopy
import unittest

import reuse78 as gate

PROTOCOLS = ("natural","fixed")


def _posted(case):
    return [z["probes"] for z in case["blob"]["proof"]["rows"] if "actual" in z["probes"]]


def _reseal(case):
    # Deliberately bypass mere file-integrity failures to test internal checks.
    blob, extra = case["blob"], case["extra"]
    for obj in (blob, extra):
        arc = obj["calls"]
        arc["sha256"] = gate._digest({k:v for k,v in arc.items() if k != "sha256"})
    blob["records_sha256"] = gate._digest(case["rows"])
    extra["base"] = case["base_seal"] = gate._digest(blob)
    case["extra_seal"] = gate._digest(extra)
    return case


class Reuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {p:gate._fixture(p,noisy=True) for p in PROTOCOLS}

    def test_conservation_after_original_replay(self):
        for p,c in self.cases.items():
            old = gate._digest(c)
            result = gate.audit(**c)
            self.assertEqual(old, gate._digest(c))
            self.assertTrue(all(type(v) is int for v in result.values()))
            self.assertEqual(result["assigned"], 64 if p=="natural" else 48)
            self.assertEqual(result["posted"], 3)
            self.assertEqual(result["calls"], 65 if p=="natural" else 61)
            self.assertEqual(result["calls"], result["base_calls"]+result["supplement_calls"])
            self.assertEqual(result["calls"], sum(result[k] for k in
                             ("native_calls","independent_probes","static_calls")))
            self.assertEqual(result["static_calls"], 6)
            self.assertEqual(result["static_reused"], 15)
            self.assertEqual(result["total_tokens"], result["prompt_tokens"]+result["completion_tokens"])

    def test_repeat_sham_and_actual_are_separate_despite_same_tokens(self):
        for c in self.cases.values():
            gate.audit(**c)
            for probes in _posted(c):
                for left,right in (("repeat","factual"), ("sham","factual"), ("actual","EWR")):
                    a,b = probes[left], probes[right]
                    self.assertEqual(a["input"], b["input"])
                    self.assertNotEqual(a["request_id"], b["request_id"])
                    self.assertNotEqual(a["answer"], b["answer"])
                self.assertEqual(probes["RD"], probes["EWR"])

    def test_extreme_aliases_pass_legacy_replay_but_fail_sharing(self):
        for p in PROTOCOLS:
            # _fixture only returns after the original two replays and budget audit.
            bad = gate._fixture(p,alias="all",noisy=True)
            probes = _posted(bad)[0]
            controls = next(r["controls"] for r in bad["extra"]["records"] if r["controls"])
            seven = [probes[k] for k in gate.STATIC] + [controls[k]["probe"] for k in gate.EXTRA]
            self.assertEqual([len({x[k] for x in seven}) for k in ("input","request","answer")],
                             [1,3,3])
            with self.assertRaisesRegex(ValueError, "same effective static input"):
                gate.audit(**bad)

    def test_supplement_only_collision_even_with_equal_outputs(self):
        for p,c in self.cases.items():
            # A tokenizer identifies just H1's new input with Card's input.
            alias = {_posted(c)[0]["Card"]["input"],c["extra"]["calls"]["groups"][0][0]["input_hash"]}
            self.assertEqual(len(alias), 2)
            bad = gate._fixture(p,alias=alias,noisy=False)
            a = _posted(bad)[0]["Card"]
            b = next(r["controls"]["H1"]["probe"] for r in bad["extra"]["records"] if r["controls"])
            self.assertEqual((a["input"],a["answer"]), (b["input"],b["answer"]))
            self.assertNotEqual(a["request"], b["request"])
            with self.assertRaisesRegex(ValueError, "same effective static input"):
                gate.audit(**bad)

    def test_reuse_is_local_to_the_given_root(self):
        c = self.cases["natural"]
        alias = {r["Card"]["input"] for r in _posted(c)[:2]}
        separate = gate._fixture("natural",alias=alias,noisy=True)
        x,y = [r["Card"] for r in _posted(separate)[:2]]
        self.assertEqual(x["input"], y["input"])
        self.assertNotEqual(x["answer"], y["answer"])
        self.assertEqual(gate.audit(**separate)["posted"], 3)

    def test_zero_posts_has_no_static_obligation(self):
        for p in PROTOCOLS:
            result = gate.audit(**gate._fixture(p,alias="all",noisy=True,empty=True))
            self.assertEqual(result["posted"]+result["static_calls"]+result["static_reused"], 0)
            self.assertEqual(result["independent_probes"], 2)
            self.assertEqual(result["supplement_calls"], 0)

    def test_reject_borrowing_live_results(self):
        for left,right in (("actual","EWR"), ("sham","factual"), ("EWR","actual"), ("repeat","factual")):
            c = deepcopy(self.cases["natural"])
            for z,row in zip(c["blob"]["proof"]["rows"],c["rows"],strict=True):
                if left != "repeat" and "actual" not in z["probes"]:
                    continue
                z["probes"][left] = z["probes"][right]
                row["answers"][left] = z["probes"][left]["answer"]
                if left != "repeat":
                    break
            with self.subTest(left=left), self.assertRaises(ValueError):
                gate.audit(**_reseal(c))

    def test_reject_live_pointer_for_one_hop(self):
        c = deepcopy(self.cases["fixed"])
        controls = next(r["controls"] for r in c["extra"]["records"] if r["controls"])
        controls["H1"].update(tape="base",key="actual")
        with self.assertRaisesRegex(ValueError, "supplement references"):
            gate.audit(**_reseal(c))

    def test_reject_budget_or_route_edits(self):
        for kind in ("per_call","total","offset","group","seed","temperature","cap","adapter",
                     "count","ceiling","lost","extra","branch"):
            c = deepcopy(self.cases["fixed"])
            blob, extra = c["blob"], c["extra"]
            call = extra["calls"]["groups"][0][0]
            if kind == "per_call":
                call["total_tokens"] += 1
            elif kind == "total":
                blob["calls"]["stats"]["completion_tokens"] -= 1
            elif kind == "offset":
                blob["proof"]["offsets"][2]["start"] -= 1
            elif kind == "count":
                extra["counts"]["reused"] += 1
            elif kind == "ceiling":
                extra["upper"]["calls"] += 1
            elif kind == "lost":
                extra["records"].pop()
            elif kind == "extra":
                extra["calls"]["groups"].append([call])
            elif kind == "branch":
                blob["proof"]["offsets"][0]["branch"] = "repeat"
            else:
                call[kind] = True if kind == "adapter" else call[kind]+1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                gate.audit(**_reseal(c))

    def test_external_seals_and_plan(self):
        c = self.cases["natural"]
        for k in ("base_seal","extra_seal"):
            with self.assertRaises(ValueError):
                gate.audit(**dict(c, **{k:"f"*64}))
        with self.assertRaises(ValueError):
            gate.audit(**dict(c,positions=c["positions"][::-1]))


if __name__ == "__main__":
    unittest.main()
