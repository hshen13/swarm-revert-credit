"""CPU only. Synthetic positions, scripted tokens. No real examples, scoring or engine."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import readiness80 as r
from readiness80 import digest, check
sys.path.insert(0, str(r.J / "audit75"))
r._pin(r.J / "audit75/dryrun75.py", "dd2442aa85b4b41a0102f0bbcd1bd00cc7cd4edf629dd36b70127136d4f0abfb")
import dryrun75 as d

PROOF = "969605a00a4aedf1813c42ff885264723d7e6d391b5343929f38123183189677"
LEDGER = "6696aa9bb0ee95b42337b7a806be4a84880711adc408528e0b9dcdefb9da8a61"
WRONG = "0"*64


def fixture(folder):
    u = d._capture(folder)
    # A legacy packet is independently reproducible even without guard78.
    # Reuse only this scripted fixture's private accounting and metadata.
    old = d._handoff(folder, u)
    bundle, views, roster = u["args"]
    k = u["kwargs"]
    pins = dict(source=r.source(), plans=digest(old["plans"]), plan=d.PLAN, review=d.REVIEW,
                manifest=d.MANIFEST, design=k["design_pin"], split=k["split_pin"], tickets=u["tickets_pin"])
    shared = dict(plan=u["plan"], seals=u["seals"], arms=k["arms"], review=old["review"], pins=pins)
    raw = dict(**shared, bundle=bundle, views=views, roster=roster, raw=folder/"raw",
               tickets=u["tickets"], context=None)
    evidence = r._raw(True, False, **raw)
    check(digest(evidence["proof"]) == PROOF and evidence["proof"]["effective_ledger"] == LEDGER,
          "unexpected synthetic review")
    approval = dict(evidence=evidence, approved_evidence=digest(evidence))
    out = folder/"guarded"
    out.mkdir(mode=0o700)
    transfer = r._raw(True, True, **raw, **approval, out=out)
    check(transfer["packet"] == d.PACKET and transfer["commit"] == old["pins"]["commit"],
          "canonical packet or commitment changed")
    # Fictional hashes only. No hidden tables or callbacks are supplied.
    score_pins = dict(**old["pins"], export_source=r.packet.EXPORT, scoring_source=d.stream.SCORER_PIN,
                      labels=digest("no label table"), clusters=digest("no cluster table"))
    stage = dict(**shared, **approval, plans=old["plans"], root=out, transfer=transfer,
                 score_pins=score_pins, approved_score_pins=digest(score_pins),
                 approved_transfer=digest(transfer))
    return raw, stage


def demo(stage):
    summary = r._preflight(True, **stage)
    c = summary["counts"]
    check(summary["simulation"] is True and summary["questions"] == 1
          and [c[k] for k in ("blocks", "assigned", "posted", "unposted", "uncalled", "calls")]
          == [8, 224, 8, 60, 156, 386], "synthetic counts differ")
    return dict(**summary, synthetic_only=True, model_calls=0, guard_proof=PROOF, ledger=LEDGER,
                legacy_packet_equal=True, legacy_commit_equal=True, source=r.source())


def isolated(side, **metadata):
    """Reject attempts to open the other side's software, including source hash reads."""
    if side == "raw":
        # JSON object keys are strings. Pairs preserve inventory66's integer question ids.
        metadata["views"] = list(metadata["views"].items())
    program = """
import sys,json,os
home,side = sys.argv[1:]
sys.path.insert(0, home)
excluded = (("stream71.py","postseal67.py","metrics67.py","score.py") if side == "raw"
            else ("guard78.py","reuse78.py","export70.py","export67.py","inventory66.py","bound.py"))
def veto(event, args):
    if event == "open" and os.path.basename(str(args[0])).lower() in excluded:
        raise RuntimeError("other host dependency accessed")
sys.addaudithook(veto)
import readiness80 as r
meta = json.load(sys.stdin)
if side == "raw":
    meta["views"] = dict(meta["views"])
answer = r._raw(True, False, **meta) if side == "raw" else r._preflight(True, **meta)
print(r.digest(answer))
"""
    child = subprocess.run([sys.executable, "-B", "-I", "-S", "-c", program, str(HOME), side],
                           text=True, input=json.dumps(metadata, default=str), capture_output=True,
                           timeout=90, check=False)
    check(child.returncode == 0, child.stderr)
    return child.stdout.strip()


class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix="scripted-", dir=HOME)
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name).resolve()/"case"
        cls.raw, cls.stage = fixture(cls.folder)
        cls.approved = {k:cls.stage[k] for k in ("evidence", "approved_evidence")}

    def new(self):
        out = self.folder/self._testMethodName
        out.mkdir(mode=0o700)
        return out

    def test_end_to_end(self):
        summary = demo(self.stage)
        self.assertEqual(summary["counts"]["static_calls"], 16)
        self.assertEqual(summary["counts"]["static_reused"], 40)
        self.assertEqual(summary["counts"]["supplement_calls"], 4)

    def test_separate_import_boundaries(self):
        self.assertEqual(isolated("raw", **self.raw), self.stage["approved_evidence"])
        self.assertEqual(isolated("stage", **self.stage), digest(r._preflight(True, **self.stage)))

    def test_rehearsal_rejected_by_every_real_entry(self):
        out = self.new()
        with self.assertRaisesRegex(ValueError, "simulation boundary"):
            r.review_live(**self.raw)
        with self.assertRaisesRegex(ValueError, "simulation boundary"):
            r.release_live(**self.raw, **self.approved, out=out)
        with self.assertRaisesRegex(ValueError, "simulation boundary"):
            r.preflight_live(**self.stage)
        self.assertFalse(any(out.iterdir()))

    def test_ticket_order(self):
        with self.assertRaises(ValueError):
            r._raw(True, False, **dict(self.raw, tickets=self.raw["tickets"][::-1]))

    def test_each_pin(self):
        for name in self.raw["pins"]:
            pins = dict(self.raw["pins"], **{name:WRONG})
            with self.subTest(pin=name), self.assertRaises(ValueError):
                r._preflight(True, **dict(self.stage, pins=pins))

    def test_disallow_other_roster(self):
        with self.assertRaises(ValueError):
            r._preflight(True, **dict(self.stage, arms=self.stage["arms"][::-1]))

    def test_old_canonical_alone(self):
        old = self.stage["evidence"]["proof"]["canonical"]
        with self.assertRaises(ValueError):
            r._preflight(True, **dict(self.stage, evidence=old, approved_evidence=digest(old)))

    def test_same_packet_other_ledger_never_emitted(self):
        out = self.new()
        evidence = deepcopy(self.stage["evidence"])
        evidence["proof"]["effective_ledger"] = WRONG
        with self.assertRaisesRegex(ValueError, "unapproved"):
            r._raw(True, True, **self.raw, evidence=evidence, approved_evidence=digest(evidence), out=out)
        self.assertFalse(any(out.iterdir()))

    def test_external_commitments(self):
        for name in ("approved_evidence", "approved_transfer", "approved_score_pins"):
            with self.subTest(pin=name), self.assertRaises(ValueError):
                r._preflight(True, **dict(self.stage, **{name:WRONG}))

    def test_separate_score_plan(self):
        for name in self.stage["score_pins"]:
            changed = dict(self.stage["score_pins"], **{name:WRONG})
            with self.subTest(pin=name), self.assertRaises(ValueError):
                r._preflight(True, **dict(self.stage, score_pins=changed))
            if name not in ("labels", "clusters"):
                with self.subTest(reapproved=name), self.assertRaisesRegex(ValueError, "scoring inputs"):
                    r._preflight(True, **dict(self.stage, score_pins=changed, approved_score_pins=digest(changed)))

    def test_no_mixing_approved_records(self):
        for name in ("evidence", "packet", "commit", "stream_source"):
            changed = dict(self.stage["transfer"], **{name:WRONG})
            with self.subTest(pin=name), self.assertRaises(ValueError):
                r._preflight(True, **dict(self.stage, transfer=changed, approved_transfer=digest(changed)))

    def test_crosscheck_each_schedule_even_if_totals_equal(self):
        record = deepcopy(self.stage["evidence"])
        groups = record["proof"]["protocols"]
        groups["natural"]["calls"] += 1
        groups["fixed"]["calls"] -= 1
        t = dict(self.stage["transfer"], evidence=digest(record))
        with self.assertRaisesRegex(ValueError, "effective counts"):
            r._preflight(True, **dict(self.stage, evidence=record, approved_evidence=digest(record),
                                      transfer=t, approved_transfer=digest(t)))

    def test_no_overwrite(self):
        with self.assertRaisesRegex(ValueError, "new empty"):
            r._raw(True, True, **self.raw, **self.approved, out=self.stage["root"])

    def test_late_failure_withholds_commit(self):
        out = self.new()
        original = r.custody._Reader.verify_all
        def injected(reader):
            if any(out.iterdir()):
                raise ValueError("late read failed")
            return original(reader)
        with patch.object(r.custody._Reader, "verify_all", injected):
            with self.assertRaisesRegex(ValueError, "late read failed"):
                r._raw(True, True, **self.raw, **self.approved, out=out)
        self.assertEqual(len(list(out.glob("*.json.gz"))), 8)
        self.assertFalse((out/r.packet.COMMIT).exists())


if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        with TemporaryDirectory(prefix="scripted-", dir=HOME) as tmp:
            print(json.dumps(demo(fixture(Path(tmp).resolve()/"case")[1]), sort_keys=True))
    else:
        unittest.main()
