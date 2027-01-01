"""Synthetic fixture only. Never request actual questions, labels or models."""
from copy import deepcopy
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Timer
import unittest
from unittest.mock import patch

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import checked_score80 as c
from checked_score80 import r, digest, check
r._pin(HOME/"test_readiness80.py", "74320f3a08a0bee7fc3b491fc13c47aede515687dbac2bf9bca59b0979ad6e33")
import test_readiness80 as rehearsal
r._pin(r.J/"audit67/test_postseal67.py", "3417441058455065505f3d8d5e01016e172e8ae65bf975d716a76beafe28cddd")
sys.path.insert(0, str(r.J/"audit67"))
from test_postseal67 import demonstration

EXPECTED = "b795291949f3e7b0a50db5bfbbfebd564be75960829d8a9e2f87608d6967c05a"
WRONG = "0"*64
KEYS = "plans plan seals review arms root".split()


def fixture(folder):
    _, stage = rehearsal.fixture(folder)
    old, clusters, labels = demonstration()
    pins = stage["score_pins"]
    pins.update(clusters=digest(clusters), labels=digest(labels))
    check(old["pins"] == {k:pins[k] for k in old["pins"]}, "synthetic baseline mismatch")
    stage.update(approved_score_pins=digest(pins))
    receipt = r._preflight(True, **stage)
    stage.update(approved_source=c.source(), approved_preflight=digest(receipt))
    return stage, clusters, labels


def compare(stage, clusters, labels):
    legacy = r._stream().scripted(**{k:stage[k] for k in KEYS}, pins=stage["score_pins"],
                                  load_clusters=lambda:clusters, load_labels=lambda:labels)
    events = []
    result = c._score(True, **stage, load_clusters=lambda:events.append("clusters") or clusters,
                      load_labels=lambda:events.append("labels") or labels)
    check(result == legacy and digest(result) == EXPECTED and events == ["clusters", "labels"],
          "legacy discrepancy")
    rejected = []
    try:
        c._score(True, **dict(stage, approved_preflight=WRONG),
                 load_clusters=lambda:rejected.append("clusters"), load_labels=lambda:rejected.append("labels"))
    except ValueError:
        check(not rejected, "premature access")
    else:
        raise ValueError("unapproved preflight accepted")
    return dict(simulation=True, synthetic_only=True, model_calls=0, score=digest(result),
                approved_callbacks=events, rejected_callbacks=len(rejected), legacy_equal=True, source=c.source())


class Scorer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix="score-", dir=HOME)
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name).resolve()
        cls.stage, cls.clusters, cls.labels = fixture(cls.home/"case")

    def setUp(self):
        self.calls = []
        self.stage = deepcopy(type(self).stage)
        self.loaders = dict(load_clusters=lambda:self.calls.append("clusters") or self.clusters,
                            load_labels=lambda:self.calls.append("labels") or self.labels)

    def reject(self, **altered):
        with self.assertRaises(ValueError):
            c._score(True, **dict(self.stage, **altered), **self.loaders)
        self.assertFalse(self.calls)

    def test_full_match(self):
        self.assertTrue(compare(self.stage, self.clusters, self.labels)["legacy_equal"])

    def test_all_external_approvals(self):
        for key in ("approved_source","approved_preflight","approved_evidence",
                    "approved_transfer","approved_score_pins"):
            with self.subTest(pin=key):
                self.reject(**{key:WRONG})

    def test_scripted_not_live(self):
        with self.assertRaisesRegex(ValueError,"simulation boundary"):
            c.score_live(**self.stage, **self.loaders)
        self.assertFalse(self.calls)

    def test_live_uses_public_guard(self):
        # Fail the public live check intentionally. No fake release or approval is created.
        self.stage["plan"]["simulation"] = False
        with patch.object(c, "_stamp", return_value=b"test"), \
             patch.object(r, "preflight_live", side_effect=ValueError("live check")) as gate:
            with self.assertRaisesRegex(ValueError,"live check"):
                c.score_live(**self.stage, **self.loaders)
        gate.assert_called_once()
        self.assertFalse(self.calls)

    def test_live_rejects_writable_directory_or_members(self):
        with self.assertRaisesRegex(ValueError, "read-only"):
            c._stamp(self.stage["root"], len(self.stage["seals"]), False)

    def test_wrong_ledger(self):
        self.stage["evidence"]["proof"]["effective_ledger"] = WRONG
        self.reject()

    def test_wrong_hidden_pins(self):
        for k in ("labels","clusters"):
            with self.subTest(key=k):
                self.reject(score_pins=dict(self.stage["score_pins"], **{k:WRONG}))

    def test_same_objects_order_and_detachment(self):
        gate, stream = r._preflight, r._stream()
        score = stream.scripted
        observed = {}
        def before(sim, **kw):
            receipt = gate(sim, **kw)
            self.calls.append("review")
            observed.update(kw)
            self.stage["score_pins"]["labels"] = WRONG
            self.stage["seals"].clear()
            return receipt
        def after(**kw):
            for k in KEYS:
                self.assertIs(kw[k], observed[k])
            self.assertIs(kw["pins"], observed["score_pins"])
            self.calls.append("stream")
            return score(**kw)
        with patch.object(r,"_preflight",before), patch.object(stream,"scripted",after):
            result = c._score(True, **self.stage, **self.loaders)
        self.assertEqual(digest(result), EXPECTED)
        self.assertEqual(self.calls, ["review","stream","clusters","labels"])

    def test_modified_after_gate(self):
        gate = r._preflight
        def mutate(sim, **kw):
            receipt = gate(sim, **kw)
            kw["score_pins"]["clusters"] = WRONG
            return receipt
        with patch.object(r, "_preflight", mutate):
            self.reject()

    def test_last_member_amended_between_passes(self):
        # Touch only an expendable duplicate in the temporary synthetic directory.
        stage = self.stage
        stage["root"] = copytree(stage["root"], self.home/"modified")
        stream = r._stream()
        original = stream.scripted
        def inject(**kwargs):
            p = stage["root"]/r.packet.name(len(stage["seals"])-1)
            p.write_bytes(p.read_bytes()[:-1])
            return original(**kwargs)
        with patch.object(stream, "scripted", inject):
            self.reject()

    def test_guard_just_before_first_loader(self):
        stamp = c._stamp
        n = 0
        def swapped(*args):
            nonlocal n
            n += 1
            return b"other" if n == 3 else stamp(*args)
        with patch.object(c,"_stamp",swapped):
            self.reject()
        self.assertEqual(n,3)

    def test_invalid_hidden_content_after_approval(self):
        for name, order in (("clusters",["clusters"]), ("labels",["clusters","labels"])):
            self.calls.clear()
            bad = dict(self.loaders, **{"load_"+name:lambda:self.calls.append(name) or []})
            with self.assertRaises(ValueError):
                c._score(True, **self.stage, **bad)
            self.assertEqual(self.calls, order)

    def test_isolated_child(self):
        program = """
import sys,json
sys.path.insert(0,sys.argv[1])
import checked_score80 as c
stage = json.loads(sys.stdin.readline())
events=[]
def need(kind):
    events.append(kind)
    print(kind, stage["approved_preflight"], flush=True)
    return json.loads(sys.stdin.readline())
result=c._score(True,**stage,load_clusters=lambda:need("c"),load_labels=lambda:need("y"))
bad={"guard78","export67","export70","bound","inventory66","torch","transformers","vllm","test_postseal67"}
c.check(not bad.intersection(sys.modules) and events==["c","y"],"unexpected import or order")
print(c.digest(result))
"""
        cmd = [sys.executable, "-B", "-I", "-S", "-c", program, str(HOME)]
        def wire(data):
            return json.dumps(data, default=str) + "\n"
        # No synthetic table bytes in the child until the corresponding request.
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as p:
            watchdog = Timer(90, p.kill)
            watchdog.start()
            try:
                p.stdin.write(wire(self.stage))
                p.stdin.flush()
                for name, table in (("c", self.clusters), ("y", self.labels)):
                    self.assertEqual(p.stdout.readline().strip(), name + " " + self.stage["approved_preflight"])
                    p.stdin.write(wire(table))
                    p.stdin.flush()
                out, err = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, err)
                self.assertEqual(out.strip(), EXPECTED)
            finally:
                watchdog.cancel()
                if p.poll() is None:
                    p.kill()
        failed = subprocess.run(cmd, input=wire(dict(self.stage, approved_preflight=WRONG)),
                                text=True, capture_output=True, timeout=90, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, "")
        self.assertIn("unapproved preflight", failed.stderr)


if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        with TemporaryDirectory(prefix="score-", dir=HOME) as tmp:
            print(json.dumps(compare(*fixture(Path(tmp).resolve()/"case")), sort_keys=True))
    else:
        unittest.main()
