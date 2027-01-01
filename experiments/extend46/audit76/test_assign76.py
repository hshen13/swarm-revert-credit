"""Invented rows only. No model, network or benchmark files."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import assign76 as a


def frozen(name, expected):
    path = a.pin(name, expected)
    spec = importlib.util.spec_from_file_location("fixture76_"+path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


legacy = frozen("audit49/exposure.py","0a88dee632bfa43a4257af4b3ef220f3390a150fb20e3aad0098b0a8d7a147b8")
design = frozen("answer57/design.py","a05d1271a45a93a92b88bc06936c95fa3b77cb1873426bdb12de6d18ca78b69c")


class Deal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api, cls.example = a._fixture()

    def setUp(self):
        self.src, self.hidden = self.example.fixture()
        for row,n in zip(self.src["new"],(5,35),strict=True):
            row["evidence"] = [f"Cabinet {j%4}\nSome ünicode passage. Entry {j}." for j in range(n)]
        self.visible = self.release()
        self.vp = a.digest(self.visible)
        self.ledger = a.projection(self.visible,visible_pin=self.vp)
        self.pp = a.digest(self.ledger)

    def release(self):
        params = self.example.pins(self.src,self.hidden)
        report = a.blind.review(self.src,self.hidden,**params)
        return a.blind.release(self.src,self.hidden,review_pin=a.digest(report),**params)

    def run_checks(self,seq=None):
        return a.bind(self.api,self.visible,visible_pin=self.vp,projection_pin=self.pp,
                      ordinals=[0,2] if seq is None else seq)

    def test_frozen_demo(self):
        x = a.demo()
        self.assertTrue(x["synthetic_only"])
        self.assertEqual(x["checks"]["first_wave_sha256"],
                         "3c82eaf00e947ee4c22e3b1670831b791fe0920ce43119b3b9a52d46ada71d19")
        self.assertEqual(x["custody"]["documents"],43)

    def test_both_schedules_and_design(self):
        views,frame,receipt = self.run_checks()
        self.assertEqual(list(views.values()),self.visible)
        self.assertEqual(frame,[{"question":i,"cluster":i} for i in range(2)])
        self.assertEqual(receipt["model_calls"],0)
        self.assertEqual(receipt["first_wave_checks_per_schedule"],64)
        self.assertEqual(receipt["projection"],self.pp)
        pack = design.design(frame,salt="a"*64,seeds=[1,3],ordinals=[0,2],readers_per_wave=4)
        for mode in ("natural","fixed"):
            blocks = design.blocks(pack,mode,commitment_sha256=pack["commitment_sha256"])
            self.assertEqual(len(blocks),8)
        self.assertNotEqual(receipt["first_wave_sha256"],self.run_checks([0,3])[-1]["first_wave_sha256"])
        self.assertEqual(receipt,self.run_checks()[-1])

    def test_custodian_does_not_export_text_or_keys(self):
        result = a.review(self.visible,self.ledger,visible_pin=self.vp,projection_pin=self.pp)
        self.assertEqual(result,dict(questions=2,documents=40,empty_readers=11,multi_document_readers=16,
                                     repeated_title_rows=2,cross_reader_title_rows=2))
        public = json.dumps([result,self.ledger,self.run_checks()[-1]],ensure_ascii=False)
        for forbidden in ("private","Cabinet","ünicode","blind74_","slots","components","question\""):
            self.assertNotIn(forbidden,public)

    def test_renaming_invalidates_source_owners(self):
        stale = deepcopy(self.ledger)
        differences = []
        for src,row in zip(self.src["new"],stale["rows"],strict=True):
            source = self.api.TaskInput(src["id"],"T1",src["question"],tuple(src["evidence"]),())
            hands = source.policy_evidence_indices(16)
            differences.append([list(h) for h in hands] != row["hands"])
            row["hands"] = [list(h) for h in hands]
            for owner,hand in enumerate(hands):
                for i in hand:
                    row["owners"][i] = owner
        # A new ID need not change a short permutation. The longer one does change.
        self.assertEqual(differences,[False,True])
        self.assertNotEqual(a.digest(stale),self.pp)
        old_view = deepcopy(self.ledger)
        old_view["rows"][0]["view"] = a.digest(self.src["new"][0])
        with self.assertRaises(ValueError):
            a.review(self.visible,old_view,visible_pin=self.vp,projection_pin=a.digest(old_view))
        for wrong in (self.pp,a.digest(stale)):
            with self.assertRaises(ValueError):
                a.review(self.visible,stale,visible_pin=self.vp,projection_pin=wrong)
        with self.assertRaises(ValueError):
            a.bind(self.api,self.visible,visible_pin=self.vp,projection_pin=a.digest(stale),ordinals=[0])

    def test_detect_same_deal_with_changed_slot_text(self):
        original = deepcopy(self.visible)
        docs = self.visible[1]["evidence"]
        docs[0],docs[1] = docs[1],docs[0]
        with self.assertRaises(ValueError):
            self.run_checks()
        self.vp = a.digest(self.visible)
        updated = a.projection(self.visible,visible_pin=self.vp)
        self.assertEqual(self.ledger["rows"][1]["owners"],updated["rows"][1]["owners"])
        self.assertNotEqual(a.digest(updated),self.pp)
        with self.assertRaises(ValueError):
            self.run_checks()
        self.assertNotEqual(original,self.visible)

    def test_support_does_not_redraw_to_separate_owners(self):
        # Both assigned support slots deliberately belong to one reader.
        hand = self.ledger["rows"][1]["hands"][0]
        self.hidden["new"][1]["slots"] = hand[:2]
        self.assertEqual(self.release(),self.visible)
        views,_,result = self.run_checks()
        self.assertEqual(result["projection"],self.pp)
        task = a.paired.bind(self.api,views[1]).policy_input()
        self.assertEqual(task.supporting,())
        self.assertEqual(list(task.policy_evidence_indices(16)[0]),hand)
        bad = replace(task,supporting=tuple(hand[:2]))
        self.assertNotEqual(bad.policy_evidence_indices(16),task.policy_evidence_indices(16))
        def inject(*args):
            return bad
        with self.assertRaises(ValueError):
            a.bind(SimpleNamespace(**{**vars(self.api),"TaskInput":inject}),self.visible,
                   visible_pin=self.vp,projection_pin=self.pp,ordinals=[0])

    def test_no_hidden_channels(self):
        for key,data in [("supporting",[1]),("answer","unknown"),("slots",[0]),("components",[]),
                         ("cluster",1),("owners",[0]),("id","private:real")]:
            forged = deepcopy(self.visible)
            forged[0][key] = data
            with self.assertRaises(ValueError):
                a.projection(forged,visible_pin=a.digest(forged))
        with self.assertRaises(TypeError):
            a.bind(self.api,self.visible,visible_pin=self.vp,projection_pin=self.pp,ordinals=[0],hidden=self.hidden)

    def test_empty_exact_and_multi_hands(self):
        for n in (1,2,10,15,16,17,19,20,31,32,33,47):
            row = deepcopy(self.visible[0])
            row["evidence"] = [f"{'A' if j%2 else 'The'} Cabinet {j%3}.\nBody\nText {j}" for j in range(n)]
            panel = [row]
            pin = a.digest(panel)
            ledger = a.projection(panel,visible_pin=pin)
            hands = ledger["rows"][0]["hands"]
            owners = ledger["rows"][0]["owners"]
            self.assertEqual(sorted(i for h in hands for i in h),list(range(n)))
            self.assertEqual([len(h) for h in hands],[n//16+int(i<n%16) for i in range(16)])
            titles = defaultdict(set)
            for j,target in enumerate(owners):
                titles[a._title(row["evidence"][j])].add(target)
            self.assertEqual(titles,legacy.by_reader(row))
            a.bind(self.api,panel,visible_pin=pin,projection_pin=a.digest(ledger),ordinals=[5])

    def test_duplicate_docs_are_not_deduplicated(self):
        self.visible[1]["evidence"] = ["Mirror\nIdentical text."]*35
        p = a.digest(self.visible)
        d = a.projection(self.visible,visible_pin=p)
        self.assertEqual(len(d["rows"][1]["owners"]),35)
        a.bind(self.api,self.visible,visible_pin=p,projection_pin=a.digest(d),ordinals=[1])
        d["rows"][1]["hands"][0].reverse()
        with self.assertRaises(ValueError):
            a.review(self.visible,d,visible_pin=p,projection_pin=a.digest(d))

    def test_reject_wrong_reader_and_wrong_request(self):
        start = a._first
        for change in (dict(text="other"),dict(seed=0),dict(action="wave:1:reader:4"),
                       dict(system="extra"),dict(input_ids=[1,2]),dict(cap=1)):
            def tamper(api,item,ordinal,protocol):
                batch = start(api,item,ordinal,protocol)
                if protocol=="natural":
                    return batch
                return (replace(batch[0],**change),*batch[1:])
            with patch.object(a,"_first",tamper), self.assertRaises(ValueError):
                self.run_checks()

    def test_reject_malformed_schedule_and_row(self):
        for seq in ([],[0,0],[True],[-1],(0,),[1.0]):
            with self.assertRaises(ValueError):
                self.run_checks(seq)
        for doc in ("text", "\nempty", "title\n "):
            bad = deepcopy(self.visible)
            bad[0]["evidence"][0] = doc
            with self.assertRaises(ValueError):
                a.projection(bad,visible_pin=a.digest(bad))


if __name__ == "__main__":
    unittest.main()
