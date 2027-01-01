"""Synthetic custodian checks only. No corpus, model, file outputs or network."""
from copy import deepcopy
from dataclasses import replace
import json
import sys
import unittest
from unittest.mock import patch

import deal77 as d


class Deal(unittest.TestCase):
    def setUp(self):
        self.config = d._example()
        self.api = self.config["api"]
        self.views = self.config["visible"]

    def deny(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            d.audit(**self.config)
        self.assertIsNone(sys.getprofile())

    def test_distinguish_owner_and_text_without_reconstructing_from_titles(self):
        # Any invocation of the old reference deal or old comparison fails.
        with patch.object(d.prior, "_project", side_effect=AssertionError), \
             patch.object(d.prior, "_deal", side_effect=AssertionError):
            summary = d.audit(**self.config)
        self.assertEqual(summary, dict(questions=2, documents=45, reader_checks=128, model_calls=0,
            duplicate_title_rows=2, duplicate_document_rows=1, changed_owner_rows=2,
            changed_owner_documents=38, changed_ordered_hands=23, changed_reader_texts=7,
            changed_hands_same_text=16, projection=self.config["projection_pin"]))
        for mark in ("private:", "Locate", "Cabinet", "Mirror", "blind74_", "owners", "slots"):
            self.assertNotIn(mark, json.dumps(summary))

    def test_original_id_change_alone_does_not_imply_change_of_deal(self):
        for pair in (self.views, self.config["source_new"]):
            for v in pair:
                v["evidence"] = v["evidence"][:1]
        vp = d.digest(self.views)
        ledger = d.prior.projection(self.views, visible_pin=vp)
        self.config.update(source_new_pin=d.digest(self.config["source_new"]), visible_pin=vp,
                           ledger=ledger, projection_pin=d.digest(ledger))
        result = d.audit(**self.config)
        self.assertEqual(result["documents"], 2)
        self.assertFalse(any(v for k,v in result.items() if k.startswith("changed_")))

    def test_changed_views_even_with_recomputed_visible_and_projection_pins(self):
        # Same titles, different texts. The authenticated source order matters.
        docs = self.views[0]["evidence"]
        docs[0], docs[3] = docs[3], docs[0]
        vp = d.digest(self.views)
        ledger = d.prior.projection(self.views, visible_pin=vp)
        self.config.update(visible_pin=vp, projection_pin=d.digest(ledger), ledger=ledger)
        self.deny("source identity")

    def test_no_source_substitution_or_metadata(self):
        first, second = self.config["source_new"]
        first["id"] = "renamed"
        self.deny("unapproved")
        first["id"] = second["id"]
        self.config["source_new_pin"] = d.digest(self.config["source_new"])
        self.deny("source identity")
        first["id"] = "private:jet"
        first["supporting"] = [0]
        self.config["source_new_pin"] = d.digest(self.config["source_new"])
        self.deny("source identity")

    def test_invalid_indices_and_positions_even_if_resealed(self):
        old = self.config["ledger"]
        for change in ("negative","out_of_range","bool","repeat","missing","within_reader",
                       "wrong_owner","cross_reader","row","view","order","extra"):
            with self.subTest(change=change):
                ledger = deepcopy(old)
                row = ledger["rows"][1]
                h, g = row["hands"][:2]
                if change == "negative":
                    h[0] = -1
                elif change == "out_of_range":
                    h[0] = 35
                elif change == "bool":
                    row["hands"][row["owners"][0]][row["hands"][row["owners"][0]].index(0)] = False
                elif change == "repeat":
                    h[0] = h[1]
                elif change == "missing":
                    h.pop()
                elif change == "within_reader":
                    h.reverse()
                elif change == "wrong_owner":
                    row["owners"][h[0]] = 9
                elif change == "cross_reader":
                    h[0],g[0] = g[0],h[0]
                    row["owners"][h[0]],row["owners"][g[0]] = 0,1
                elif change == "row":
                    row["row"] = 0
                elif change == "view":
                    row["view"] = ledger["rows"][0]["view"]
                elif change == "order":
                    ledger["rows"].reverse()
                else:
                    row["extra"] = 1
                self.config.update(ledger=ledger, projection_pin=d.digest(ledger))
                self.deny("ledger differs")

    def test_same_prompt_but_changed_native_deal_on_both_paths(self):
        # The public text checks alone cannot see this equal-text substitution.
        original = self.api.TaskInput.policy_evidence_indices
        dispatch = (self.api.episode.__code__, d.prior.paired.live._fixed._prepare.__code__)

        def substitute(self, count):
            hands = original(self, count)
            if len(self.evidence) == 35 and sys._getframe(1).f_code in dispatch:
                return hands[1:2] + hands[:1] + hands[2:]
            return hands

        with patch.object(self.api.TaskInput, "policy_evidence_indices", substitute):
            d.prior.bind(self.api, self.views, visible_pin=self.config["visible_pin"],
                         projection_pin=self.config["projection_pin"], ordinals=[0])
            self.deny("ledger differs")

    def test_fixed_schedule_only_uses_different_positions(self):
        original = self.api.TaskInput.policy_evidence_indices
        fixed = d.prior.paired.live._fixed._prepare.__code__

        def reorder(self, count):
            hands = original(self, count)
            if len(self.evidence) == 35 and sys._getframe(1).f_code is fixed:
                return (hands[0][::-1],) + hands[1:]
            return hands

        with patch.object(self.api.TaskInput, "policy_evidence_indices", reorder):
            self.deny("varies across")

    def test_extra_deal_even_if_same_indices(self):
        batch = self.api.run_batch

        def twice(engine, indexed, width):
            indexed[0][0].policy_input().policy_evidence_indices(width)
            return batch(engine, indexed, width)

        with patch.object(self.api, "run_batch", twice):
            self.deny("extra deal")

    def test_changed_positions_between_numbering_and_rendering(self):
        render = self.api.render_share

        def rotate(task, hand, lines, **kw):
            if len(hand) > 1:
                hand = hand[1:] + hand[:1]
            return render(task, hand, lines, **kw)

        with patch.dict(self.api.episode.__globals__, render_share=rotate):
            self.deny("hand substitution")

    def test_duplicate_document_wrong_sentence_provenance(self):
        sentences = self.api.sentences

        def substitute(task, hand):
            lines = sentences(task, hand)
            if len(hand) > 1:
                return (replace(lines[0], paragraph=hand[1]),) + lines[1:]
            return lines

        with patch.dict(self.api.episode.__globals__, sentences=substitute), \
             patch.object(self.api, "sentences", substitute):
            self.deny("sentence position")

    def test_rewire_equal_strings_after_rendering(self):
        native = self.api.reader_request
        first = []

        def wrong_reader(task, episode_id, wave, slot, share, *args, **kw):
            if len(task.evidence) == 35:
                if slot == 0:
                    first.append(share)
                if slot == 1:
                    self.assertEqual(first[0], share)
                    self.assertIsNot(first[0], share)
                    share = first[0]
            return native(task, episode_id, wave, slot, share, *args, **kw)

        with patch.dict(self.api.episode.__globals__, reader_request=wrong_reader):
            self.deny("reader routing")

    def test_native_bool_alias_of_zero_is_not_a_position(self):
        original = self.api.TaskInput.policy_evidence_indices
        episode = self.api.episode.__code__

        def invalid(self, count):
            hands = original(self, count)
            if sys._getframe(1).f_code is episode:
                return tuple(tuple(False if i == 0 else i for i in h) for h in hands)
            return hands

        with patch.object(self.api.TaskInput, "policy_evidence_indices", invalid):
            self.deny("invalid or repeated position")

    def test_profile_restoration_and_refusal(self):
        def previous(frame, event, value):
            pass
        sys.setprofile(previous)
        try:
            with self.assertRaisesRegex(ValueError, "unprofiled"):
                d.audit(**self.config)
            self.assertIs(sys.getprofile(), previous)
        finally:
            sys.setprofile(None)
        with patch.object(d.prior, "_first", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                d.audit(**self.config)
        self.assertIsNone(sys.getprofile())


if __name__ == "__main__":
    unittest.main()
