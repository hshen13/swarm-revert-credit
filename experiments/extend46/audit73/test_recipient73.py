"""Run python -B test_recipient73.py. Synthetic software checks only.

The stand-in byte counter exercises control flow. It says nothing about the
actual rendered lengths of any tokenizer or any model's use of board content.
"""
from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

import recipient73 as m


def fake_length(q):
    return len((q.system + q.text).encode())


def parse(q):
    # Unlike the native parser, allow the two pointers to disagree.
    question, rest = q.text.split(m.BOARD)
    board, rest = rest.split(m.LOCAL)
    doc, rest = rest.split(m.START)
    cue = rest.removesuffix(m.END)
    prefix, tail = board.rsplit(m.ARROW, 1)
    pointer, citation = tail.split(': "')
    return question, prefix, citation, doc, pointer, cue


class Recipient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = m.development(length=fake_length)
        cls.native = next(iter(cls.groups.values()))["native"]

    def test_reference_and_roster(self):
        # This independent cross-check uses the older synthetic harness only
        # as a read-only text reference. Its scoring keys never enter triplet.
        references = [(role, row["native"]) for role, row in m.balanced72.produce()[0]]
        actual = [("mediator" if k[-1] == 2 else "terminal", q.text)
                  for k, panel in self.groups.items() for q in panel["native"]]
        self.assertEqual(actual, references)
        self.assertEqual(len(actual), 432)
        counts = Counter((key[0], key[1], key[-1]) for key in self.groups)
        self.assertEqual(len(counts), 8)
        self.assertEqual(set(counts.values()), {18})

    def test_orthogonality_and_scripted_readers(self):
        outcomes = Counter()
        for key, panel in self.groups.items():
            native, cells = panel["native"], panel["cells"]
            first = native[0]
            lead, _, doc, _, _, table = m.r.split(first.text)
            keys = tuple(table)
            self.assertEqual(set(m.r.split(q.text)[3] for q in native), set(keys))
            self.assertEqual(len({q.text for row in cells for q in row}), 9)
            histories = set()
            for i, row in enumerate(cells):
                for j, q in enumerate(row):
                    self.assertEqual(replace(q, text=first.text), first)
                    self.assertEqual(fake_length(q), panel["length"])
                    self.assertNotIn("[MASK]", q.text)
                    question, prefix, citation, evidence, a, b = parse(q)
                    self.assertEqual((question, evidence), (lead, doc))
                    self.assertEqual((a, b), (keys[i], keys[j]))
                    self.assertEqual((prefix + citation).count("Bopado"), 1 if key[-1] == 2 else 4)
                    self.assertFalse(any(x in prefix + citation for x in table))
                    histories.add((prefix, citation))
                    # A visible-board lookup and an instruction-only lookup
                    # must switch along opposite axes, regardless of truth.
                    left = m.r.respond(q, "board_lookup")
                    right = m.r.respond(q, "instruction_lookup")
                    self.assertEqual((left, right), ("VALUE: " + table[a], "VALUE: " + table[b]))
                    outcomes[left == right] += 1
                    self.assertEqual(m.r.respond(q, "citation_lookup"), "NONE")
            self.assertEqual(len(histories), 1)
            self.assertEqual(m.triplet(reversed(native), length=fake_length)["cells"], cells)
        self.assertEqual(outcomes, {True: 432, False: 864})

    def test_reject_invalid_rotation_and_metadata(self):
        a, b, c = self.native
        for bad in ((a, b), (a, b, b), (a, a, a), (a, b, c, c)):
            with self.assertRaises(ValueError):
                m.triplet(bad, length=fake_length)
        for edit in (dict(seed=b.seed + 1), dict(cap=b.cap + 1), dict(system="changed"),
                     dict(adapter=False), dict(temperature=0.1), dict(input_ids=[1]),
                     dict(text=b.text.replace("Board:", "Board!")),
                     dict(text=b.text.replace("Which", "Where")),
                     dict(text=b.text.replace(m.START + m.r.split(b.text)[3], m.START + "Bopado"))):
            with self.subTest(edit=tuple(edit)), self.assertRaises(ValueError):
                m.triplet((a, replace(b, **edit), c), length=fake_length)

    def test_no_access_to_key(self):
        # The fixture function normally also returns a key. Give the production
        # path an opaque sentinel in place of that key, without any usable fields.
        make = m.fixture.make
        def without_key(*args, **kwargs):
            return make(*args, **kwargs)[0], object()
        with patch.object(m.fixture, "make", without_key):
            self.assertEqual(m.development(length=fake_length), self.groups)

    def test_reject_mismatch_and_bad_counter(self):
        for x in (False, True, 0, -1, 1.5, None):
            with self.subTest(value=x), self.assertRaises(ValueError):
                m.triplet(self.native, length=lambda q: x)
        for index in range(12):
            calls = iter(range(12))
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                m.triplet(self.native, length=lambda q: fake_length(q) + int(next(calls) == index))

    def test_last_mismatch_is_fatal(self):
        seen = 0
        def unequal(q):
            nonlocal seen
            seen += 1
            return fake_length(q) + int(seen == 1728)
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            m.development(length=unequal)
        self.assertEqual(seen, 1728)


if __name__ == "__main__":
    unittest.main()
