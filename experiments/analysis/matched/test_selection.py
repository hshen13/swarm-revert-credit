"""Offline synthetic tests for matched card selection. No study files or model calls."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection as sel


def card(key="", value="", sentence=""):
    return {"key": key, "value": value, "sentence": sentence}


def board(n):
    return [card(f"Document {i}", f"token{i}", "common") for i in range(n)]


def views(boards, query="common", item=27, seed=2):
    rows = list(sel.views(query, boards, item, seed))
    keys = [("full", 0), ("empty", 0)] + list(product(
        ("first", "recent", "random", "bm25"), (1, 2, 4, 8)))
    if [(name, cap) for name, cap, _ in rows] != keys:
        raise AssertionError("Unexpected, missing or duplicate view")
    return {(name, cap): indices for name, cap, indices in rows}


class TextOnly:
    """The selector may read the three public fields, without enumerating metadata."""
    def __init__(self, fields):
        self.fields = fields

    def __getitem__(self, key):
        if key not in ("key", "value", "sentence"):
            raise AssertionError(f"Unexpected field access: {key}")
        return self.fields[key]


class SelectionTests(unittest.TestCase):
    def test_empty_and_full_controls(self):
        for sizes in ((0, 0, 0), (0, 2, 9), (8, 0, 5), (4, 4, 0)):
            with self.subTest(sizes=sizes):
                actual = views([board(n) for n in sizes])
                self.assertEqual(actual.pop(("full", 0)), [list(range(n)) for n in sizes])
                for keep in actual.values():
                    self.assertEqual(keep, [[], [], []])

    @unittest.skipUnless(__debug__, "The production arity check uses assert")
    def test_exactly_three_boards(self):
        for count in (0, 1, 2, 4):
            with self.subTest(count=count), self.assertRaises(AssertionError):
                list(sel.views("q", [board(1) for _ in range(count)], 1, 1))

    def test_three_way_minimum_and_nested_chronological_views(self):
        # Exercise ties and every possible position of the shortest board.
        for sizes in product((1, 3, 5, 8, 11), repeat=3):
            boards = [board(n) for n in sizes]
            actual = views(boards, query="token7 token4")
            self.assertEqual(actual["empty", 0], [[], [], []])
            self.assertEqual(actual["full", 0], [list(range(n)) for n in sizes])
            for rule in ("first", "recent", "bm25", "random"):
                last = [[], [], []]
                for k in (1, 2, 4, 8):
                    m = min(k, *sizes)
                    current = actual[rule, k]
                    self.assertEqual(len(current), 3)
                    for n, before, ids in zip(sizes, last, current, strict=True):
                        self.assertEqual(len(ids), m)
                        self.assertEqual(ids, sorted(set(ids)))
                        self.assertTrue(set(before) <= set(ids) <= set(range(n)))
                        if rule == "first":
                            self.assertEqual(ids, list(range(m)))
                        if rule == "recent":
                            self.assertEqual(ids, list(range(n - m, n)))
                    last = current

    def test_latest_ranked_descending_but_displayed_in_original_order(self):
        cards = board(6)
        self.assertEqual(sel.ranks("", cards, 1, 1)["recent"], [5, 4, 3, 2, 1, 0])
        actual = views([cards, board(3), board(5)])
        self.assertEqual(actual["recent", 2], [[4, 5], [1, 2], [3, 4]])
        self.assertEqual(actual["recent", 8], [[3, 4, 5], [0, 1, 2], [2, 3, 4]])

    def test_random_priorities_are_stable_across_caps_and_boards(self):
        # Fixed test vector for SHA-256 of ASCII replay34/27/2/<position>.
        order = [0, 9, 4, 10, 1, 2, 6, 3, 5, 7, 8]
        cards = board(11)
        self.assertEqual(sel.ranks("", cards, 27, 2)["random"], order)
        self.assertEqual(sel.ranks("other", cards[:8], 27, 2)["random"],
                         [i for i in order if i < 8])
        self.assertEqual(sel.ranks("", cards, 26, 2)["random"][0], 2)
        self.assertEqual(sel.ranks("", cards, 27, 3)["random"][0], 7)
        boards = [cards, cards[::-1], [card(value="x") for _ in cards]]
        actual = views(boards)
        for k in (1, 2, 4, 8):
            self.assertEqual(actual["random", k], [sorted(order[:k])] * 3)
        self.assertEqual(actual, views(boards))

    def test_bm25_all_text_fields_length_tf_and_early_ties(self):
        docs = [card("x"), card("Planet"), card(sentence="planet planet"),
                card(value="PLANET"), card("y"), card(sentence="planet a b c d"),
                card("z"), card("w")]
        # Repeated term ranks first. Equal key/value hits tie by position.
        # The long hit precedes every zero-score document.
        rank = sel.ranks("PLANET?", docs, 1, 1)["bm25"]
        self.assertEqual(rank, [2, 1, 3, 5, 0, 4, 6, 7])
        actual = views([docs, docs[:6], docs], "planet")
        self.assertEqual(actual["bm25", 2], [[1, 2]] * 3)
        self.assertEqual(actual["bm25", 4], [[1, 2, 3, 5]] * 3)
        self.assertEqual(actual["bm25", 8], [list(range(6))] * 3)

    def test_bm25_document_frequency_is_local_and_query_terms_are_distinct(self):
        x = [card("red"), card("red"), card("red"), card("blue")]
        y = [card("blue"), card("blue"), card("blue"), card("red")]
        # Each board has a different rare term. Repeated query terms have weight one.
        actual = views([x, y, y], "red RED red red Red BLUE")
        self.assertEqual(actual["bm25", 1], [[3], [3], [3]])
        self.assertEqual(actual["bm25", 2], [[0, 3], [0, 3], [0, 3]])
        self.assertEqual(sel.words("Straße_CAFÉ: 42?"), ["strasse", "café", "42"])

    def test_zero_scores_fill_all_positions_in_order(self):
        docs = [card() for _ in range(9)]
        for query in ("", "___", "absent"):
            actual = views([docs, board(10), docs], query)
            for k in (1, 2, 4, 8):
                self.assertEqual(actual["bm25", k], [list(range(k))] * 3)
        docs[-1] = card(value="found")
        actual = views([docs, board(7), board(6)], "found")
        self.assertEqual(actual["bm25", 4][0], [0, 1, 2, 8])

    def test_no_labels_policy_identity_or_mutation(self):
        boards = [board(9), board(6)[::-1], board(7)]
        query = "token6 token2"
        expected = views(boards, query)
        guarded = [[TextOnly(c) for c in b] for b in boards]
        self.assertEqual(views(guarded, query), expected)
        annotated = [[dict(c, arm=j, label=i, answer=query, supporting=bool(i % 2),
                           em=1, reward=-i, wave=100-i, reader=i, score=i)
                      for i, c in enumerate(b)] for j, b in enumerate(boards)]
        saved = deepcopy(annotated)
        self.assertEqual(views(annotated, query), expected)
        self.assertEqual(annotated, saved)
        swapped = views(annotated[::-1], query)
        for key in expected:
            self.assertEqual(swapped[key], expected[key][::-1])


if __name__ == "__main__":
    unittest.main()
