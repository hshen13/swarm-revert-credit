import unittest
from math import fsum
from types import SimpleNamespace

from swarm import ours_a26 as a26
from swarm.ours_a26_report import label, prediction_checks
from swarm.ours_a26_train import expected_advantages
from swarm.scoring import qa_normalize


def card(wave, reader, value):
    return {"wave": wave, "reader": reader, "key": f"Paragraph {reader}", "value": value,
            "paragraph": reader, "share": reader, "sentence": f"It says {value}."}


def write(reader, triggers, posted):
    return {"reader": reader, "triggers": triggers, "posted": posted}


def choice(wave, reader, value, p, recorded_alias=False):
    return {"card": card(wave, reader, value), "p": p, "recorded_alias": recorded_alias}


class ExpectedCreditTests(unittest.TestCase):
    def setUp(self):
        self.bridge = card(1, 0, "Bridge")
        self.peer = card(1, 1, "Peer")
        self.root = (1, 0)
        self.writes = {(1, 0): write(0, [], True), (1, 1): write(1, [], True),
                       (2, 2): write(2, ["Bridge"], False), (2, 3): write(3, ["Bridge", "Peer"], False)}

    def test_failed_woken_call_has_expected_credit_for_its_bridge(self):
        board = [self.bridge, self.peer]
        choices = {(2, 2): choice(2, 2, "Gold", .25), (2, 3): choice(2, 3, "Alias", .4)}
        positions = {a26.card_key(c): i for i, c in enumerate(board)}
        members = a26.cone_members(board, self.writes, self.root, positions, choices)
        self.assertEqual(members, {(1, 0), (2, 2)})
        subsets = list(a26.board_subsets(board, self.writes, choices, {self.root: members}, self.root))
        self.assertEqual(len(subsets), 4)
        self.assertAlmostEqual(fsum(weight for weight, _, _ in subsets), 1.)
        self.assertTrue(all(self.bridge not in without for _, _, without in subsets))
        self.assertTrue(all(any(a26.card_key(c) == (2, 3) for c in full)
                            == any(a26.card_key(c) == (2, 3) for c in without)
                            for _, full, without in subsets))

        def score(cards):
            return .8 if any(c["value"] == "Gold" for c in cards) else 0.

        terms = [(weight, score(full), score(without)) for weight, full, without in subsets]
        self.assertAlmostEqual(a26.weighted_credit([], terms), .2)

    def test_old_cones_and_no_new_wakes(self):
        late = card(3, 4, "Later")
        old2 = card(2, 2, "Old")
        board = [self.bridge, self.peer, old2, late]
        self.writes[2, 2] = write(2, ["Bridge"], True)
        self.writes[3, 4] = write(4, ["Old"], True)
        positions = {a26.card_key(c): i for i, c in enumerate(board)}
        choices = {(2, 2): choice(2, 2, "Gold", .7, True)}
        cones = {key: a26.cone_members(board, self.writes, key, positions, choices)
                 for key in (self.root, (2, 2))}
        [(weight, full, without)] = a26.board_subsets(board, self.writes, choices, cones, self.root, indicator=True)
        self.assertEqual(weight, 1.)
        self.assertEqual([c["value"] for c in full], ["Bridge", "Peer", "Gold"])
        self.assertEqual(without, [self.peer])

        # A capable reader's own output stays factual while assigning its credit.
        [(weight, full, without)] = a26.board_subsets(board, self.writes, choices, cones, (2, 2))
        self.assertEqual((weight, full, without), (1., board, [self.bridge, self.peer]))

    def test_empty_w_reuses_the_recorded_scores_without_model_queries(self):
        self.writes[1, 0]["call"] = {"action": "wave:1:reader:0", "seed": 1}
        self.writes[1, 1]["posted"] = False
        row = {"episode": "ep", "problem": "task", "waves": [
            {"wave": 1, "readers": [dict(self.writes[1, 0], reader=0)]},
            {"wave": 2, "readers": [], "board": [self.bridge]}]}
        scores = {"factual": {"ep": (.5, .5)}, "edits": [
            {"episode": "ep", "wave": 1, "reader": 0, "scores": (.1, .0)}]}
        queries, plans, data = a26.credit_queries(
            None, [row], {"task": SimpleNamespace(answers=("Bridge",))}, {}, scores, check_indicator=True)
        self.assertEqual(queries, [])
        self.assertEqual(data["ep"]["woken"], 0)
        self.assertEqual([a26.weighted_credit([], terms) for terms in plans["ep"][self.root]], [.5, .5])

    def test_gold_measurement_requires_the_exact_span_in_its_paragraph(self):
        hops = [{"aliases": {qa_normalize("Bridge")}, "paragraph": 0},
                {"aliases": {qa_normalize("Gold")}, "paragraph": 2}]
        self.assertEqual(label(self.bridge, hops), "Bridge-exact")
        self.assertEqual(label(card(1, 0, "A longer bridge answer"), hops), "Other posted")
        self.assertEqual(label(card(2, 2, "Gold"), hops), "Final-hop exact")
        self.assertEqual(label(card(2, 3, "Gold"), hops), "Other posted")

    def test_registered_near_zero_threshold_can_fail_y1(self):
        data = {"zero_rollouts": {"A": 284/512, "A_EC": .2}, "zero_bridges": {"A_EC": .15},
                "probabilities": {"All": {"difference": .02}, "Other recorded output": {"A_EC": .1}},
                "mean_credit": {"Bridge-exact": {"difference": .04}}}
        outcomes = prediction_checks(data)
        self.assertFalse(outcomes["Y1"]["passed"])
        self.assertTrue(all(outcomes[key]["passed"] for key in ("Y2", "Y3", "Y4", "Y5")))

    def test_training_uses_expected_credit_on_the_matching_calls(self):
        read = {"action": "reader", "seed": 1}
        answer = {"action": "answerer", "seed": 2}
        rows = [{"problem": "task", "episode": "ep", "waves": [
            {"readers": [{"call": read}], "answerer": answer, "answerer_samples": [answer]}]}]
        outputs = [{"episode": "ep", **answer, "recorded": .5, "expected": .5},
                   {"episode": "ep", **read, "recorded": 0., "expected": .25}]
        self.assertEqual(expected_advantages(rows, outputs), {"task": [(read, .25), (answer, .5)]})


if __name__ == "__main__":
    unittest.main()
