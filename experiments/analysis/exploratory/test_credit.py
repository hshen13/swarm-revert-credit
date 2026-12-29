"""Synthetic checks for credit.py. Run python -B -m unittest -v test_credit."""
from dataclasses import replace
from math import log
import unittest

if __package__:
    from . import credit
else:
    import credit


def encode(text):
    # Toy character IDs, only for these fixtures. Real traces require their tokenizer.
    if not text.startswith("ANSWER: "):
        raise ValueError("Missing answer prefix.")
    return tuple(map(ord, text))


def teacher(probability):
    """Give the last token the chosen probability and all preceding tokens mass one."""
    def callback(board, wave, ids):
        return [0.0] * (len(ids) - 1) + [log(probability)]
    return callback


founder = credit.Card(1, 0, "Mira Chen")
year = credit.Card(1, 1, "1998")
city = credit.Card(2, 2, "Kyoto", ("Mira Chen",), "Biography", "Mira Chen was born in Kyoto.")
example = credit.Trace("Where was Luma's founder born?", (founder, year, city),
                       (0, 1, None, 2), "Kyoto", 3)


def one(trace=example, policy=teacher(0.5), **options):
    return credit.training_credit([trace], ["Kyoto"], encode, policy, **options)[0]


class RoutingAndErasure(unittest.TestCase):
    def test_routing_uses_substrings_and_excludes_self_and_stale_cards(self):
        board = (credit.Card(0, 3, "stale"), credit.Card(1, 0, "York"),
                 credit.Card(1, 1, "same reader"), credit.Card(1, 2, "the"))
        found = credit.reader_triggers(board, 2, 1, ["STALE", "Yorkshire. Same reader."])
        self.assertEqual(found, ("York",))

    def test_recursive_cone_and_shared_parent(self):
        shared = credit.Card(2, 3, "Museum", ("Mira Chen", "1998"))
        dependent = credit.Card(3, 4, "Japan", ("Kyoto",))
        partially_shared = credit.Card(3, 5, "Bridge", ("Kyoto", "Museum"))
        unaffected = credit.Card(3, 6, "Other", ("Museum",))
        board = example.board + (shared, dependent, partially_shared, unaffected)
        self.assertEqual(credit.cone(board, 0), ({0, 2, 4}, {3, 5}))
        self.assertEqual(credit.cone(board, 1), ({1}, {3}))

    def test_trigger_strings_are_literal_and_must_be_from_previous_other_reader(self):
        board = (founder, replace(city, reader=0), replace(city, reader=3, triggers=()),
                 replace(city, reader=4, triggers=("MIRA CHEN",)), replace(city, wave=3))
        self.assertEqual(credit.cone(board, 0), ({0}, set()))

    def test_fresh_edits_retain_order_text_and_stopping_time(self):
        records = []

        def policy(board, wave, ids):
            records.append((board, wave))
            return teacher(0.5)(board, wave, ids)

        result = one(policy=policy)
        self.assertEqual(records, [(example.board, 3), ((year,), 3),
                                   ((founder, city), 3), ((founder, year), 3)])
        self.assertEqual(result.readers, (0.5, 0.0, 0.0, 0.5))
        self.assertEqual(result.answerer, (0.5,))

    def test_card_only_does_not_erase_the_unique_child(self):
        self.assertEqual(one(mode="card_only").readers, (0.0, 0.0, 0.0, 0.5))

    def test_pilot_card_is_context_not_a_reader_action(self):
        hint = credit.Card(0, 7, "Kyoto")
        trace = replace(example, board=(hint, year), posts=(None, 1))
        self.assertEqual(one(trace).readers, (0.0, 0.0))
        with self.assertRaises(ValueError):
            replace(trace, posts=(0, 1))

    def test_negative_credit_for_distractor(self):
        def policy(board, wave, ids):
            return teacher(0.25 if year in board else 0.75)(board, wave, ids)
        self.assertAlmostEqual(one(policy=policy).readers[1], -0.5)


class GoldScoring(unittest.TestCase):
    def test_gate_is_whole_value_em_does_not_need_a_card(self):
        sentence = replace(city, value="She was born in Kyoto.")
        trace = replace(example, board=(founder, year, sentence))
        self.assertEqual(credit.exact_match("The Kyoto!", ["kyoto"]), 1)
        self.assertEqual(credit.normalize("  THE  U.S.A., an island  "), "usa island")
        self.assertEqual(one(trace).factual, credit.Scores(0.5, 0.0))
        self.assertEqual(one(trace).answerer, (0.0,))
        self.assertEqual(one(replace(trace, board=(founder, year, replace(city, value="KYOTO!"))))
                         .factual.gated, 0.5)

    def test_ungated_changes_readers_only(self):
        trace = replace(example, board=(year,), posts=(0, None))

        def policy(board, wave, ids):
            return teacher(0.75 if board else 0.25)(board, wave, ids)

        gated = one(trace, policy)
        ungated = one(trace, policy, ungated=True)
        self.assertEqual(gated.readers, (0.0, 0.0))
        self.assertAlmostEqual(ungated.readers[0], 0.5)
        self.assertEqual(ungated.readers[1], 0.0)
        self.assertEqual(gated.answerer, ungated.answerer)
        self.assertEqual(ungated.answerer, (0.0,))

    def test_unparseable_answer_and_earlier_calls(self):
        trace = replace(example, answer=None, answer_calls=3)
        self.assertEqual(one(trace).answerer, (0.0, 0.0, -0.5))
        self.assertEqual(credit.exact_match(None, ["Kyoto"]), 0)

    def test_empty_board_still_has_ungated_score(self):
        trace = replace(example, board=(), posts=(None,), stop_wave=2)
        result = one(trace)
        self.assertEqual(result.factual, credit.Scores(0.5, 0.0))
        self.assertEqual(result.readers, (0.0,))

    def test_deduplicate_by_tokens_and_gate_on_any_compatible_alias(self):
        groups = credit.candidates(["Osaka", "Kyoto", "Kyoto"], lambda text: [10, 11])
        self.assertEqual(groups, {(10, 11): {"osaka", "kyoto"}})
        pair = credit.score((city,), 3, groups, lambda board, wave, ids: [log(0.5), log(0.25)])
        self.assertAlmostEqual(pair.ungated, 0.125)
        self.assertAlmostEqual(pair.gated, 0.125)

    def test_normalized_aliases_with_distinct_token_ids_count_separately(self):
        groups = credit.candidates(["Kyoto", "KYOTO"], encode)
        self.assertEqual(len(groups), 2)
        self.assertEqual(credit.score((city,), 3, groups, teacher(0.25)).gated, 0.5)

    def test_without_eos_prefix_overlaps_can_exceed_one(self):
        groups = credit.candidates(["New", "New York"], encode)
        board = (credit.Card(1, 0, "New"), credit.Card(1, 1, "New York"))
        prefix_length = len(encode("ANSWER: New"))

        def policy(board, wave, ids):
            terms = [0.0] * len(ids)
            terms[prefix_length - 1] = log(0.75)
            return terms

        self.assertAlmostEqual(credit.score(board, 2, groups, policy).gated, 1.5)

    def test_malformed_log_probabilities_fail(self):
        for values in ([], [float("nan")], [0.01], [0.0, 0.0]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                credit.score((), 2, {(4,): {"kyoto"}}, lambda *args: values)


class ComparisonsAndLoss(unittest.TestCase):
    def test_group_uses_three_peers_and_assigns_nonposts(self):
        empty = replace(example, board=(), posts=(None,), stop_wave=2)
        traces = [example, empty, empty, empty]
        scored = credit.training_credit(traces, ["Kyoto"], encode, teacher(0.5), mode="group")
        self.assertEqual(scored[0].readers, (0.5,) * 4)
        for result in scored[1:]:
            self.assertAlmostEqual(result.readers[0], -0.5 / 3)
        changed = credit.training_credit(traces, ["Kyoto"], encode, teacher(0.5),
                                         mode="group", ungated=True)
        self.assertTrue(all(v == 0.0 for item in changed for v in item.readers))
        self.assertEqual([c.answerer for c in changed], [c.answerer for c in scored])

    def test_group_requires_exactly_four_rollouts_on_one_question(self):
        with self.assertRaises(ValueError):
            one(mode="group")
        mixed = [example] * 3 + [replace(example, question="Other question?")]
        with self.assertRaises(ValueError):
            credit.training_credit(mixed, ["Kyoto"], encode, teacher(0.5), mode="group")

    def test_token_clipping_both_signs_sum_over_tokens_divide_by_64(self):
        before, after = [log(0.5)] * 2, [log(0.9), log(0.2)]
        self.assertAlmostEqual(credit.ppo_loss([(before, after, 1.0)]), -(1.2 + 0.4) / 64)
        self.assertAlmostEqual(credit.ppo_loss([(before, after, -1.0)]), (1.8 + 0.8) / 64)
        with self.assertRaises(ValueError):
            credit.ppo_loss([(before, after[:1], 1.0)])


if __name__ == "__main__":
    unittest.main()

