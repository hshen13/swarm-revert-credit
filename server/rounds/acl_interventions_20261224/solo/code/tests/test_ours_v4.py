"""CPU coverage of the I8 checks, wave boundaries, and paired intervention."""
from collections import defaultdict
from dataclasses import replace
import unittest

from swarm.ours_v4 import PRIME_PROMPTS, PROMPTS, board_text, check_card, run_item, sentences, value_verified_indices
from swarm.ours_v4_credit import comparison_credit, role_weights, task_evidence
from swarm.ours_v4_report import label_precision
from swarm.ours_v4_stage_a import injection_card, wrong_card_case
from swarm.tasks import Problem


class FakeEngine:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.batches = []

    def generate(self, requests):
        self.batches.append(requests)
        start = len(self.batches)
        return [{"text": text, "action": request.action, "seed": request.seed, "cap": request.cap,
                 "start": start, "end": start + 0.4, "sequence_end": start + 0.3,
                 "first_token_time": start + 0.1, "last_token_time": start + 0.3,
                 "prompt_tokens": 100, "cached_prompt_tokens": 0, "completion_tokens": 10}
                for request, text in zip(requests, next(self.replies), strict=True)]


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.item = Problem("fixture", "T1", "dev", "What place employs Ada?", ("Berlin",),
                            ("Ada\nAda works for Central. It is a research group.",
                             "Central\nCentral is based in Berlin.",
                             "Dora\nDora works at a school.",
                             "Eve\nEve runs a shop."), (0, 1), "private reference")

    def test_checks_and_links(self):
        task = self.item.policy_input()
        numbered = sentences(task, (0, 1))
        self.assertEqual([line.number for line in numbered], [1, 2, 3])
        earlier = {"key": "Ada", "value": "Central", "reader": 1, "wave": 1}
        response = "KEY: Central | VALUE: Berlin | S: 3"
        status, card, in_question, links = check_card(response, 0, numbered, task.question, [earlier], [])
        self.assertEqual((status, in_question, links), ("posted", False, [{"reader": 1, "wave": 1}]))
        self.assertEqual(board_text([card]), '\n\n[1] Central → Berlin: "Central is based in Berlin."')
        cases = [
            ("NONE", [], "none"), ("extra\n" + response, [], "format"),
            (response.replace("3", "4"), [], "sentence_missing"),
            (response.replace("Berlin", "Rome"), [], "value_outside_sentence"),
            (response.replace("Central", "Ada"), [], "key_outside_paragraph"),
            (response, [card], "duplicate_pair"),
            (response, [{**card, "key": "Other"}], "duplicate_reader_value"),
        ]
        for text, accepted, check in cases:
            self.assertEqual(check_card(text, 0, numbered, task.question, [], accepted)[0], check)

    def test_zero_novelty_forces_one_answerer(self):
        engine = FakeEngine([["NONE"] * 4, ["ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4, PROMPTS)
        self.assertEqual([len(batch) for batch in engine.batches], [4, 1])
        self.assertEqual(row["em"], 1)
        self.assertTrue(row["waves"][-1]["final_answerer"])
        self.assertFalse(any("private reference" in r.text for batch in engine.batches for r in batch))

    def test_prime_check_locates_in_share_order_and_uses_titles(self):
        item = replace(self.item, evidence=("Ada\nBerlin is nearby.", "Ada\nBerlin has a station."))
        task = item.policy_input()
        lines = sentences(task, (1, 0))
        previous = [{"key": "Earlier", "value": "Ada", "reader": 8, "wave": 1},
                    {"key": "Earlier", "value": "Ada Lovelace", "reader": 9, "wave": 1}]
        status, card, question_match, links = check_card(
            "KEY: Ada | VALUE: Berlin", 0, lines, task.question, previous, [], prime=True)
        self.assertEqual((status, card["sentence"], card["paragraph"]), ("posted", "Berlin has a station.", 1))
        self.assertTrue(question_match)
        self.assertEqual(links, [{"reader": 8, "wave": 1}])
        self.assertEqual(board_text([card], prime=True), '\n\n- Ada → Berlin: "Berlin has a station."')
        self.assertNotIn("sentence_number", card)
        for response, expected in (("KEY: Ada | VALUE: The ADA!", "value_equals_key"),
                                   ("KEY: Ada | VALUE: Rome", "sentence_not_located"),
                                   ("KEY: Ada | VALUE: Berlin | S: 1", "format")):
            self.assertEqual(check_card(response, 0, lines, task.question, [], [], prime=True)[0], expected)

    def test_prime_waves_send_unnumbered_evidence_and_board(self):
        hand = self.item.policy_input().policy_evidence_indices(4)
        writer = next(slot for slot, indices in enumerate(hand) if 0 in indices)
        wave1 = ["NONE"] * 4
        wave1[writer] = "KEY: Ada | VALUE: Central"
        engine = FakeEngine([wave1, ["NONE"] * 4 + ["ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4, PRIME_PROMPTS, prime=True)
        self.assertEqual(row["em"], 1)
        self.assertIn("Ada\nAda works for Central. It is a research group.", engine.batches[0][writer].text)
        self.assertNotIn("[1]", engine.batches[0][writer].text)
        self.assertNotIn(" | S:", engine.batches[0][writer].text)
        self.assertIn('- Ada → Central: "Ada works for Central."', engine.batches[1][-1].text)

    def test_value_card_uses_first_matching_sentence_and_its_paragraph(self):
        item = replace(self.item, evidence=("Other\nBerlin was founded nearby.",
                                           "Central\nBerlin is nearby. Central has a station."))
        task = item.policy_input()
        lines = sentences(task, (1, 0))
        prior = [{"value": "station", "key": "Transit", "reader": 4, "wave": 1}]
        status, card, in_question, linked = check_card(
            "VALUE: Berlin", 0, lines, "Which station is near Berlin?", prior, [], value_only=True)
        self.assertEqual((status, card["key"], card["sentence"], card["paragraph"]),
                         ("posted", "Central", "Berlin is nearby.", 1))
        self.assertTrue(in_question)
        self.assertEqual(linked, [{"reader": 4, "wave": 1}])
        for text, expected in (("VALUE: Central", "value_equals_key"), ("VALUE: ", "format"),
                               ("VALUE: Berlin | EXTRA", "format"), ("KEY: Other | VALUE: Berlin", "format"),
                               ("VALUE: Berlin\ncomment", "format"), ("NONE", "none")):
            self.assertEqual(check_card(text, 0, lines, task.question, [], [], value_only=True)[0], expected)

    def test_value_card_verification_reads_the_entire_located_paragraph(self):
        evidence = ("First\nThe final answer is Berlin.", "Next\nBerlin is nearby. The project is Central.",
                    "Unrelated\nThe project is an archive.", "Third\nCentral funded the library.")
        board = [{"reader": i, "paragraph": i, "value": value, "sentence": quote}
                 for i, (value, quote) in enumerate((("Berlin", "The final answer is Berlin."),
                                                     ("Central", "The project is Central."),
                                                     ("archive", "The project is an archive."),
                                                     ("library", "Central funded the library.")))]
        self.assertEqual(value_verified_indices(board, evidence, ("Berlin",)), {0, 1, 3})

    def test_label_precision_distinguishes_paragraph_support_and_gold_fact(self):
        hands = self.item.policy_input().policy_evidence_indices(2)
        owner, terminal = 0, 1
        supported, outside = hands[owner]
        last_paragraph = hands[terminal][0]
        paragraphs = list(self.item.evidence)
        paragraphs[supported] = "Ada\nBerlin funded Central and a School."
        paragraphs[outside] = "Dora\nDora funded an Archive."
        paragraphs[last_paragraph] = "Central\nCentral is based in Berlin."
        item = replace(self.item, evidence=tuple(paragraphs))
        board = [{"reader": reader, "paragraph": paragraph, "value": value}
                 for reader, paragraph, value in [(owner, supported, "Central"), (owner, supported, "School"),
                                                  (owner, outside, "Archive"), (terminal, last_paragraph, "Berlin")]]
        writes = [{"reader": card["reader"], "share": card["reader"], "posted": True, "card": card} for card in board]
        row = {"problem": item.id, "share_count": 2, "waves": [{"board": board, "readers": writes}]}
        gold = [{"position": "first", "paragraph": supported, "aliases": {"central"}},
                {"position": "last", "paragraph": last_paragraph, "aliases": {"berlin"}}]
        measured = label_precision([row], {item.id: item}, {item.id: gold})["by_position"]
        self.assertEqual(measured["first"]["right"], {"count": 1, "total": 2, "share": 0.5})
        self.assertEqual(measured["first"]["wrong"], {"count": 1, "total": 1, "share": 1.0})
        self.assertEqual(measured["last"]["right"], {"count": 1, "total": 1, "share": 1.0})
        self.assertIsNone(measured["middle"]["wrong"]["share"])

    def test_wave_answer_discards_concurrent_cards(self):
        hands = self.item.policy_input().policy_evidence_indices(4)
        first, last = (next(slot for slot, hand in enumerate(hands) if index in hand) for index in (0, 1))
        wave1 = ["NONE"] * 4
        wave1[first] = "KEY: Ada | VALUE: Central | S: 1"
        wave2 = ["NONE"] * 4
        wave2[last] = "KEY: Central | VALUE: Berlin | S: 1"
        engine = FakeEngine([wave1, [*wave2, "ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4, PROMPTS)
        seen = row["waves"][-1]
        self.assertEqual([len(batch) for batch in engine.batches], [4, 5])
        self.assertFalse(engine.batches[-1][-1].adapter)
        self.assertFalse(seen["readers"][last]["used"])
        self.assertFalse(seen["readers"][last]["posted"])
        self.assertEqual(seen["readers"][last]["board_key_matches"], [{"reader": first, "wave": 1}])
        self.assertEqual([card["value"] for card in seen["board"]], ["Central"])

    def test_slots_and_paired_wrong_card_seed(self):
        engine = FakeEngine([["NONE"] * 16, ["ANSWER: Berlin"]])
        run_item(engine, self.item, 16, PROMPTS, attempts=4)
        requests = engine.batches[0]
        groups = defaultdict(set)
        for request in requests:
            groups[request.text].add(request.seed)
        self.assertEqual(sorted(map(len, groups.values())), [4] * 4)
        row = run_item(FakeEngine([["NONE"] * 4, ["ANSWER: Berlin"]]), self.item, 4, PROMPTS)
        hop = {"paragraph": 1, "key": "Central", "answer": "Berlin", "aliases": {"berlin"}}
        card = {"paragraph": 1, "key": "Central", "value": "Berlin", "sentence": "Central is based in Berlin.",
                "reader": 1, "wave": 1}
        distractor = {**card, "paragraph": 2, "key": "Dora", "value": "school", "sentence": "Dora works at a school."}
        row["waves"][-1]["board_before"] = [card]
        other = {"width": 16, "waves": [{"board": [distractor]}]}
        result, request = wrong_card_case(self.item, 4, row, other, [hop], PROMPTS)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(request.seed, row["waves"][-1]["answerer"]["seed"])
        self.assertIn(board_text([distractor]).strip(), request.text)

    def test_injection_uses_the_annotated_sentence(self):
        item = Problem("injected", "T1", "dev", "Question?", ("Berlin",),
                       (*self.item.evidence, *(f"Title {i}\nSentence {i}." for i in range(12))), (0, 1))
        hops = [{"paragraph": 0, "key": "Ada", "answer": "Central"}, {"paragraph": 1, "answer": "Berlin"}]
        injected = injection_card(item, hops)
        self.assertEqual((injected["wave"], injected["key"], injected["value"], injected["sentence"]),
                         (0, "Ada", "Central", "Ada works for Central."))

    def test_credit_does_not_use_hop_annotations(self):
        hands = self.item.policy_input().policy_evidence_indices(4)
        first, last = (next(slot for slot, hand in enumerate(hands) if index in hand) for index in (0, 1))
        wave1 = ["NONE"] * 4
        wave1[first] = "KEY: Ada | VALUE: Central | S: 1"
        wave1[last] = "KEY: Central | VALUE: Berlin | S: 1"
        row = run_item(FakeEngine([wave1, ["NONE"] * 4 + ["ANSWER: Berlin"]]), self.item, 4, PROMPTS)
        samples, targets, chain = task_evidence(replace(self.item, split="train"), row)
        self.assertEqual([card["value"] for card in chain], ["Central", "Berlin"])
        self.assertEqual((samples[first].role, samples[first].correctness, samples[first].independent_label),
                         ("before_last", 1.0, True))
        self.assertEqual((samples[last].role, samples[last].correctness), ("last", 1.0))
        self.assertEqual({target.role for target in targets}, {"last", "none"})

    def test_credit_normalization_and_role_baseline(self):
        self.assertEqual(role_weights([1.0, 0.0], 1, [1.0, 1.0]), ([0.25, -0.25], 0.5))
        self.assertEqual(role_weights([1.0, 0.0], 1, [1.0, 5.0]), ([0.5, 0.0], 0.5))
        self.assertEqual(role_weights([0.0, 0.0], 0, [0.0, 0.0]), ([0.0, 0.0], 0.0))
        rows = [{"problem": "fixture", "em": em, "call": {"replicate": i}} for i, em in enumerate((0, 1, 0, 0))]
        self.assertEqual([credit for _, credit in comparison_credit(rows, "1A")["fixture"]], [-0.25, 0.75, -0.25, -0.25])


if __name__ == "__main__":
    unittest.main()
