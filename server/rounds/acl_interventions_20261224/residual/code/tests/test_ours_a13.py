"""CPU fixtures for Amendment 13 and its saved I8″ diagnosis."""
import unittest
from collections import defaultdict
from dataclasses import replace
from functools import partial
from unittest.mock import patch

from swarm import ours_a12
from swarm.ours_a13_credit import backward_set, relay_roles, task_evidence
from swarm.ours_a13_relay import TRIGGER_INSTRUCTION, frontier, reader_triggers, run_batch, run_item
from swarm.ours_a13_train import answerer_credit, injections, score_answerer_group
from swarm.ours_v3 import problems, read
from swarm.ours_v4 import VALUE_PROMPTS, check_card, episode_waves, sentences
from swarm.ours_v4_credit import verified_chain
from swarm.runtime import ROOT
from swarm.scoring import qa_normalize
from swarm.tasks import Problem

from test_ours_v4 import FakeEngine


class ReplayEngine(FakeEngine):
    def generate(self, requests):
        return [{**row, "prompt_ids": [4, 5], "completion_ids": [6, 7],
                 "sample_logprobs": [-1.0, -2.0], "temperature": 0.7}
                for row in super().generate(requests)]


class Amendment13Tests(unittest.TestCase):
    def setUp(self):
        self.evidence = (
            "Ada\nHer employer is Central, also called Station.",
            "Central\nCentral operates in Berlin near Station.",
            "Bus route\nStation serves Berlin and Harbor.",
            "Outside\nThis is another share.",
        )
        self.item = Problem("a13", "T1", "train", "Where is Ada's employer based?", ("Berlin",),
                            self.evidence, (0, 1), "hidden reference")
        self.hands = self.item.policy_input().policy_evidence_indices(4)
        self.owners = {paragraph: reader for reader, hand in enumerate(self.hands) for paragraph in hand}

    def card(self, paragraph, value, wave):
        return {"paragraph": paragraph, "key": self.evidence[paragraph].splitlines()[0],
                "value": value, "reader": self.owners[paragraph], "wave": wave}

    def test_backward_title_credit_and_text_reach(self):
        board = [self.card(0, "Central", 1), self.card(2, "Harbor", 1),
                 self.card(1, "Berlin", 2), self.card(2, "Station", 1)]
        # Station is mentioned in Central's text but is absent from its title.
        self.assertEqual(backward_set(board, self.evidence, {"berlin"}, through_title=True), {0, 2})
        self.assertEqual(backward_set(board, self.evidence, {"berlin"}, through_title=False), {0, 2, 3})
        board[0]["reader"] = board[2]["reader"]
        self.assertEqual(backward_set(board, self.evidence, {"berlin"}, through_title=True), {2})

    def test_frontier_checks_previous_wave_text_and_other_readers(self):
        evidence = self.evidence + ("Harbor\nTitle match only.", "Injected\nThis title must not activate its reader.")
        hands = ((0, 5), (1,), (2,), (3, 4))
        board = [{"wave": 1, "reader": 0, "value": "Central"},
                 {"wave": 1, "reader": 2, "value": "Harbor"},
                 {"wave": 2, "reader": 1, "value": "Berlin"},
                 {"wave": 0, "reader": 1, "value": "Injected"}]
        self.assertEqual(frontier(evidence, hands, board, 2), [1, 3])
        self.assertEqual(frontier(evidence, hands, board, 3), [2])

    def test_title_only_bridge_cannot_also_have_none_role(self):
        evidence = (*self.evidence[:1], "Central\nIts office is in Berlin.", *self.evidence[2:])
        item = replace(self.item, evidence=evidence)
        board = [self.card(0, "Central", 1), self.card(1, "Berlin", 2)]
        roles = relay_roles(item, item.policy_input(), self.hands, board)
        self.assertEqual(roles.credited, {0, 1})
        self.assertEqual(backward_set(board, evidence, roles.aliases, through_title=False), {0, 1})
        bridges = {board[i]["reader"] for i in roles.credited} - roles.last
        self.assertEqual(bridges, {self.owners[0]})
        self.assertTrue(bridges.isdisjoint(roles.none))
        self.assertIn(self.owners[3], roles.none)

    def test_injection_uses_first_posted_direct_title_predecessor(self):
        evidence = (*self.evidence[:1], "Central Station\nBerlin is near Harbor.", *self.evidence[2:])
        items = [replace(self.item, id=f"a13-injection-{i}", evidence=evidence) for i in range(4)]
        first = self.card(0, "Station", 1)
        board = [self.card(0, "Central", 0), self.card(2, "Harbor", 1), first,
                 self.card(0, "Central", 2), self.card(1, "Berlin", 2)]
        rows = [{"problem": item.id, "waves": [{"board": board}]} for item in items]
        with patch("swarm.ours_a13_train.stage_c.prior_rows", return_value=rows):
            chosen, boards = injections("qwen35_9b", 1, items)
        self.assertEqual(len(chosen), 1)
        self.assertEqual(boards, {next(iter(chosen)): {**first, "wave": 0}})

    def test_relay_precedes_first_answer_and_abstention_uses_frontier(self):
        first = ["NONE"] * 4
        first[self.owners[0]] = "VALUE: Central"
        engine = FakeEngine([first, ["VALUE: Berlin"], ["MORE"], ["VALUE: invent"],
                             ["ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4)
        self.assertEqual([[request.action for request in batch] for batch in engine.batches],
                         [[f"wave:1:reader:{i}" for i in range(4)], [f"wave:2:reader:{self.owners[1]}"],
                          ["wave:3:answerer"], [f"wave:3:reader:{self.owners[2]}"], ["wave:4:answerer"]])
        reader = engine.batches[1][0].text
        self.assertLess(reader.index("Board:"), reader.index("Your evidence:"))
        self.assertTrue(reader.startswith(engine.batches[2][0].text.split('\n\n- Central')[0]))
        self.assertTrue(row["waves"][-1]["final_answerer"])
        self.assertEqual(row["em"], 1)
        labels, targets = task_evidence(self.item, row)
        self.assertEqual([(e.wave, e.correctness) for e in labels if e.role == "bridge"], [(1, 1.0)])
        self.assertEqual([(e.wave, e.correctness) for e in labels if e.role == "last" and
                          e.write["reader"] == self.owners[1]], [(1, 0.0), (2, 1.0)])
        self.assertIn((3, 0.0), [(e.wave, e.correctness) for e in labels])
        self.assertEqual(sum(t.text == "VALUE: Berlin" for t in targets), 4)
        self.assertEqual(sum(t.text == "NONE" for t in targets), 1)

    def test_later_unlocated_value_gets_fixed_zero_in_undetermined_role(self):
        write = {"reader": self.owners[0], "posted": False,
                 "check": "sentence_not_located", "card": {"value": "invented"}}
        row = {"share_count": 4, "waves": [{"wave": 1, "readers": [write], "board": []},
                                          {"wave": 2, "readers": [write], "board": []}]}
        labels, targets = task_evidence(self.item, row)
        self.assertEqual([(e.role, e.correctness) for e in labels],
                         [("undetermined", None), ("undetermined", 0.0)])
        self.assertEqual(targets, [])

    def test_a15_prior_value_is_rejected_but_same_wave_rules_stand(self):
        task = self.item.policy_input()
        lines = sentences(task, (0, 1, 2, 3))
        prior = self.card(0, "The CENTRAL!", 0)
        args = ("VALUE: Central", self.owners[1], lines, task.question)
        options = {"value_only": True, "reject_duplicate_value": True}
        self.assertEqual(check_card(*args, [prior], [], **options)[0], "duplicate_value")
        self.assertEqual(check_card(*args, [], [prior], **options)[0], "duplicate_pair")
        prior = self.card(1, "Central", 1)
        prior["reader"] = self.owners[0]
        self.assertEqual(check_card(*args, [], [prior], **options)[0], "posted")

    def test_a15_triggers_use_the_frontier_and_include_wave_zero(self):
        central = {**self.card(0, "Central", 0), "sentence": "Her employer is Central."}
        station = {**central, "value": "Station"}
        board = [station, central, station]
        reader = self.owners[1]
        self.assertEqual(reader_triggers(self.evidence, self.hands[reader], board, reader, 1),
                         ["Station", "Central"])
        self.assertEqual(frontier(self.evidence, self.hands, board, 2), [])
        previous = [{**card, "wave": 1} for card in board]
        self.assertEqual(frontier(self.evidence, self.hands, previous, 2),
                         [r for r, hand in enumerate(self.hands)
                          if reader_triggers(self.evidence, hand, previous, r, 2)])
        responses = [["NONE"] * 4, ["ANSWER: Berlin"]]
        old, new = FakeEngine(responses.copy()), FakeEngine(responses.copy())
        run_item(old, self.item, 4, initial_board=board)
        row = run_item(new, self.item, 4, initial_board=board, triggered_relay=True)
        for r, (a, b) in enumerate(zip(old.batches[0], new.batches[0], strict=True)):
            expected = reader_triggers(self.evidence, self.hands[r], board, r, 1)
            self.assertEqual(row["waves"][0]["readers"][r]["triggers"], expected)
            if expected:
                self.assertEqual(b.text, a.text.removesuffix(VALUE_PROMPTS["reader"])
                                 + TRIGGER_INSTRUCTION.format(values="; ".join(expected)))
            else:
                self.assertEqual(a, b)

    def test_a15_last_role_alias_on_prior_board_suppresses_target(self):
        alias = self.card(1, "Berlin", 0)
        alias["sentence"] = self.evidence[1].splitlines()[1]
        values = ["NONE"] * 4
        values[self.owners[1]] = "VALUE: Berlin"
        row = run_item(FakeEngine([values, ["ANSWER: Berlin"]]), self.item, 4,
                       initial_board=[alias], triggered_relay=True)
        labels, targets = task_evidence(self.item, row, triggered_relay=True)
        output = next(e for e in labels if e.write["reader"] == self.owners[1])
        self.assertEqual((output.role, output.write["check"], output.correctness),
                         ("last", "duplicate_value", 0.0))
        self.assertFalse(any(t.role == "last" for t in targets))

    def test_a15_undetermined_outputs_never_enter_training_baselines(self):
        write = {"reader": self.owners[0], "posted": False,
                 "check": "sentence_not_located", "card": {"value": "invented"},
                 "call": {"completion_ids": [1]}}
        row = {"problem": self.item.id, "share_count": 4, "waves": [
            {"wave": n, "readers": [write], "board_before": [], "board": []} for n in (1, 2)]}
        evidence_for = partial(task_evidence, triggered_relay=True)
        labels, _ = evidence_for(self.item, row)
        self.assertEqual([e.correctness for e in labels], [None, 0.0])
        with (patch.object(ours_a12.stage_c, "train_items", return_value=[self.item]),
              patch.object(ours_a12.stage_c, "fit_critic") as fit):
            sampled, targets, critic = ours_a12.stage_c.o_evidence(
                "qwen35_9b", 1, [row], None, arm="P", evidence_for=evidence_for,
                fill_unlabelled=False)
        self.assertFalse(sampled or targets or critic)
        fit.assert_not_called()

    def test_empty_frontier_goes_directly_to_final_answerer(self):
        engine = FakeEngine([["NONE"] * 4, ["ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4)
        self.assertEqual([len(batch) for batch in engine.batches], [4, 1])
        self.assertTrue(row["waves"][-1]["final_answerer"])
        self.assertEqual(row["em"], 1)

    def test_wave1_only_keeps_first_wave_and_skips_a_nonempty_frontier(self):
        readers = ["NONE"] * 4
        readers[self.owners[0]] = "VALUE: Central"
        full = FakeEngine([readers, ["VALUE: Berlin"], ["ANSWER: Berlin"]])
        short = FakeEngine([readers, ["ANSWER: Rome"]])
        full_row = run_item(full, self.item, 4, triggered_relay=True, train_answerer=True)
        short_row = run_item(short, self.item, 4, triggered_relay=True, train_answerer=True, wave1_only=True)
        self.assertEqual(full.batches[0], short.batches[0])
        self.assertGreater(len(full.batches), len(short.batches))
        self.assertEqual(short_row["waves"][-1]["board"], full_row["waves"][0]["board"])
        self.assertTrue(short_row["waves"][-1]["final_answerer"])
        answerer, = short.batches[1]
        self.assertEqual(answerer.action, "wave:2:answerer")
        self.assertTrue(answerer.adapter)
        self.assertIn(VALUE_PROMPTS["final"], answerer.text)

    def test_oa_uses_existing_seed_for_sample_zero_and_one_sample_for_eval(self):
        readers = ["NONE"] * 4
        base = FakeEngine([readers, ["ANSWER: Berlin"]])
        run_item(base, self.item, 4)
        training = ReplayEngine([readers, ["ANSWER: Berlin", "ANSWER: Rome", "MORE", "NONE"]])
        row = run_item(training, self.item, 4, train_answerer=True, replay=True)
        group = training.batches[-1]
        self.assertEqual(group[0], replace(base.batches[-1][0], adapter=True, logprobs=0))
        self.assertEqual(len({request.seed for request in group}), 4)
        self.assertEqual({r.text for r in group}, {group[0].text})
        self.assertTrue(all(r.adapter and r.logprobs == 0 for r in group))
        self.assertEqual(row["answer"], "Berlin")
        self.assertEqual(row["waves"][-1]["answerer_samples"][0]["seed"], group[0].seed)

        evaluation = FakeEngine([readers, ["ANSWER: Berlin"]])
        row = run_item(evaluation, self.item, 4, train_answerer=True)
        self.assertEqual(evaluation.batches[-1], [replace(base.batches[-1][0], adapter=True)])
        self.assertNotIn("answerer_samples", row["waves"][-1])

    def test_oa_groups_only_train_more_on_an_observed_continuation(self):
        def group(final, em, texts):
            wave = {"final_answerer": final, "answerer_samples": [{"text": text} for text in texts]}
            score_answerer_group(self.item, em, wave)
            return [(call["reward"], call["advantage"]) for call in wave["answerer_samples"]]

        self.assertEqual(group(False, 1, ["ANSWER: Berlin", "MORE", "ANSWER: Rome", " MORE "]),
                         [(1.0, 0.5), (None, None), (0.0, -0.5), (None, None)])
        self.assertEqual(group(False, 1, ["MORE", "ANSWER: Rome", "MORE", "ANSWER: Berlin"]),
                         [(1, 0.25), (0.0, -0.75), (1, 0.25), (1.0, 0.25)])
        self.assertEqual(group(True, 0, ["MORE", "non-answer", "ANSWER: Berlin", "ANSWER: Rome"]),
                         [(0.0, -0.25), (0.0, -0.25), (1.0, 0.75), (0.0, -0.25)])

    def test_oa_malformed_sample_zero_ends_rollout_and_keeps_zero_reward(self):
        first = ["NONE"] * 4
        first[self.owners[0]] = "VALUE: Central"
        engine = ReplayEngine([first, ["VALUE: Berlin"], ["invalid", "MORE", "ANSWER: Rome", "ANSWER:"]])
        row = run_item(engine, self.item, 4, train_answerer=True, replay=True)
        wave = row["waves"][-1]
        score_answerer_group(self.item, row["em"], wave)
        self.assertFalse(wave["final_answerer"])
        self.assertEqual(len(engine.batches), 3)
        self.assertIsNone(row["answer"])
        self.assertEqual(row["em"], 0)
        self.assertEqual([call["reward"] for call in wave["answerer_samples"]], [0.0, None, 0.0, 0.0])
        actions, stats = answerer_credit([row])
        self.assertEqual(actions, [])
        self.assertEqual((stats["kept"], stats["positive_mass"], stats["malformed"]), (3, 0, 2))

    def test_oa_answerer_actions_reach_loss_replay_and_vllm_comparison(self):
        import torch

        final = ["ANSWER: Berlin", "ANSWER: Rome", "MORE", "NONE"]
        engine = ReplayEngine([["NONE"] * 16, final * 4])
        indexed = [(replace(self.item, id=f"oa:{n}"), 0, {"train_answerer": True, "replay": True})
                   for n in range(4)]
        rows = run_batch(engine, indexed, 4)
        for (item, _, _), row in zip(indexed, rows, strict=True):
            score_answerer_group(item, row["em"], row["waves"][-1])
        expected, stats = answerer_credit(rows)
        self.assertEqual(stats["kept"], 16)
        self.assertEqual(stats["positive_mass"], 4)
        self.assertEqual(stats["malformed"], 8)
        self.assertEqual(stats["distinct_outputs_per_call"], [4] * 4)
        self.assertEqual([weight for _, _, weight in expected[:4]], [0.1875, -0.0625, -0.0625, -0.0625])

        def replay(_policy, batch, _pad, _padding):
            return torch.zeros((len(batch), 2)), torch.ones((len(batch), 2), dtype=torch.bool)

        engine.tokenizer = None
        with (patch.object(ours_a12, "STAGE_D", True),
              patch.object(ours_a12.stage_c, "o_evidence", return_value=(defaultdict(list), defaultdict(list), {})),
              patch.object(ours_a12, "replay", side_effect=replay),
              patch.object(ours_a12, "score_norms", side_effect=lambda _, batch, *_args: [3.0] * len(batch))):
            actions, old, delta, roles, _, _ = ours_a12.old_policy(None, engine, "qwen35_9b", "OA", 1, rows, 0, "left")
        self.assertEqual([action for shard in ours_a12.minibatches(rows, actions) for action in shard[1]],
                         [(call, weight) for _, call, weight in expected])
        self.assertTrue(all(old[id(call)].numel() == 2 for _, call, _ in expected))
        self.assertEqual(delta["answerer"]["tokens"], 32)
        self.assertEqual(delta["answerer"]["mean"], 1.5)
        self.assertEqual(roles["answerer"]["mean_grad_norm_sq"], 3.0)

    def test_cap_forces_final_answerer_after_four_reader_waves(self):
        item = replace(self.item, evidence=("First\nStart leads Central.", "Central depot\nCentral connects Delta.",
                                           "Delta place\nDelta connects Echo.", "Echo site\nEcho leads Berlin."))
        first = ["NONE"] * 4
        first[self.owners[0]] = "VALUE: Central"
        engine = FakeEngine([first, ["VALUE: Delta"], ["MORE"], ["VALUE: Echo"],
                             ["MORE"], ["VALUE: Berlin"], ["ANSWER: Berlin"]])
        row = run_item(engine, item, 4)
        self.assertEqual([batch[0].action for batch in engine.batches if not batch[0].adapter],
                         ["wave:3:answerer", "wave:4:answerer", "wave:5:answerer"])
        self.assertEqual(sum(bool(wave["readers"]) for wave in row["waves"]), 4)
        self.assertTrue(row["waves"][-1]["final_answerer"])

    def test_batch_does_not_mix_reader_and_answerer_requests(self):
        empty = ["NONE"] * 4
        first = empty.copy()
        first[self.owners[0]] = "VALUE: Central"
        engine = FakeEngine([empty + first, ["ANSWER: Berlin"], ["VALUE: Berlin"], ["ANSWER: Berlin"]])
        rows = run_batch(engine, [(self.item, 0, {}), (self.item, 1, {})], 4)
        self.assertEqual([[r.adapter for r in batch] for batch in engine.batches],
                         [[True] * 8, [False], [True], [False]])
        self.assertEqual([row["replicate"] for row in rows], [0, 1])

    def test_update_zero_records_token_ids_without_requesting_logprobs(self):
        class TokenEngine(FakeEngine):
            def generate(self, requests):
                return [{**row, "prompt_ids": [4, 5], "completion_ids": [6]}
                        for row in super().generate(requests)]

        engine = TokenEngine([["NONE"] * 4, ["ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4, record_ids=True)
        self.assertTrue(all(request.logprobs is None for batch in engine.batches for request in batch))
        call = row["waves"][0]["readers"][0]["call"]
        self.assertEqual((call["prompt_ids"], call["completion_ids"]), ([4, 5], [6]))
        self.assertNotIn("sample_logprobs", call)

    def test_serial_control_asks_before_wave_two_and_keeps_legacy_prompt(self):
        first = ["NONE"] * 4
        first[self.owners[0]] = "VALUE: Central"
        engine = FakeEngine([first, ["MORE"], ["NONE"] * 4, ["ANSWER: Berlin"]])
        row = run_item(engine, self.item, 4, serial_control=True)
        self.assertEqual([len(batch) for batch in engine.batches], [4, 1, 4, 1])
        self.assertEqual(engine.batches[1][0].action, "wave:2:answerer")
        reader = engine.batches[2][0].text
        self.assertLess(reader.index("Your evidence:"), reader.index("Board:"))
        self.assertTrue(row["waves"][-1]["final_answerer"])
        self.assertEqual(row["em"], 1)
        old = episode_waves(self.item, 4, VALUE_PROMPTS, value_only=True)
        self.assertEqual(next(old), engine.batches[0])
        old_wave_two = old.send([write["call"] for write in row["waves"][0]["readers"]])
        self.assertEqual(old_wave_two[:-1], engine.batches[2])
        self.assertEqual(old_wave_two[-1:], engine.batches[1])
        old.close()

    def test_serial_control_only_runs_readers_after_more(self):
        first = ["NONE"] * 4
        first[self.owners[0]] = "VALUE: Central"
        engine = FakeEngine([first, ["I need more evidence."]])
        row = run_item(engine, self.item, 4, serial_control=True)
        self.assertEqual([len(batch) for batch in engine.batches], [4, 1])
        self.assertFalse(row["parsable"])
        self.assertEqual(row["em"], 0)

    def test_old_chain_is_empty_on_all_50_update_four_outputs(self):
        dest = ROOT / "results/train_a12_restart/qwen35_9b/O/evaluation_4/ungated"
        items = problems()
        self.assertEqual(len(items), 50)
        for item in items:
            with self.subTest(problem=item.id):
                row = read(dest / f"{item.id.replace(':', '_')}.json")
                task = item.policy_input()
                board = row["waves"][-1]["board"]
                aliases = {qa_normalize(alias) for alias in item.answers} - {""}
                hands = task.policy_evidence_indices(row["width"])
                last = {slot for slot, hand in enumerate(hands) if any(
                    alias in qa_normalize("\n".join(task.evidence[i] for i in hand)) for alias in aliases)}
                terminals = [i for i, card in enumerate(board) if card["reader"] in last and
                             qa_normalize(card["value"]) in aliases]
                self.assertEqual(verified_chain(board, task.question, terminals, task.evidence), ())


if __name__ == "__main__":
    unittest.main()
