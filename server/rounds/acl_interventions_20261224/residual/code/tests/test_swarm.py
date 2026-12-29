"""CPU tests for the experimental paths that do not require model weights."""
from collections import Counter
from dataclasses import replace
from itertools import count
import re
import json
import unittest

from swarm.credit import Post, RoundSubset, continue_round_subsets, counterfactuals, judge_posts, rubric_values
from swarm.derived_credit import BoardCosts, CreditFeatures, CreditFit, DerivedCalibration, fit_credit
from swarm.derived_judge import candidate_rounds, judge_boards, judge_inventory, judge_rounds, observed_boards
from swarm.episodes import Settings, distinct_outputs, run, vote, vote_ties
from swarm.information import Bootstrap, estimate
from swarm.rewards import Calibration, calibrated_rewards, lead_rewards, maporl_rewards, mappa_rewards
from swarm.rubric_policy import DerivedBoardPolicy, RubricPolicy
from swarm.scoring import boxed, parse, score, score_problem
from swarm.tasks import Problem, load_problems
from swarm.train_rollout import rollout
from swarm.training import Action, advantages, ppo_loss, update_running_stats


class Backend:
    def __init__(self):
        self.batches = []
        self.counter = count(1)

    def generate(self, requests, sequential=False, temperature=0.7):
        if not requests:
            return []
        self.batches.append((sequential, list(requests)))
        batch = len(self.batches)
        return [self.complete(r, batch) for r in requests]

    def complete(self, request, batch):
        action = request.action
        if action.startswith("runtime:"):
            action = action.removeprefix("runtime:")
        prefix = action.split(":")[0]
        if prefix == "plan":
            text = "Worker 1: Find the evidence.\nWorker 2: Check the reasoning."
        elif prefix == "U4_design":
            text = '["a", "b", "c", "d", "e", "f"]'
        elif prefix in ("U3", "U4"):
            text = "[true, false, false, true, true, true]"
        elif prefix == "U5":
            text = "[1, 2, 3, 4]"
        elif prefix in ("U6p", "U6r"):
            text = '[{"claim": "a", "correct": true, "new": true, "used": true}]'
        elif prefix == "U2":
            text = "true"
        elif prefix == "U1":
            text = "7"
        else:
            text = "Answer: Paris"
        return {"problem": request.problem, "episode": request.episode, "action": request.action,
                "text": text, "seed": request.seed,
                "cap": request.cap, "thinking": request.thinking, "adapter": request.adapter,
                "temperature": request.temperature if request.temperature is not None else 0.7,
                "prompt_ids": request.input_ids if request.input_ids is not None else list(request.text.encode()),
                "completion_ids": [next(self.counter)],
                "completion_tokens": 1, "prompt_tokens": 10, "cached_prompt_tokens": 0,
                "wall_seconds": 0.5, "gpu_seconds": 0.5, "start": batch, "end": batch + 0.5}


class DerivedBackend(Backend):
    def input_ids(self, request):
        return list(request.text.encode())

    def complete(self, request, batch):
        row = super().complete(request, batch)
        action = request.action.removeprefix("runtime:")
        if action.startswith("derived:probability:"):
            row["text"] = "0.9" if "Round 1, agent 1:" in request.text else "0.4"
        elif action.startswith("derived:claims:"):
            candidates = request.text.split("Candidate posts:")[1]
            slots = [int(slot) for slot in re.findall(r"Round \d+, agent (\d+):", candidates)]
            row["text"] = json.dumps({str(slot): [{"claim": "Claim", "correct": True, "new": True, "needed": True,
                                                  "repeated": slot != min(slots),
                                                  "inventory_ids": [1] if "Needed-claim inventory:" in request.text else []}]
                                      for slot in slots})
        elif action.startswith("derived:overall:"):
            row["text"] = "7"
        elif action == "derived:inventory":
            row["text"] = '["Claim", "Another claim"]'
        row["finish"] = "stop"
        return row


class SwarmTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem("fixture", "T1", "dev", "What is the answer?", ("Paris",),
                               tuple(f"evidence {i}" for i in range(12)), (1, 6, 11), "private solution")

    def test_evidence_and_reference_isolation(self):
        task = self.problem.policy_input()
        self.assertFalse(hasattr(task, "reference"))
        hands = task.policy_evidence(4)
        self.assertGreaterEqual(sum("evidence 6" in hand or "evidence 11" in hand or
                                    "evidence 1" in hand.splitlines() for hand in hands), 2)
        backend = Backend()
        run(backend, [task], Settings("I5", placement="b"))
        self.assertTrue(all("Your evidence" in req.text for req in backend.batches[0][1]))
        self.assertTrue(all("Your evidence" not in req.text for req in backend.batches[1][1]))
        self.assertTrue(all("private solution" not in req.text for _, rows in backend.batches for req in rows))
        self.assertTrue(all("Round 1" not in req.text for req in backend.batches[0][1]))
        self.assertTrue(all("Round 1" in req.text for req in backend.batches[1][1]))

    def test_inference_arms(self):
        expected = {"I0": 1, "I0-think": 1, "I0-think-long": 1, "I0-share": 4, "I1": 13, "I1-tok": 3, "I2": 12, "I3": 10,
                    "I4": 3, "I5": 13, "I5-nc": 13}
        for arm, n in expected.items():
            with self.subTest(arm=arm):
                backend = Backend()
                settings = Settings(arm, think_cap=100, engine="E0", vote_samples=3)
                result = run(backend, [self.problem.policy_input()], settings)
                self.assertEqual(len(result[0].calls), n)
                if arm == "I0-share":
                    self.assertEqual(result[0].share_answers, ("Paris",) * 4)
                    self.assertEqual(len({req.text for req in backend.batches[0][1]}), 4)
                else:
                    self.assertEqual(result[0].answer, "Paris")
                self.assertTrue(all(sequential for sequential, _ in backend.batches))
                if arm == "I1":
                    self.assertEqual(distinct_outputs(result)["fixture"]["sample"], 13)
                if arm == "I0-think-long":
                    self.assertEqual(backend.batches[0][1][0].cap, 8192)
                    self.assertTrue(backend.batches[0][1][0].thinking)
                if arm == "I5-nc":
                    round_two = backend.batches[1][1]
                    self.assertTrue(all(req.text.count("Round 1, agent ") == 1 for req in round_two))

    def test_fixed_sample_count_and_first_tie(self):
        texts = ["Answer: Paris", "Answer: London", "Answer: London", "Answer: Paris"]
        self.assertEqual(vote(texts, "T1"), "Paris")
        self.assertEqual(vote(texts[1:] + texts[:1], "T1"), "London")
        self.assertEqual(vote_ties(texts, "T1"), ("Paris", "London"))
        backend = Backend()
        problems = [replace(self.problem, split="train", id=key) for key in ("first", "second")]
        episodes, actions, _ = rollout(backend, problems, Settings("I5", vote_samples=5), "R1", 0, 123)
        self.assertEqual([len(episode.calls) for episode in episodes], [5] * 8)
        self.assertEqual(len(backend.batches), 1)
        self.assertEqual(Counter(action.group for action in actions), {("first",): 20, ("second",): 20})
        self.assertEqual(len({action.call["seed"] for action in actions}), 40)

    def test_counterfactual_and_judge_batching(self):
        backend = Backend()
        [episode] = run(backend, [self.problem.policy_input()], Settings("I5", engine="E4"))
        post = Post(self.problem, episode, 1, 0)
        outputs = {}

        def paired(requests):
            rows = []
            outputs.update(counterfactuals(backend, [post], 2, 83, auxiliary=(requests, rows)))
            return rows

        features, calls = judge_posts(backend, [post], 83, dispatch=paired)
        self.assertEqual(set(features[post.key]), {*(f"U{i}" for i in range(6)), "U6p", "U6r"})
        self.assertEqual(features[post.key]["U5"], (1,))
        self.assertTrue(all(row["parsable"] for row in calls))
        self.assertEqual(outputs[post.key]["contribution"], 0)
        self.assertEqual(outputs[post.key]["c_rem"], 0)
        self.assertEqual([row["calls"][0]["prompt_ids"] for row in outputs[post.key]["substitute"]],
                         [episode.calls[0]["prompt_ids"]] * 2)
        branches = outputs[post.key]["with"] + outputs[post.key]["without"]
        self.assertEqual(len({call["seed"] for row in branches for call in row["calls"]}), 36)
        self.assertTrue(any(any(req.action.startswith("U1:") for req in rows) and
                            any(req.action.startswith("post:") for req in rows)
                            for _, rows in backend.batches))
        reused = counterfactuals(backend, [post], 2, 84, reuse_episode=True)[post.key]
        self.assertEqual([row["reused_episode"] for row in reused["with"]], [True, False])
        self.assertEqual(reused["with"][0]["completion_tokens"], 0)

    def test_scorer(self):
        self.assertEqual(boxed(r"therefore \boxed{\frac{3}{2}}"), r"\frac{3}{2}")
        self.assertEqual(score(parse(r"Answer: \boxed{1.5}", "T2"), (r"\frac{3}{2}",), "T2"), (1, 1))
        self.assertEqual(score("The Red Fox", ("red fox",), "T1"), (1, 1))
        self.assertEqual(score(None, ("",), "T1"), (0, 0))
        fenced_score = "\x60\x60\x60json\n{\n  \"score\": 0\n}\n\x60\x60\x60"
        self.assertEqual(rubric_values("U1", fenced_score), (0,))
        self.assertIsNone(rubric_values("U1", '{"score": true}'))
        self.assertIsNone(rubric_values("U3", "[1, 1, 1, 1, 1, 1]"))
        self.assertIsNone(rubric_values("U5", "[1, 1]", (1, 2)))

    def test_coding_scorer_runs_only_inside_runner(self):
        record = json.dumps({"inputs": ["4\n", "6\n"], "outputs": ["8\n", "12\n"]})
        problem = Problem("code", "T4", "dev", "Double the input.", (), coding_tests=record)
        answer = parse("```python\nprint(2 * int(input()))\n```", "T4")
        self.assertEqual(score_problem(answer, problem), (1.0, 1.0))
        self.assertEqual(score_problem("print(12)", problem), (0.0, 0.0))
        self.assertIsNone(parse("```python\nprint(\n```", "T4"))
        self.assertFalse(hasattr(problem.policy_input(), "coding_tests"))

    def test_information_and_pairing(self):
        groups = [f"p{i}" for i in range(10)] * 2
        c = [i % 3 - 1 for i in range(10)] * 2
        y = [i % 2 for i in range(10)] * 2
        plan = Bootstrap.create(groups)
        result, draws = estimate(groups, c, y, [(i,) for i in c], 0, 0, 1, plan)
        self.assertEqual(len(draws), 10000)
        self.assertGreater(result["bits_per_post"], 0)
        self.assertEqual(result["judge_cost_share"], 0)

    def test_synchronized_board(self):
        backend = Backend()
        calibration = Calibration()
        calibration.fit([(1,), (2,), (3,), (4,)], [-1, 0, 0.5, 1])
        policy = RubricPolicy("U5", calibration)
        [episode] = run(backend, [self.problem.policy_input()], Settings("I5", post_cap=256),
                        rubric_policy=policy)
        expected = [(r, a) for r in range(1, 4) for a in (2, 3)]
        self.assertEqual([p[:2] for p in episode.kept_posts], expected)
        self.assertEqual(len(episode.posts), 12)
        self.assertIn("154 words", backend.batches[0][1][0].system)
        self.assertIn("Rank the posts", backend.batches[0][1][0].system)
        self.assertIn("Round 1, agent 3:", backend.batches[2][1][0].text)
        self.assertNotIn("(score", backend.batches[2][1][0].text)
        self.assertIn("Round 1, agent 3 (score", backend.batches[-1][1][0].text)
        self.assertNotIn("Round 1, agent 1", backend.batches[-1][1][0].text)
        self.assertEqual(sum(c["action"].startswith("runtime:") for c in episode.calls), 3)
        self.assertTrue(all("private solution" not in req.text for _, requests in backend.batches for req in requests))

    def test_arbitrary_round_subsets_share_prior_prefix_in_one_batch(self):
        source_backend = Backend()
        [source] = run(source_backend, [self.problem.policy_input()], Settings("I5", placement="b", engine="E4"))
        backend = Backend()
        subsets = [RoundSubset(self.problem, source, slots) for slots in ((3, 1), (), (0, 1, 2, 3))]
        continuations = continue_round_subsets(backend, 2, subsets, 913)
        self.assertEqual([len(requests) for _, requests in backend.batches], [12, 3])
        self.assertTrue(all(not sequential for sequential, _ in backend.batches))
        all_round_three = backend.batches[0][1]
        prior_ends = [req.text.rsplit("Round 1, agent 4:", 1)[0] for req in all_round_three]
        self.assertEqual(len(set(prior_ends)), 1)
        self.assertEqual([p[1] for p in continuations[0].posts if p[0] == 2], [1, 3])
        self.assertFalse(any(p[0] == 2 for p in continuations[1].posts))
        self.assertEqual([p[1] for p in continuations[2].posts if p[0] == 2], [0, 1, 2, 3])
        self.assertEqual(len({req.seed for _, requests in backend.batches for req in requests}), 15)
        self.assertTrue(all(e.answer == "Paris" for e in continuations))

        final = Backend()
        continue_round_subsets(final, 3, subsets, 914)
        self.assertEqual([req.action for req in final.batches[0][1]], ["aggregate"] * 3)
        with self.assertRaisesRegex(ValueError, "source posts"):
            continue_round_subsets(final, 2, [RoundSubset(self.problem, source, (9,))], 915)

    def test_derived_live_board_scores_before_and_after_retention(self):
        backend = DerivedBackend()
        calibration = DerivedCalibration(CreditFit())
        policy = DerivedBoardPolicy(calibration, BoardCosts(0.01, 1, 10000, 1), {2: 2, 3: 2})
        [episode] = run(backend, [self.problem.policy_input()], Settings("I5"), rubric_policy=policy)
        self.assertEqual([post[:2] for post in episode.kept_posts], [(1, 0)])
        self.assertEqual(episode.stopped_round, 1)
        self.assertEqual(episode.board_probabilities, {0: 0.4, 1: 0.9})
        self.assertTrue(all(abs(score - 0.24) < 1e-8 for score in episode.board_grades.values()))
        controls = [rows for _, rows in backend.batches if rows[0].action.startswith("runtime:")]
        self.assertEqual([len(rows) for rows in controls], [1, 1, 1])
        before, claims, after = [rows[0].text for rows in controls]
        self.assertNotIn("Round 1, agent", before)
        self.assertIn("Round 1, agent 4", claims)
        self.assertNotIn("Round 1, agent 4", after)
        self.assertIn("Round 1, agent 1 (score", backend.batches[-1][1][0].text)
        self.assertTrue(all("private solution" not in r.text for _, rows in backend.batches for r in rows))

        post = Post(self.problem, episode, 1, 0)
        replay = counterfactuals(backend, [post], 2, 900, rubric_policy=policy)
        removed = replay[post.key]["without"]
        self.assertIn("runtime:derived:claims:1", [call["action"] for call in removed[0]["calls"]])
        self.assertNotIn("runtime:derived:probability:0", [call["action"] for call in removed[0]["calls"]])
        self.assertTrue(any(call["action"] == "post:2:0" for call in removed[0]["calls"]))

    def test_derived_teacher_uses_reference_and_exact_live_student_prompt(self):
        backend = DerivedBackend()
        [episode] = run(backend, [self.problem.policy_input()], Settings("I5", rounds=1))
        posts = [Post(self.problem, episode, r, a) for r, a, _ in episode.posts]
        cohorts = candidate_rounds(posts)
        probs, _, _ = judge_boards(backend, observed_boards(cohorts), 123)
        inventory, _ = judge_inventory(backend, [self.problem], 321)
        teacher = judge_rounds(backend, cohorts, posts, probs, 123, references=True, target_engine=backend)
        self.assertIn("private solution", backend.batches[-1][1][0].text)
        live = judge_rounds(backend, cohorts, posts, probs, 123, runtime=True)
        self.assertEqual(teacher.targets[0]["prompt_ids"], live.calls[0]["prompt_ids"])
        measured = judge_rounds(backend, cohorts, posts, probs, 124, references=True, inventory=inventory)
        self.assertEqual(measured.calls[0]["judgment"]["1"][0]["inventory_ids"], [1])
        self.assertTrue(all(row.n_plus == 1 for row in measured.features.values()))
        self.assertEqual([row.n_plus for row in measured.retained_features.values()], [1, 0, 0, 0])

    def test_derived_credit_bounded_fit_and_ablations(self):
        spec = CreditFit(2.0, 1.0, 0.8)
        features = [CreditFeatures(p, plus, minus, r, 7)
                    for p in (0.2, 0.5) for plus in range(3) for minus in range(2) for r in range(3)]
        rows = [(row, spec.predict(row)) for row in features]
        fit = fit_credit(rows)
        self.assertAlmostEqual(fit.beta, spec.beta, places=6)
        self.assertAlmostEqual(fit.gamma, spec.gamma, places=6)
        self.assertAlmostEqual(fit.delta, spec.delta, places=6)
        self.assertEqual(fit_credit(rows, fixed_delta=1.0).delta, 1.0)
        self.assertFalse(fit_credit(rows, probability_factor=False).probability_factor)
        self.assertTrue(fit_credit(rows, overall=True).overall)

    def test_prompt_identical_groups_and_singleton_history(self):
        task = self.problem.policy_input()
        episodes = run(Backend(), [task], Settings("I5", placement="b"), samples=4)
        groups = Counter()
        for episode in episodes:
            features = {(r, a): (a,) for r, a, _ in episode.posts}
            groups.update(action.group for action in calibrated_rewards(episode, 0, features, Calibration())
                          if not action.direct_advantage)
        self.assertTrue(all(size == 4 for (_, turn, _), size in groups.items() if turn == 1))
        self.assertTrue(all(size % 4 == 0 for (_, turn, _), size in groups.items() if turn > 1))
        [roles] = run(Backend(), [task], Settings("I5", placement="b", role_suffix=True))
        round_two = [tuple(c["prompt_ids"]) for c in roles.calls if c["action"].startswith("post:2:")]
        self.assertEqual(len(set(round_two)), 4)
        fallback = (2, 0)
        stats = {}
        update_running_stats([Action({}, 1, (1,), fallback), Action({}, 3, (2,), fallback)], stats)
        self.assertAlmostEqual(advantages([Action({}, 4, (3,), fallback)], stats)[0], 2.0, places=5)

    def test_lead_gate_routes_team_advantages(self):
        episodes = run(Backend(), [self.problem.policy_input()], Settings("I3", rounds=1), samples=2)
        final = {episodes[0].key: 1.0, episodes[1].key: 0.0}
        labels = {(e.key, action): label for e in episodes
                  for action, label in (("worker:1:0", "helpful"), ("worker:1:1", "harmful"))}
        routed = lead_rewards(episodes, final, labels, 0.0)
        expected = [1.0, 0.4, 0.0, 1.0, -1.0, 0.0, -0.4, -1.0]
        for value, target in zip(advantages(routed), expected, strict=True):
            self.assertAlmostEqual(value, target, places=5)

    def test_training_rewards_and_clipping(self):
        import torch

        backend = Backend()
        [episode] = run(backend, [self.problem.policy_input()], Settings("I5"))
        calibration = Calibration()
        calibration.fit([(1,), (2,), (3,)], [-1, 0, 1])
        vectors = {(r, a): (a + 1,) for r, a, _ in episode.posts}
        without_final = calibrated_rewards(episode, 0, vectors, calibration)
        with_final = calibrated_rewards(episode, 1, vectors, calibration)
        self.assertTrue(all(abs(b - a - 0.5) < 1e-8
                            for a, b in zip(advantages(without_final), advantages(with_final), strict=True)))
        self.assertEqual(with_final[-1].call["action"], "aggregate")
        self.assertTrue(with_final[-1].direct_advantage)
        self.assertEqual(advantages([Action({}, 4, (1,)), Action({}, 4, (1,))]), [0, 0])
        result = ppo_loss(torch.log(torch.tensor([2.0, 0.5])), torch.zeros(2), torch.tensor([1.0, -1.0]))
        torch.testing.assert_close(result, torch.tensor([-1.2, 0.8]))
        [debate] = run(Backend(), [self.problem.policy_input()], Settings("I2"))
        for call in debate.calls:
            call["problem"] = self.problem.id
        grades = {call["action"]: float(call["action"].startswith("post:3:")) for call in debate.calls}
        shaped = maporl_rewards(debate.calls, grades)
        self.assertEqual([action.reward for action in shaped], [0.5] * 4 + [1.0] * 8)
        self.assertEqual(mappa_rewards(debate.calls[:1], [7.5])[0].reward, 7.5)

    def test_materialized_splits(self):
        for dataset in ("musique", "math", "hotpot"):
            rows = [list(load_problems(dataset, split)) for split in ("train", "dev", "test")]
            self.assertEqual([len(split) for split in rows], [2000, 200, 500])
            self.assertEqual(len({row.id for split in rows for row in split}), 2700)
            with self.assertRaises(AssertionError):
                rows[-1][0].judge_reference()
        t3 = [list(load_problems("hiddenbench", split)) for split in ("smoke", "test")]
        self.assertEqual([len(split) for split in t3], [8, 57])
        self.assertEqual(len({row.id for split in t3 for row in split}), 65)
        for dataset, heldout in (("AIME26", 22), ("HMMT26", 25)):
            smoke, test = [list(load_problems(dataset, split)) for split in ("smoke", "test")]
            self.assertEqual((len(smoke), len(test)), (8, heldout))
            self.assertFalse({p.id for p in smoke} & {p.id for p in test})


if __name__ == "__main__":
    unittest.main()
