import unittest

from swarm import ours_a22 as a22
from swarm.ours_a12 import minibatches
from swarm.ours_a19_train import OUT, joint_actions
from swarm.ours_v3 import read


class Amendment22Tests(unittest.TestCase):
    def test_sync_reader_and_answerer_credit(self):
        calls = [{"action": str(i)} for i in range(4)]
        reader, rejected, earlier, final = calls
        row = {"answer": "The Gamma", "waves": [
            {"wave": 1, "readers": [{"reader": 0, "posted": True, "call": reader},
                                    {"reader": 1, "posted": False, "call": rejected}],
             "answerer_samples": [earlier]},
            {"wave": 2, "readers": [], "board": [{"value": "gamma"}, {"value": "delta"}],
             "answerer_samples": [final]},
        ]}
        args = (("Gamma", "G"), 0.5, {(1, 0): 0.125})
        self.assertEqual(a22.sync_actions(row, *args), list(zip(calls, [0.375, 0, 0, 0.5])))
        row["answer"] = "G"
        self.assertEqual(a22.synchronized_reward(row["answer"], args[0], row["waves"][-1]["board"]), 0)
        self.assertEqual(a22.sync_actions(row, *args)[-1], (final, -0.5))
        row["answer"] = "Delta"
        self.assertEqual(a22.sync_actions(row, *args)[-1], (final, -0.5))

    def test_magrpo_matches_original_advantages_and_a12_task_shards(self):
        rows = read(OUT / "BL-MAGRPO/update_1/rollout.json")["rows"]
        actions = a22.magrpo_actions(rows)
        by_task = minibatches(rows, actions)
        tasks = list(dict.fromkeys(row["problem"] for row in rows))
        self.assertEqual([shard for shard, _ in by_task], [tasks[i:i + 4] for i in range(0, 16, 4)])
        self.assertEqual([action for _, batch in by_task for action in batch],
                         [(call, weight) for call, weight in joint_actions(rows, a22.magrpo_advantages) if weight])
