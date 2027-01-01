"""Small CPU regressions. Execute python -B train/test_verify_train.py."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import verify_train as v


class TestAudit(unittest.TestCase):
    def test_sha_for_archived_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "rollout.json"
            raw = b'{"rows":[]}\n'
            digest = v.sha(raw)
            src.with_suffix(".json.gz").write_bytes(gzip.compress(raw))
            self.assertEqual(v.file_sha(src), digest)
            self.assertEqual(v.read(src, digest), {"rows": []})
            src.write_bytes(raw.rstrip())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                v.read(src, digest)

    def test_cone_retains_shared_child(self):
        board = [{"reader": i, "wave": w, "value": t} for i, (w, t) in
                 enumerate([(1, "A"), (1, "B"), (2, "C"), (2, "D"), (3, "E"), (3, "F")])]
        links = {(1, 0): [], (1, 1): [], (2, 2): ["A"], (2, 3): ["A", "B"],
                 (3, 4): ["C"], (3, 5): ["D"]}
        survivors, shared = v.edit(board, links, 0, True)
        self.assertEqual([i["value"] for i in survivors], ["B", "D", "F"])
        self.assertEqual(shared, [3])
        self.assertEqual(v.edit(board, links, 0, False), (board[1:], []))

    def test_first_update_comparison(self):
        row = {"waves": [{"board": []}], "answer": None, "em": 0, "f1": 0}
        call = dict(prompt_ids=[1], completion_ids=[2], text="NONE", seed=42, finish="stop",
                    sample_logprobs=[-0.2])
        def sig():
            return {"episode": v.row_signature(row, {"reader": call})}
        first = sig()
        call["sample_logprobs"] = [-0.20001]
        self.assertEqual(v.compare(first, sig())["different_trajectories"], 0)
        self.assertEqual(v.compare(first, sig())["episode_differences"], {"logprobs": 1})
        call["completion_ids"] = [3]
        self.assertEqual(v.compare(first, sig())["different_trajectories"], 1)

    def test_blind_route(self):
        q = {"id": "musique:mock", "question": "Where?", "evidence": ["X\nFact."] * 20}
        ep = "I8:C:train:1:16:musique:mock:0"
        hands = v.hands_for(q)
        self.assertEqual(sorted(sum(hands, [])), list(range(20)))
        calls = {}
        for i in range(17):
            answer = i == 16
            action = "wave:2:answerer" if answer else f"wave:1:reader:{i}"
            calls[action] = dict(action=action, seed=v.stable(v.SEED, ep, action) + 1000,
                                 temperature=0.7, thinking=False, cap=16 if answer else 32,
                                 text="ANSWER: Kyoto" if answer else "NONE", prompt_tokens=50,
                                 cached_prompt_tokens=0, completion_tokens=1)
        self.assertEqual(v.route(calls, q, ["Kyoto"], ep, 1000, hands), 1.)
        with self.assertRaisesRegex(ValueError, "seed"):
            v.route(calls, q, ["Kyoto"], ep, 0, hands)
        calls["wave:1:reader:0"]["cap"] = 64
        with self.assertRaisesRegex(ValueError, "cap"):
            v.route(calls, q, ["Kyoto"], ep, 1000, hands)

    def test_judge(self):
        values = [dict(id="a", confidence=0.8, label="helpful"), dict(id="b", confidence=0.7, label="harmful")]
        self.assertEqual(v.judge(json.dumps(values), ["a", "b"]), ({"a": 1, "b": 0}, True))
        self.assertEqual(v.judge(json.dumps(values + values), ["a", "b"]), ({}, False))


if __name__ == "__main__":
    unittest.main()

