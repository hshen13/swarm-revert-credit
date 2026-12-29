"""In-memory CPU exercise of the actual orchestration. No weights or GPU required."""
import contextlib
import io
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch, PropertyMock

BASE = Path(__file__).resolve().parents[2]
if (BASE / "acl_verified_20261224").exists():
    sys.path.extend([str(BASE / "clean_qa_20261221/eval"),
                     str(BASE / "acl_verified_20261224/replication/followup/code")])
import run_worlds as w
from swarm import ours_a12


class MemoryPath(PurePosixPath):
    files = {}

    def exists(self):
        return self in self.files

    is_file = exists

    def rglob(self, pattern):
        return [p for p in self.files if self in p.parents and p.match(pattern)]


def mock_commit(path, obj):
    if path in MemoryPath.files and w.digest(MemoryPath.files[path]) != w.digest(obj):
        raise ValueError("new object conflicts with existing record")
    MemoryPath.files[path] = obj


class SimulatedEngine:
    prime_shared_prefixes = False
    stops = [0]
    lora = None
    stack = {"model_revision": w.REV, "stop_token_ids": stops, "enable_lora": True,
             "async_scheduling": False}
    count = 0
    closed = False
    fail_at = None

    def reset_cache(self):
        return True

    def close(self):
        self.closed = True

    @staticmethod
    def decode(ids, **kw):
        return "".join(map(chr, ids))

    def generate(self, requests, temperature):
        self.count += 1
        if self.count == self.fail_at:
            raise InterruptedError()
        out = []
        for q in requests:
            assert q.temperature == temperature == 0 and q.system == w.SYSTEM and not q.thinking
            assert q.adapter == (self.lora is not None)
            if q.action == "sender":
                reply = w.bw.symbolic_sender(q.text)
            elif q.action == "receiver":
                reply = w.bw.symbolic_receiver(q.text)
            else:
                key = w.bw.symbolic_sender(q.text)
                reply = w.bw.symbolic_receiver(q.text + "\nRelay: " + key + "\n")
            inputs = list(map(ord, q.text))
            out.append(dict(problem=q.problem, episode=q.episode, action=q.action,
                            seed=q.seed, cap=q.cap, thinking=q.thinking, adapter=q.adapter,
                            temperature=temperature, prompt_tokens=len(inputs), prompt_ids=inputs,
                            cached_prompt_tokens=0, completion_tokens=len(reply)+1,
                            completion_ids=list(map(ord, reply)) + [0], finish="stop", text=reply))
        return out


def switch(engine, path, index):
    engine.lora = SimpleNamespace(lora_int_id=index, lora_path=str(path))


class RunnerTests(unittest.TestCase):
    def test_inventory_without_gold(self):
        with patch.object(w.bw.Case, "gold", new_callable=PropertyMock, side_effect=AssertionError):
            jobs = w.public_bank()
        self.assertEqual(w.digest(jobs), "b088ca2c06d9b8200f5363adeb21aee3bff191d88f0437cb68368e6aab5b0ff6")
        self.assertEqual(len(jobs), 1344)
        self.assertEqual(len({t for name, t in jobs if name == "receiver" and "Relay: NONE" in t}), 64)
        self.assertTrue(all(len({name for name, t in batch}) == 1 for batch in w.chunks(jobs)))
        self.assertEqual(len(w.references()), 9)

    def test_interrupted_run_resume_seal_score_and_tamper(self):
        MemoryPath.files = {}
        jobs, refs = w.public_bank(), w.references()
        rt = w.Runtime(SimulatedEngine, [0],
                       {s: (len(s), w.digest(list(map(ord, s)))) for _, s in jobs})
        payload = {"test": 1}
        first, second = SimulatedEngine(), SimulatedEngine()
        first.fail_at = 45
        dest = MemoryPath("/worlds")

        def export(arm, refs):
            return contextlib.nullcontext(None if arm == "base" else Path(arm))

        with contextlib.ExitStack() as cs:
            cs.enter_context(contextlib.redirect_stdout(io.StringIO()))
            cs.enter_context(patch.object(ours_a12, "resident_engine", side_effect=[first, second]))
            cs.enter_context(patch.object(ours_a12, "select_adapter", side_effect=switch))
            cs.enter_context(patch.multiple(w, DEST=dest, staged=export, read=MemoryPath.files.__getitem__,
                sha=lambda p: w.digest(MemoryPath.files[p]), commit=mock_commit,
                checkpoint_digest=lambda p: None if p is None else refs[str(p)]["serving"]))
            with patch.object(w.bw.Case, "gold", new_callable=PropertyMock, side_effect=AssertionError):
                with self.assertRaises(InterruptedError):
                    w.generate(jobs, refs, payload, rt)
                with self.assertRaises(ValueError):
                    w.finish("seal", jobs, refs, payload, rt)
                self.assertTrue(first.closed)
                w.generate(jobs, refs, payload, rt)
                self.assertTrue(second.closed)
                self.assertEqual(first.count - 1 + second.count, 420)
                w.generate(jobs, refs, payload, rt)  # no work remaining
                with self.assertRaises(ValueError):
                    w.finish("score", jobs, refs, payload, rt)
                w.finish("seal", jobs, refs, payload, rt)
            self.assertEqual(MemoryPath.files[dest/"seal.json"]["requests"], 13440)
            with self.assertRaises(ValueError):
                w.generate(jobs, refs, payload, rt)
            path = w.batch_path("S-s1", 2)
            record = MemoryPath.files[path]
            changed = [dict(row) for row in record["records"]]
            changed[0]["cached_prompt_tokens"] = 1
            MemoryPath.files[path] = w.batch_data(w.digest(payload), "S-s1", 2, changed)
            with self.assertRaisesRegex(ValueError, "sealed response table changed"):
                w.finish("score", jobs, refs, payload, rt)
            MemoryPath.files[path] = record
            w.finish("score", jobs, refs, payload, rt)
            result = MemoryPath.files[dest/"scores.json"]
            for k in [*w.ARMS, *w.FITTED]:
                fields = result["means"][k]
                for condition in ("relay", "oracle", "full"):
                    self.assertEqual(fields[condition + ".em"], 1.)
                for condition in ("rotated", "swapped_sender"):
                    self.assertEqual(fields[condition + ".em"], 0.)
                self.assertEqual(fields["blind.em"], .25)
            self.assertEqual(result["paired_pp"]["S relay - blind"], [75., 75., 75.])


if __name__ == "__main__":
    unittest.main()
