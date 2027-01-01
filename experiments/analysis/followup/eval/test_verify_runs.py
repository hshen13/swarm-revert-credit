"""CPU fixtures for the independent experiment verifier. No data/model downloads."""
import contextlib
import io
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest import main, TestCase
from unittest.mock import patch
import test_clean_eval as fixture
from test_clean_eval import Fake, Tokenizer
from clean_io import checkpoint_digest, commit, digest, read, sha
import run_eval as driver
import verify_runs as verifier
from score_eval import score_saved


class Roundtrip(Tokenizer):
    def __init__(self):
        self.codes = {"ANSWER: Kyoto": [10], "private.\n</think>\nANSWER: Kyoto": [11],
                      "VALUE: Mira": [12], "VALUE: Kyoto": [13], "NONE": [14]}

    def encode(self, text, **kw):
        return self.codes[text]

    def decode(self, ids, **kw):
        if ids[0] in (1,2):
            return super().decode(ids, **kw)
        return next(k for k,v in self.codes.items() if v == ids)


class Engine(Fake):
    tokenizer = Roundtrip()
    def __init__(self, **kwargs):
        super().__init__(False)
        self.stack = dict(framework="vllm", model_revision=verifier.REV, tokenizer_revision=verifier.REV,
                          seed=20261126, dtype="bfloat16", stop_token_ids=[99], enable_lora=True,
                          enable_prefix_caching=True, max_model_len=40960, batch_invariant=False, shrink_split_k=1, submission="pause_enqueue_resume",
           shrink_sha256="ecbd021b04df70a8eee89a3ba9a1f2088e497707e8c660d6f0af8f3966fc4218",
           batch_submission_sha256="1806e9a8469d2317fdd42c6cfe5a7af631a792385973fcc67a03532903b40876", **kwargs)

    def generate(self, queries):
        rows = super().generate(queries)
        for row in rows:
            row["completion_ids"] = self.tokenizer.encode(row["text"]) + [99]
        return rows


class TestVerify(TestCase):
    setUp = fixture.TestDriver.setUp

    def split_fixture(self):
        spec = read(self.spec)
        spec["train"] = ["musique:train_" + str(i) for i in range(128)]
        self.spec.write_text(json.dumps(spec))
        files = {"split.json": sha(self.spec)}
        for role, ids in spec.items():
            for kind, obj in (("labels", self.gold), ("inputs", read(self.policy))):
                path = self.root / f"{role}.{kind}.jsonl"
                path.write_text("".join(json.dumps(obj | {"id": k}) + "\n" for k in ids))
                files[path.name] = sha(path)
        sizes = {k: len(ids) for k, ids in spec.items()}
        order = {k: sha256("\n".join(ids).encode()).hexdigest() for k, ids in spec.items()}
        commit(self.root/"split_audit.json", dict(counts=sizes, ids_sha256=order, files_sha256=files))
        return sizes

    def training_fixture(self, arm):
        ids = read(self.spec)["train"]
        name, seed = verifier.TRAINED[arm]
        saved = self.root/"results/clean_train"/arm
        checkpoint = self.root/"adapters/clean_train"/arm/"update_8"
        commit(checkpoint/"adapter_config.json", {"model":"fake"})
        commit(checkpoint/"adapter_model.safetensors", {"weights":arm})
        cfg = dict(arm=name, seed_index=seed, seed_offset=(seed-1)*1000, base_seed=20261126,
                   base=verifier.BASE, base_revision=verifier.REV, split_sha256=sha(self.spec),
                   ordered_train_digest=digest(ids), updates=8, optimizer_steps_per_update=8,
                   questions_per_update=16, rollouts_per_question=4, width=16, temperature=0.7,
                   reader_cap=32, answerer_cap=16, initial_board=[], allocation="one shuffle, no support labels")
        commit(saved/"config.json", cfg)
        for i in range(8):
            q = ids[16*i:16*i+16]
            steps = [dict(epoch=e, tasks=q[j:j+4]) for e in (1, 2) for j in range(0, 16, 4)]
            info = dict(arm=name, seed_index=seed, step=i+1, questions=q, config_digest=digest(cfg),
                        rollouts=64, optimizer_steps=steps, checkpoint=checkpoint_digest(checkpoint))
            commit(saved/f"update_{i+1}/summary.json", info)
        return checkpoint

    def test_verify_all(self):
        sizes = self.split_fixture()
        runs = self.root / "results/eval"
        args = self.args
        oldroot = verifier.ROOT
        for name in verifier.CODE:
            src = oldroot/"code/swarm"/(name+".py")
            dst = self.root/"code/swarm"/src.name
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(src.read_bytes())
        module = SimpleNamespace(resident_engine=lambda base, **k: Engine(**k),
                                 select_adapter=lambda e,*a:setattr(e,"adapter",True),
                                 qwen_serving_adapter=lambda path:path)
        with patch("run_eval.Path.cwd", return_value=self.root), contextlib.redirect_stdout(io.StringIO()), \
             patch.dict(sys.modules, {"swarm.ours_a12":module,"swarm.ours_a42":module}):
            for arm in sorted(verifier.ALL):
                args.arm, args.out = arm, runs/arm
                args.checkpoint = self.training_fixture(arm) if arm in verifier.TRAINED else None
                role, src, items = driver.load_inputs(args)
                plan = driver.plan_for(args, role, src, items)
                driver.generate(args, plan, items)
            for arm in sorted(verifier.ALL):
                args.arm, args.out, args.checkpoint = arm, runs/arm, None
                score_saved(args, role, src, items)
        verifier.training.cache_clear()
        self.addCleanup(verifier.training.cache_clear)
        with patch.multiple(verifier, ROOT=self.root, SIZES=sizes, SPLIT=sha(self.spec),
                            exported=checkpoint_digest, tokenizer_setup=lambda:(Engine.tokenizer,[99])), \
             contextlib.redirect_stdout(io.StringIO()):
            report = verifier.verify(runs, self.spec)
            self.assertTrue(report["full_held_inventory"])
            self.assertEqual(report["n_held_arms"], 28)
            self.assertEqual(report["requests"], 18*19+9)
            self.assertEqual(report["warnings"], [])
            dest = runs/"S-s1"
            scores = dest/"scores.json"
            original = scores.read_bytes()
            value = read(scores)
            value["rows"][0]["em"] = 0
            scores.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "score mismatch"):
                verifier.verify(dest,self.spec,True)
            scores.write_bytes(original)
            path = dest/"batches/0001.json"
            changed = read(path)
            changed["rows"][0]["generated_calls"][0]["prompt_sha256"] = "0"*64
            changed["sha256"] = digest(changed["rows"])
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "request mismatch"):
                verifier.verify(dest,self.spec,True)
            verifier.training.cache_clear()
            weights = self.root/"adapters/clean_train/S-s1/update_8/adapter_model.safetensors"
            weights.write_text("{}")
            with self.assertRaisesRegex(ValueError, "weights changed"):
                verifier.verify(dest,self.spec,True)

    def test_score(self):
        from swarm.scoring import parse, score
        tests = ["ANSWER: Kyoto", "Answer:  **Kyoto**", "private answer\n</think>\nANSWER: Luma",
                 "MORE", "Answer: bad\nFinal answer: correct", "ANSWER: No answer", "ANSWER: **",
                 "ANSWER:    ", "ANSWER: yes", "ANSWER: a man", "Answer: the dog dog"]
        for text in tests:
            a = verifier.parse(text)
            self.assertEqual(a, parse(text,"T1"))
            for b in ("", "the dog", "No answer", "yes", "A man", "No", "Kyoto"):
                self.assertEqual(verifier.f1(verifier.normalized(a), verifier.normalized(b))
                                 if a is not None else 0.0, score(a, [b], "T1")[1])


if __name__ == "__main__":
    main()
