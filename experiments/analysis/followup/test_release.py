"""Smoke-test portable dependencies and prevent accidental early scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import os

import gpu
from swarm import clean_train as t
from swarm import alias_scoring as aliases
from swarm.ours_a42 import qwen_serving_adapter
from swarm.ours_a19_lead import labels
from summarize import RUNS

class TestRelease(TestCase):
    def test_order_and_checkpoint(self):
        self.assertEqual(set(gpu.ORDER),set(RUNS))
        self.assertEqual(len(gpu.ORDER),28)
        self.assertIs(aliases,t.a25.alias_scoring)
        self.assertIs(qwen_serving_adapter,t.a19.qwen_serving_adapter)
        self.assertTrue(callable(aliases.worker))
        self.assertTrue(callable(t.a19.stage_d.all_calls))
        for m in gpu.ORDER:
            args=gpu.commands(m)
            self.assertNotIn("--score-only",args)
            self.assertEqual("--checkpoint" in args,m in gpu.TRAINED)
            if m in gpu.TRAINED:
                self.assertEqual(args[-1],gpu.ADAPT/m/"update_8")

    def test_invalid_judge(self):
        self.assertEqual(labels("truncated {",["1","2"]),({},False))

    def test_before_scoring(self):
        with TemporaryDirectory() as d, patch.object(gpu,"RECEIPT",Path(d)/"seal"), \
                patch.object(gpu,"EVAL",Path(d)/"eval"), patch.object(gpu,"call") as cmd:
            with self.assertRaises(ValueError):
                gpu.grade()
            cmd.assert_not_called()
            for n,opened in ((8399,False),(8400,True)):
                cmd.return_value=json.dumps(dict(complete_arms=28,verified_rows=n,held_labels_opened=opened)).encode()
                with self.assertRaises(ValueError):
                    gpu.seal()
            self.assertFalse(gpu.RECEIPT.exists())
            cmd.return_value=json.dumps(dict(complete_arms=28,verified_rows=8400,held_labels_opened=False)).encode()
            gpu.seal()
            cmd.return_value+=b" "
            with self.assertRaises(ValueError):
                gpu.seal()

    def test_train_configuration(self):
        ids=[f"musique:synthetic-{i}" for i in range(478)]
        original=t.digest
        with TemporaryDirectory() as d, patch.dict(os.environ,VLLM_USE_V2_MODEL_RUNNER="0"), \
                patch.object(t,"digest",side_effect=lambda p: "0"*64 if p==t.RAW else original(p)), \
                patch.object(t,"training_items",return_value={}) as loader:
            file=Path(d)/"split.json"
            file.write_text(json.dumps(dict(train=ids[:128],dev=ids[128:178],held=ids[178:])))
            for run in gpu.TRAINED:
                name,seed=run.rsplit("-s",1)
                config,_=t.inputs(name,int(seed),file)
                loader.assert_called_with(ids[:128])
                self.assertEqual(config["seed_offset"],(int(seed)-1)*1000)
                self.assertEqual(config["updates"]*config["optimizer_steps_per_update"],64)
                self.assertEqual(config["initial_board"],[])
                self.assertEqual(config["base_revision"],gpu.MODEL)
