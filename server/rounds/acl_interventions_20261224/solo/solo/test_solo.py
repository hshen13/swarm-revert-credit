"""Offline synthetic fixtures. Run with python -B solo/test_solo.py in the isolated root."""
from contextlib import ExitStack,redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import io
import json
import os
import sys
import unittest
if os.name=="nt":
    sys.modules.setdefault("resource",SimpleNamespace())
import train_solo as tr
import eval_solo as ev
import verify_runs as vr
from swarm import ours_a42
from clean_io import commit,read,digest,sha,checkpoint_digest

class Tokenizer:
    def apply_chat_template(self,messages,enable_thinking,**kw):
        return [1] if enable_thinking else [2]
    def decode(self,ids,**kw):
        return {1:"<think>\n",2:"<think>\n</think>\n",3:"Answer: Nine",
                4:"hidden\n</think>\nAnswer: Nine",5:"Answer: Eight"}[ids[-1]]

class Fake:
    tokenizer=Tokenizer()
    stops=[99]
    stack={"offline":True}
    load_seconds=.1
    def __init__(self,adapter):
        self.adapter=adapter
        self.calls=0
    def reset_cache(self):
        return True
    def close(self):
        pass
    def generate(self,requests):
        self.calls+=len(requests)
        rows=[]
        for i,q in enumerate(requests):
            token=4 if q.thinking else 5 if i==0 and "RLOO:train" in q.episode else 3
            rows.append(dict(problem=q.problem,action=q.action,episode=q.episode,seed=q.seed,
                             cap=q.cap,adapter=self.adapter,thinking=q.thinking,temperature=.7,
                             start=1.,end=2.,sequence_start=1.,sequence_end=2.,prompt_tokens=1,
                             completion_tokens=2,cached_prompt_tokens=0,prompt_ids=[1 if q.thinking else 2],
                             completion_ids=[token,99],finish="stop",text=self.tokenizer.decode([token])))
        return rows

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.items={f"musique:{i}":tr.t.Problem(f"musique:{i}","T1","train","What?",("Nine","secret-gold"),
                    ("A\nOne","B\nTwo"),supporting=(0,)) for i in range(16)}
        self.control=next(iter(self.items.values()))
        ctx=ExitStack()
        self.addCleanup(ctx.close)
        ctx.enter_context(patch.object(tr,"ROOT",self.root))
        ctx.enter_context(patch.object(ev,"DEST",self.root/"eval"))

    def test_blind_sampling(self):
        reqs=tr.queries(self.control,1,0)
        self.assertEqual(len({q.seed for q in reqs}),4)
        self.assertEqual([q.seed+1000 for q in reqs],[q.seed for q in tr.queries(self.control,1,1000)])
        for q in reqs:
            self.assertIn("A\nOne",q.text)
            self.assertIn("B\nTwo",q.text)
            self.assertNotIn("secret-gold",q.text)
            self.assertNotIn("Nine",q.text)
            self.assertFalse(q.thinking)
            self.assertEqual(q.cap,512)
            self.assertEqual(tr.ev.reference(self.control,"direct",512).text,q.text)

    def test_rollout_resumption_and_weights(self):
        engine=Fake(False)
        cfg={"seed_offset":0}
        rows,cost=tr.collect(engine,self.items,self.root/"u1",cfg,1)
        self.assertEqual(cost["completion_tokens"],128)
        self.assertEqual(tr.collect(engine,self.items,self.root/"u1",cfg,1),(rows,cost))
        self.assertEqual(engine.calls,64)
        outputs,batch,shards=tr.objective(rows)
        self.assertEqual([x["advantage"] for x in outputs[:4]],[-1,1/3,1/3,1/3])
        self.assertEqual(len(shards),4)
        self.assertEqual(batch.divisor,64)
        self.assertEqual([len(group) for _,group in shards],[16]*4)
        for r in rows:
            r["em"]=1
        _,batch,shards=tr.objective(rows)
        self.assertEqual([len(group) for _,group in shards],[0]*4)
        with self.assertRaises(ValueError):
            tr.collect(engine,self.items,self.root/"u1",{"seed_offset":1000},1)
        with self.assertRaises(ValueError):
            tr.collect(engine,self.items,self.root/"u2",cfg,2)

    def test_adapter_required(self):
        for name in ev.ALLOWED:
            mode,cap=tr.ev.classify(name,None)
            with self.assertRaises(ValueError):
                ev.single_batch(Fake(False),[self.control],mode,cap)
            row,=ev.single_batch(Fake(True),[self.control],mode,cap)
            self.assertTrue(row["call"]["adapter"])
            self.assertEqual(row["answer"],"Nine")
            self.assertFalse(set(row)&{"em","f1","answers"})
            req=tr.ev.reference(self.control,mode,cap)
            vr.Requests(Tokenizer(),[99]).call(req,row["call"],row["call"],True,True)

    def test_seal_rejects_partial(self):
        with self.assertRaises(FileNotFoundError):
            ev.score([(1,"direct-512")])
        (ev.DEST/"runs").mkdir(parents=True)
        with patch.object(vr,"tokenizer_setup",return_value=(Tokenizer(),[99])):
            with self.assertRaises(ValueError):
                ev.seal([(1,"direct-512")])
        self.assertFalse((ev.DEST/"receipt.json").exists())

    def test_generation_and_offline_scoring(self):
        ck=self.root/"model"
        for file in ("adapter_config.json","adapter_model.safetensors"):
            commit(ck/file,dict(fake=True))
        split=self.root/"split.json"
        items=list(self.items.values())
        commit(split,{"held":list(self.items)})
        source=self.root/"held.inputs.jsonl"
        source.write_text("synthetic")
        labels=self.root/"held.labels.jsonl"
        labels.write_text("".join(json.dumps(dict(id=x.id,answers=["Nine"]))+"\n" for x in items))
        jobs=[(1,m) for m in ("direct-512","default-1024","default-8192")]
        commit(ev.DEST/"schedule.json",dict(synthetic=True))
        def prep(seed,mode):
            name=ev.run_name(seed,mode)
            args=SimpleNamespace(arm=mode,split=split,checkpoint=None,out=ev.DEST/"runs"/name,batch_size=8)
            plan=tr.ev.plan_for(args,"held",source,items)
            args.arm,args.checkpoint=name,ck
            plan.update(arm=name,adapter=checkpoint_digest(ck),serving_export=checkpoint_digest(ck))
            return args,plan,source,items
        engine=Fake(True)
        with patch.object(ev,"prepare",side_effect=prep),patch.object(ev,"SPLIT",split), \
             patch.object(ev,"LABEL_SHA",sha(labels)),patch.object(vr,"tokenizer_setup",return_value=(Tokenizer(),[99])), \
             patch.object(tr.t.a12,"resident_engine",return_value=engine),patch.object(tr.t.a12,"select_adapter"), \
             patch.object(ours_a42,"qwen_serving_adapter",side_effect=lambda x:x),redirect_stdout(io.StringIO()):
            for job in jobs:
                ev.generate(*job)
                ev.generate(*job)
            self.assertEqual(engine.calls,48)
            ev.seal(jobs)
            with self.assertRaises(ValueError):
                ev.generate(*jobs[0])
            ev.score(jobs)
            self.assertTrue(all(x["correct"]==len(items) for x in read(ev.DEST/"summary.json")["runs"].values()))

    def test_scope_guard(self):
        with self.assertRaises(ValueError):
            tr.safe(self.root/"../unrelated")
        with self.assertRaises(ValueError):
            tr.paths(4)
        with patch.dict(os.environ,SOLO_MODES="direct-512,direct-512"):
            with self.assertRaises(ValueError):
                ev.modes()

    @unittest.skipUnless(hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,"Linux dir_fd")
    def test_retire_only_committed_no_links(self):
        folder,ck=tr.paths(1)
        for step in (1,2):
            for f in ("adapter_config.json","adapter_model.safetensors","optimizer.pt","vllm/adapter_model.safetensors"):
                commit(ck/f"update_{step}"/f,dict(step=step))
        commit(folder/"update_2/summary.json",dict(arm="RLOO",step=2,seed_index=1))
        with patch.object(tr.t,"verify_checkpoint"):
            tr.retire(1,2)
            self.assertFalse((ck/"update_1/optimizer.pt").exists())
            self.assertTrue((ck/"update_2/optimizer.pt").exists())
            self.assertTrue((ck/"update_1/adapter_config.json").exists())
            outsider=self.root/"untouched"
            outsider.write_text("ok")
            (ck/"update_1/optimizer.pt").symlink_to(outsider)
            with self.assertRaises(ValueError):
                tr.retire(1,2)
            self.assertEqual(outsider.read_text(),"ok")

if __name__=="__main__":
    unittest.main(verbosity=2)
