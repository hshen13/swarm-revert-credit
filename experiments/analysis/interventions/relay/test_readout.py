"""Synthetic CPU checks. No model, original predictions or real labels required.

Run with python -B relay/test_readout.py from the isolated experiment root.
For a separate copy of the frozen code, pass its root as the first argument.
"""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import io
import json
import sys
import tempfile
import unittest

SOURCE = Path(sys.argv.pop(1)).resolve() if len(sys.argv)>1 else Path.cwd()
sys.path[:0] = [str(SOURCE/"code"),str(SOURCE/"eval")]
if sys.platform=="win32":
    # The QA path never uses Linux process accounting or the unrelated math task.
    sys.modules["resource"]=SimpleNamespace()
    sys.modules["swarm.matharena_score"]=SimpleNamespace(
        is_matharena=None,score_answer=None,FAILURES=None,enforce_failure_limit=None,record_timeouts=None)
    sys.modules["swarm.smoke"]=SimpleNamespace(qualified_engine=None)
import readout as r
import verify_runs
from run_eval import Visible
from swarm.runtime import prompt_ids


class FakeTokenizer:
    def apply_chat_template(self,messages,*,enable_thinking,**kw):
        return list(map(ord,"|".join(m["content"] for m in messages)+
                        ("<think>" if enable_thinking else "<think></think>")))

    def decode(self,ids,skip_special_tokens=False):
        return "".join(map(chr,ids))


def synthetic(n):
    qs=[Visible(f"musique:mock{i}",f"Question {i}?",("heading\nEVIDENCE-MUST-NOT-ENTER",)) for i in range(n)]
    eps=[f"I8:A1:16:{q.id}:0" for q in qs]
    boards={}
    for arm in r.ARMS:
        card=dict(key="mock",value=arm,sentence="first clue",wave=1)
        more=dict(key="extra",value="end",sentence="last clue",wave=2)
        boards[arm]=[([card],[card,more]) for q in qs]
    return qs,eps,boards,{arm:None for arm in r.ARMS}


class TestReadout(unittest.TestCase):
    def setUp(self):
        self.ctx=contextlib.ExitStack()
        self.addCleanup(self.ctx.close)
        root=Path(self.ctx.enter_context(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        out=root/"results/readout"
        override=dict(ROOT=root,OUT=out,OLD=root/"old",SPLIT=root/"split.json")
        override.update({k:out/getattr(r,k).name for k in ("PLAN","GENERATED","STACK","RECEIPT","MATRIX")})
        self.ctx.enter_context(patch.multiple(r,**override))
        (root/"freeze.sha256").write_text("synthetic",encoding="utf8")

    def test_full_layout(self):
        with patch.object(r,"read_sources",return_value=synthetic(r.N)):
            plan,requests=r.prepare()
        blocks=list(r.blocks(plan,requests))
        self.assertEqual((len(blocks),sum(len(b[-1]) for b in blocks)),(1102,17400))
        self.assertEqual({len(b[-1]) for b in blocks},{12,16})
        for name,meta in plan["cells"].items():
            req=requests[name][0]
            self.assertEqual(req.adapter,meta["answerer"]!="base")
            self.assertEqual(req.seed,requests["base__base__full"][0].seed)
            self.assertEqual(req.text.count('""'),2 if meta["view"]=="no_quotes" else 0)
            self.assertNotIn("EVIDENCE-MUST-NOT-ENTER",req.text)
            self.assertEqual("last clue" in req.text,meta["view"]=="full")
            self.assertEqual("first clue" in req.text,meta["view"] in ("full","first"))
            self.assertEqual(meta["board"] in req.text,meta["view"]!="empty")

    def tiny_sources(self):
        n=3
        qs,eps,boards,_=synthetic(n)
        ids=[x.id for x in qs]
        r.commit(r.SPLIT,dict(held=ids,dev=[],train=[]))
        inp=r.SPLIT.with_name("held.inputs.jsonl")
        inp.write_text("".join(json.dumps(dict(id=x.id,question=x.question,evidence=x.evidence))+"\n"
                               for x in qs),encoding="utf8")
        self.ctx.enter_context(patch.multiple(r,SPLIT_SHA=r.sha(r.SPLIT),INPUT_SHA=r.sha(inp),
                                              N=n,TOTAL=n*58,SIZE=2,PINS={}))
        for arm in r.ARMS:
            if arm!="base":
                folder=r.checkpoint(arm)
                folder.mkdir(parents=True)
                (folder/"adapter_config.json").write_bytes(b"{}")
                (folder/"adapter_model.safetensors").write_bytes(arm.encode())
            cp=r.checkpoint_digest(r.checkpoint(arm))
            old=r.OLD/"results/eval"/arm
            mods=("engine","ours_a13_relay","ours_v3","ours_v4","episodes","tasks","scoring",
                  "runtime","ours_a12","ours_a42")
            cfg=dict(arm=arm,role="held",model=r.BASE,revision=r.REV,ids=ids,adapter=cp,mode="swarm",
                     thinking=False,batch_size=1,split_sha256=r.SPLIT_SHA,inputs_sha256=r.INPUT_SHA,
                     source_sha256={m:r.sha(SOURCE/"code/swarm"/(m+".py")) for m in mods},
                     io_sha256=r.sha(SOURCE/"eval/clean_io.py"),driver_sha256=r.sha(SOURCE/"eval/run_eval.py"))
            r.commit(old/"plan.json",cfg)
            hashes=[]
            for j,q in enumerate(qs):
                first,full=boards[arm][j]
                rows=[dict(problem=q.id,episode=eps[j],width=16,
                           waves=[dict(wave=1,board_before=[],board=first),dict(wave=2,board=full)])]
                path=old/"batches"/f"{j+1:04d}.json"
                r.commit(path,dict(rows=rows,plan_id=r.digest(cfg),sha256=r.digest(rows)))
                hashes.append(r.sha(path))
            r.commit(old/"generated.json",dict(batch_sha256=hashes,n=n,plan_id=r.digest(cfg)))
            r.PINS[arm]=(r.sha(old/"generated.json"),cp["adapter_model.safetensors"] if cp else None)
        real_sha=r.sha
        def mapped(path):
            path=Path(path)
            if path.is_relative_to(r.ROOT) and path.relative_to(r.ROOT).parts[0] in ("code","eval"):
                return real_sha(SOURCE/path.relative_to(r.ROOT))
            return real_sha(path)
        self.ctx.enter_context(patch.object(r,"sha",mapped))
        return r.prepare()

    def test_resume_seal_and_scoring(self):
        plan,requests=self.tiny_sources()
        tok=FakeTokenizer()
        seen=[]
        served=[]
        fail=[True]
        def use(engine,path,step):
            engine.lora=SimpleNamespace(lora_int_id=step,lora_path=str(path)) if path else None
            if path:
                self.assertTrue(Path(path).is_relative_to(r.ROOT/"tmp"))
                seen.append(step)
        class Runner:
            tokenizer=tok
            lora=None
            stack=dict(model_revision=r.REV,tokenizer_revision=r.REV,stop_token_ids=[0],
                       seed=20261126,dtype="bfloat16",enable_lora=True,enable_prefix_caching=True,
                       max_model_len=40960,batch_invariant=False,async_scheduling=False)
            def reset_cache(self):
                return True
            def close(self):
                pass
            def generate(self,requests):
                if len(served)==5 and fail and fail.pop():
                    raise InterruptedError
                rows=[]
                for req in requests:
                    ids=prompt_ids(tok,req.text,False,system=req.system)
                    text=["ANSWER: Cat","MORE","ANSWER: Cat dog"][int(req.problem[-1])]
                    completion=list(map(ord,text))+[0]
                    rows.append({**asdict(req),"text":text,"adapter":self.lora is not None,
                                 "finish":"stop","completion_ids":completion,"prompt_ids":ids,
                                 "prompt_tokens":len(ids),"completion_tokens":len(completion),
                                 "cached_prompt_tokens":0})
                served.append(len(rows))
                return rows
        engines={"swarm.ours_a12":SimpleNamespace(resident_engine=lambda *a,**kw:Runner(),select_adapter=use),
                 "swarm.ours_a42":SimpleNamespace(qwen_serving_adapter=lambda x:x)}
        with patch.dict(sys.modules,engines),patch.object(verify_runs,"tokenizer_setup",return_value=(tok,[0])),\
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(InterruptedError):
                r.generate(plan,requests)
            with self.assertRaises(ValueError):
                r.seal(plan,requests)
            r.generate(plan,requests)
            self.assertEqual(sum(served),r.TOTAL)
            self.assertEqual(seen,list(range(1,10)))
            self.assertFalse(list((r.ROOT/"tmp").iterdir()))
            with self.assertRaisesRegex(ValueError,"receipt"):
                r.score(plan,requests)
            path=r.location(1)
            batch=r.read(path)
            batch["rows"][0]["text"]="different"
            batch["sha256"]=r.digest(batch["rows"])
            original=path.read_bytes()
            path.write_text(json.dumps(batch),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"token/text mismatch"):
                r.seal(plan,requests)
            path.write_bytes(original)
            r.seal(plan,requests)
            path.write_text(json.dumps(batch),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"changed sealed"):
                r.score(plan,requests)
            path.write_bytes(original)
            labels=r.SPLIT.with_name("held.labels.jsonl")
            labels.write_text("".join(json.dumps(dict(id=q,answers=["The cat."]))+"\n"
                            for q in r.read(r.SPLIT)["held"]),encoding="utf8")
            with patch.object(r,"LABEL_SHA",r.sha(labels)):
                r.score(plan,requests)
                r.score(plan,requests)
            self.assertNotIn("mock",r.MATRIX.read_text())
            for rows in r.read(r.MATRIX)["runs"].values():
                self.assertEqual([s["em"] for s in rows],[1,0,0])
                self.assertEqual([s["f1"] for s in rows],[1,0,2/3])
                self.assertFalse(rows[1]["parsable"])


if __name__=="__main__":
    unittest.main()
