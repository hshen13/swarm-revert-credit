"""Synthetic CPU fixtures for the continuation audit. No model, labels or network."""
import copy
import os
from contextlib import ExitStack,redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from unittest import TestCase,main
import sys
if os.name=="nt":
    sys.modules.setdefault("resource",SimpleNamespace())
import audit_branches as a

class Tokenizer:
    texts={10:"VALUE: Mira",11:"VALUE: Kyoto",12:"ANSWER: Kyoto",13:"NONE",14:"MORE"}
    def apply_chat_template(self,messages,**kwargs):
        return [5,int(a.digest(messages)[:6],16)]
    def decode(self,ids,**kwargs):
        return self.texts[ids[0]]

class Engine:
    tokenizer=Tokenizer()
    stops=[99]
    def __init__(self,duplicate=True):
        self.duplicate=duplicate
        self.requests=[]
    def generate(self,requests):
        out=[]
        for q in requests:
            self.requests.append(q)
            if a.is_answerer(q):
                token=12
            elif not self.duplicate and not q.action.endswith(":0"):
                token=13
            else:
                token=10 if q.action.startswith("wave:1:") else 11
            out.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,cap=q.cap,
                text=self.tokenizer.texts[token],thinking=False,temperature=.7,adapter=q.adapter,
                prompt_ids=a.Engine.input_ids(self,q),completion_ids=[token,99],finish="stop",
                prompt_tokens=2,cached_prompt_tokens=0,completion_tokens=2,
                start=1.,end=2.,sequence_start=1.,sequence_end=2.))
        return out

class Tests(TestCase):
    def setUp(self):
        self.item=a.ev.Visible("musique:toy","Where was Luma founded?",
              tuple(["Origin\nMira started Luma in Kyoto."]*16))
        self.row=a.ev.swarm_row(Engine(),self.item,True)
        self.board=self.row["waves"][-1]["board"]

    def event(self,idx):
        wave,reader=a.key(self.board[idx])
        controls=a.edit_boards(self.item,self.row,(wave,reader))
        return dict(problem=self.item.id,seed=1,wave=wave,reader=reader,index=idx,
                    dup=controls["duplicate_re_admitted"],control_sha256=a.digest(controls))

    def test_original_and_legacy_duplicate(self):
        a.check_saved(self.item,self.row)
        self.assertEqual([c["value"] for c in self.board],["Mira","Kyoto"])
        output=a.edit_boards(self.item,self.row,a.key(self.board[0]))
        self.assertEqual(output["edit"],[])
        self.assertEqual(output["removed"],[0,1])
        self.assertTrue(output["duplicate_re_admitted"])
        self.assertEqual(output["inserted"][0],[1,1])
        self.assertEqual(output["repair"][0]["value"],"Mira")
        self.row["generated_calls"][0]["adapter"]=False
        with self.assertRaises(ValueError):
            a.check_saved(self.item,self.row)

    def test_no_duplicate_and_early_final(self):
        row=a.ev.swarm_row(Engine(False),self.item,True)
        board=row["waves"][-1]["board"]
        out=a.edit_boards(self.item,row,a.key(board[0]))
        self.assertFalse(out["duplicate_re_admitted"])
        self.assertEqual(out["repair"],out["edit"])
        branch=a.continuation(self.item,row,a.key(board[0]),3)
        engine=Engine(False)
        result=a.run_branches(engine,{0:branch})[0]
        self.assertEqual(result["board"],[])
        self.assertEqual(result["final_wave"],2)
        self.assertEqual(engine.requests[0].action,"wave:2:answerer")

    def test_repair_requires_trigger(self):
        row=copy.deepcopy(self.row)
        for write in row["waves"][1]["readers"]:
            if write["check"] in a.DUP:
                write["triggers"]=[]
        out=a.edit_boards(self.item,row,a.key(self.board[1]))
        self.assertTrue(out["duplicate_re_admitted"])
        self.assertEqual(out["repair"],out["edit"])

    def test_four_offsets_and_matched_readout(self):
        root=a.key(self.board[0])
        branches={j:a.continuation(self.item,self.row,root,j) for j in a.OFFSETS}
        engine=Engine()
        result=a.run_branches(engine,branches)
        self.assertEqual(len(result),4)
        self.assertTrue(all(a.key(r["board"][0])==(1,1) for r in result.values()))
        for req in engine.requests:
            self.assertTrue(req.adapter)
            self.assertFalse(req.action.startswith("wave:1:"))
        action=engine.requests[0].action
        subset=[q for q in engine.requests if q.action==action]
        self.assertEqual([q.seed for q in subset],[subset[0].seed+j for j in a.OFFSETS])
        queries=[a.readout(self.item,self.row,b) for b in (self.board,[],result[0]["board"])]
        self.assertEqual(len({q.seed for q in queries}),1)
        self.assertTrue(all(q.adapter and q.cap==16 and "MORE" not in q.text for q in queries))

    def test_restart_and_tamper(self):
        events=[self.event(0),self.event(1)]
        trace=a.Trace(Engine())
        payload=({self.item.id:self.item},{self.item.id:self.row})
        expected=a.process_batch(trace,events,*payload,{})
        actual=a.process_batch(a.Trace(history=trace.history,tokenizer=Tokenizer(),stops=[99]),
                               events,*payload,{})
        self.assertEqual(expected,actual)
        self.assertEqual(len(expected[0]["answers"]),7)
        self.assertEqual(expected[0]["readout_keys"][0],expected[1]["readout_keys"][0])
        trace.history[0][0]["seed"]+=1
        with self.assertRaises(ValueError):
            a.process_batch(a.Trace(history=trace.history),events,*payload,{})

    def test_sign_and_no_raw_identifiers(self):
        event=self.event(0)
        result=dict(index=0,boards=a.edit_boards(self.item,self.row,a.key(self.board[0])),
                    answers=["Kyoto",None,"Kyoto","Eight","Kyoto","Nine",None],truncated=[False]*7)
        row=a.grade(event,result,dict(id=self.item.id,answers=["Kyoto"]),0,1)
        self.assertEqual(row["edit_credit"],1)
        self.assertEqual(row["repair_credit"],0)
        self.assertEqual(row["rerun_credits"],[1,0,1,1])
        self.assertTrue(all(isinstance(v,int) or all(isinstance(x,int) for x in v) for v in row.values()))

    def test_committed_batch_restart_and_seal(self):
        import verify_runs
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as name,ExitStack() as ctx:
            root=Path(name)
            ctx.enter_context(redirect_stdout(StringIO()))
            for k,v in dict(OUT=root/"results",OLD=root/"old",SEEDS=(1,),N=2,BATCH=1).items():
                ctx.enter_context(patch.object(a,k,v))
            a.OUT.mkdir()
            ck=a.checkpoint(1)
            for f in ("adapter_config.json","adapter_model.safetensors"):
                a.commit(ck/f,dict(fake=True))
            fingerprints=a.checkpoint_digest(ck)
            engine=Engine()
            engine.stack=dict(offline=True)
            engine.reset_cache=lambda:True
            engine.close=lambda:None
            for k,v in dict(EXPORT={1:fingerprints["adapter_model.safetensors"]},
                            resident_engine=lambda *args,**kw:engine,qwen_serving_adapter=lambda p:p,
                            select_adapter=lambda *args:None).items():
                ctx.enter_context(patch.object(a,k,v))
            ctx.enter_context(patch.object(a.ev,"probe",return_value={"synthetic":1}))
            ctx.enter_context(patch.object(verify_runs,"tokenizer_setup",return_value=(Tokenizer(),engine.stops)))
            data=({self.item.id:self.item},{1:{self.item.id:self.row}},
                  {1:{"adapter":fingerprints}},{1:{"stack":engine.stack,"template":{"synthetic":1}}},
                  [self.event(0),self.event(1)],"fake-sample")
            a.generate(data,[1],1,float("inf"))
            with self.assertRaises(ValueError):
                a.reconstruct(data)
            a.generate(data,[1],0,float("inf"))
            count=len(engine.requests)
            a.generate(data,[1],0,float("inf"))
            self.assertEqual(len(engine.requests),count)
            receipt,records=a.reconstruct(data)
            self.assertEqual(len(records),2)
            self.assertEqual(receipt["requests"],count)
            self.assertEqual(receipt["readout_slots"],14)
            self.assertEqual(receipt["continuations"],8)
            a.commit(a.OUT/"receipt.json",receipt)
            with self.assertRaises(ValueError):
                a.generate(data,[1],0,float("inf"))

if __name__=="__main__":
    main(verbosity=2)
