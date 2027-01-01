"""In-memory orchestration tests only. No GPU frameworks or private inputs."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import os
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import worker as w
from test_collect55 import Fake
from test_synth import Characters, ROOT, frozen

PIN = "1"*64
ARGS = ("root","receipts","S-s1",PIN)
c = w.c


class Test(unittest.TestCase):
    def stub(self,obj,key,value):
        mock = patch.object(obj,key,value)
        mock.start()
        self.addCleanup(mock.stop)

    def setUp(self):
        offline = patch.dict(os.environ,{"HF_HUB_OFFLINE":"1"})
        offline.start()
        self.addCleanup(offline.stop)
        self.stub(w,"_used",False)
        self.logs = {}
        api = frozen(ROOT)
        tok = Characters()
        rows = c.synth.build(api,tok,[2,1])
        m = c.synth.manifest(rows)
        self.stub(c,"MANIFEST",c.digest(m))
        ctx = NS(source=Path("unused"),root=Path("root"),tokenizer=tok,api=api,
                 request=api.Request,rows=rows,manifest=m)
        self.ctx = ctx
        self.stub(w,"_prepare",lambda *a:ctx)

    def save(self,key,data):
        self.assertNotIn(key,self.logs)
        self.logs[key] = data

    def test_hf_and_same_process_rejection(self):
        self.stub(w,"_load_hf",lambda ctx:object())
        self.stub(w.ident,"file_sha",lambda p:"2"*64)
        self.stub(w.ident,"model_files",w.ident.snapshot)
        self.stub(w.ident,"source",lambda *a,**kw:self.ctx.source)
        self.stub(c,"hf_reference",lambda *a:dict(hf_off=[],hf_on=[]))
        w.hf(*ARGS,self.save)
        self.assertEqual(list(self.logs),["hf"])
        self.assertEqual(self.logs["hf"]["receipt_sha256"],PIN)
        self.assertEqual(set(self.logs["hf"]["runs"]),{"hf_off","hf_on"})
        with self.assertRaises(ValueError):
            w.serve(*ARGS,"export",8,self.save)

    def serving(self, *, drift=False, empty=False):
        e = Fake(self.ctx.rows)
        e.stops = [2,1]
        e.tokenizer = self.ctx.tokenizer
        e.closed = False
        e.close = lambda:setattr(e,"closed",True)
        def rpc(name,args):
            self.assertEqual((name,args),("a42_adapter_slots",(8,)))
            self.assertEqual(e.t,1)
            return [dict(adapter_in_slot=True,nonzero_modules=0 if empty else 32)]
        e.llm = NS(collective_rpc=rpc)
        def select(engine,export,step):
            self.assertEqual((engine,export,step),(e,"export",8))
            e.lora = NS(lora_int_id=step)
        self.stub(w,"_serving",lambda ctx:(e,select))
        self.stub(w.ident,"preflight",lambda **kw:dict(caps=w.CAPS))
        def bind(engine,**kwargs):
            self.assertEqual(kwargs["receipt_sha256"],PIN)
            self.assertEqual(kwargs["mode"],"reader")
            return dict(caps=w.CAPS,changed=drift and bool(self.logs))
        self.stub(w.ident,"bind",bind)
        return e

    def test_stream_and_slots(self):
        e = self.serving()
        w.serve(*ARGS,"export",8,self.save)
        self.assertTrue(e.closed)
        self.assertEqual(list(self.logs),["identity",*c.activation.RUNS[2:]])
        for k in c.activation.RUNS[2:]:
            block = self.logs[k]
            self.assertEqual(set(block),{"rows","budget","slots"})
            self.assertEqual(block["slots"] is None,k in ("off","off_repeat"))
            self.assertEqual(len(block["rows"]),64)
            self.assertEqual(block["budget"]["requests"],sum(r["completion_tokens"] for r in self.ctx.rows))

    def test_slot_failure(self):
        e = self.serving(empty=True)
        with self.assertRaisesRegex(ValueError,"adapter absent"):
            w.serve(*ARGS,"export",8,self.save)
        self.assertTrue(e.closed)
        self.assertEqual(list(self.logs),["identity","off","on"])

    def test_slot_at_first_active_batch(self):
        events = []
        def generate(q,temperature):
            events.append((q,temperature))
            return q
        def rpc(name,args):
            events.append("rpc")
            return [{"nonzero_modules":1}]
        engine = NS(lora=NS(lora_int_id=7),generate=generate,llm=NS(collective_rpc=rpc))
        probe = w._SlotProbe(engine,7)
        for flag in (False,True,True,False):
            q = [NS(adapter=flag)]
            self.assertIs(probe.generate(q,1.),q)
        self.assertEqual(events.count("rpc"),1)
        self.assertEqual(events[2],"rpc")

    def test_hf_config_and_layers(self):
        ref = dict(r=16,lora_alpha=32,lora_dropout=0,bias="none",
                   target_modules=["k_proj","v_proj"],peft_version="test")
        self.stub(w.ident,"read",lambda p:ref)
        def layer():
            return NS(training=False,merged=False,disable_adapters=False,active_adapters=["default"],
                      lora_A={"default":1},lora_B={"default":1},scaling={"default":2})
        for fault in ("valid","path","attention","config","merged","disabled","active","version"):
            layers = [layer() for _ in range(128)]
            text = NS(_attn_implementation="sdpa")
            config = NS(use_cache=False,name_or_path=str(w.ident.snapshot("qwen")),
                        get_text_config=lambda:text)
            base = NS(dtype="bf16",device=NS(type="cuda"),config=config)
            peft = NS(**ref)
            policy = NS(training=False,get_base_model=lambda:base,peft_config={"default":peft},
                        active_adapters=["default"],modules=lambda:layers)
            if fault=="path": config.name_or_path = "unknown"
            if fault=="attention": text._attn_implementation = "eager"
            if fault=="config": peft.r = 8
            if fault=="merged": layers[-1].merged = True
            if fault=="disabled": layers[0].disable_adapters = True
            if fault=="active": policy.active_adapters.append("other")
            args = (policy,Path("unused"),"sdpa","bf16","bad" if fault=="version" else "test")
            if fault=="valid":
                w._check_hf(*args)
            else:
                with self.assertRaises(ValueError):
                    w._check_hf(*args)

    def test_drift(self):
        e = self.serving(drift=True)
        with self.assertRaisesRegex(ValueError,"identity"):
            w.serve(*ARGS,"export",8,self.save)
        self.assertTrue(e.closed)

    def test_callback_failure_closes_engine(self):
        e = self.serving()
        def stop(label,data):
            raise OSError("journal unavailable")
        with self.assertRaises(OSError):
            w.serve(*ARGS,"export",8,stop)
        self.assertTrue(e.closed)


if __name__=="__main__":
    unittest.main()
