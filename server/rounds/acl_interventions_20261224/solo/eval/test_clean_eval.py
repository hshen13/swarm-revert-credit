"""CPU-only synthetic tests, isolated from all real outputs. Run from clean experiment root."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch
import os

if os.name == "nt":
    sys.modules.setdefault("resource",SimpleNamespace())
    sys.modules.setdefault("fcntl",SimpleNamespace(LOCK_EX=1,flock=None))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_eval import (Visible,first_deal,load_inputs,reference,parse_single,swarm_row,single_batch,
                      generate,plan_for,probe)
from clean_io import commit,digest,read,sha,predictions
from score_eval import row_score,score_saved
from compare_caps import compare


class Tokenizer:
    def apply_chat_template(self,msgs,enable_thinking,**kw):
        return [1] if enable_thinking else [2]

    def decode(self,ids,**kw):
        return "<think>\n" if ids[-1]==1 else "<think>\n\n</think>\n\n"


class Fake:
    stack={"fake":True}
    load_seconds=0.01
    tokenizer=Tokenizer()
    def __init__(self,adapter=False):
        self.adapter=adapter

    def reset_cache(self):
        return True

    def close(self):
        pass

    def generate(self,requests):
        out=[]
        for q in requests:
            text="ANSWER: Kyoto"
            if ":reader:" in q.action:
                evidence=q.text.partition("Your evidence:\n")[2].partition("\n\n")[0]
                if "Mira started Luma." in evidence:
                    text="VALUE: Mira"
                elif "Mira was born" in evidence and "board value(s): Mira" in q.text:
                    text="VALUE: Kyoto"
                else:
                    text="NONE"
            if q.thinking:
                text="private.\n</think>\n"+text
            out.append(dict(problem=q.problem,action=q.action,seed=q.seed,cap=q.cap,
                            start=1.,end=2.,sequence_end=1.8,sequence_start=1.1,
                            prompt_tokens=1,cached_prompt_tokens=0,completion_tokens=2,
                            completion_ids=[714,8],prompt_ids=[1 if q.thinking else 2],
                            finish="stop",text=text,thinking=q.thinking,adapter=self.adapter,
                            temperature=0.7))
        return out


class TestDriver(TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.item=Visible("musique:synthetic","Where was the founder of Luma born?",
                          ("Origin\nMira started Luma.","Mira\nMira was born in Kyoto."))
        self.gold={"id":self.item.id,"answers":["Kyoto"],"last_hop_paragraph":1,"last_hop_aliases":["Kyoto"]}
        self.spec=self.root/"split.json"
        self.policy=self.root/"held.inputs.jsonl"
        commit(self.spec,dict(train=["musique:train"],dev=["musique:dev"],held=[self.item.id]))
        commit(self.policy,dict(id=self.item.id,question=self.item.question,evidence=self.item.evidence))
        self.args=SimpleNamespace(dev=False,split=self.spec,limit=None,arm="base",out=self.root/"base",
                                  checkpoint=None,batch_size=8)

    def test_reject_label(self):
        self.policy.write_text(json.dumps(read(self.policy)|dict(supporting=[1])))
        with self.assertRaises(ValueError):
            load_inputs(self.args)

    def test_gen(self):
        item=load_inputs(self.args)[2][0]
        self.assertFalse(hasattr(item,"answers"))
        self.assertEqual(item.policy_input().supporting,())
        self.assertEqual(len(first_deal(item)),16)
        record=swarm_row(Fake(True),item,True)
        self.assertFalse(record["waves"][0]["board_before"])
        self.assertNotIn("em",record)
        self.assertEqual(len(record["waves"]),3)
        self.assertEqual(record["calls"],18)
        result=row_score(item,self.gold,record,{"mode":"swarm","adapter":{}})
        self.assertEqual((result["em"],result["exact_first_wave"],result["hop_first_wave"]),(1,2,2))
        record["waves"][-1]["board"][0]["value"]="CORRUPT"
        with self.assertRaises(ValueError):
            row_score(item,self.gold,record,{"mode":"swarm","adapter":{}})

    def test_old_references(self):
        from swarm.ours_v3 import reference_request,PLAN
        for mode,oldlimit,original in (("direct",512,"no_thinking"),("default",1024,"default")):
            self.assertEqual(reference(self.item,mode,oldlimit),reference_request("qwen35_9b",original,self.item,read(PLAN)))
            self.assertFalse(reference(self.item,mode,4096).thinking)
        self.assertTrue(reference(self.item,"thinking",1024).thinking)
        self.assertEqual(reference(self.item,"thinking",8192).seed,reference(self.item,"default",1024).seed)
        self.assertIsNone(parse_single({"text":"ANSWER: private","thinking":True}))
        self.assertEqual(parse_single({"text":"ANSWER: private\n</think>\nANSWER: Kyoto","thinking":True}),"Kyoto")
        self.assertEqual(probe(Tokenizer())["True"]["prefix_state"],"open")

    def test_disjoint(self):
        self.spec.write_text(json.dumps(dict(train=[self.item.id],dev=[],held=[self.item.id])))
        with self.assertRaises(ValueError):
            load_inputs(self.args)

    def test_closure(self):
        # Synthetic engine and source fingerprints, without model initialization.
        a=self.args
        directories=[]
        for label in ("base","thinking-1024","thinking-4096","thinking-8192"):
            a.arm=label
            a.out=self.root/label
            role,source,items=load_inputs(a)
            if label!="base":
                directories.append(a.out)
            module=SimpleNamespace(resident_engine=lambda base,**kw:Fake(),select_adapter=None,
                                   qwen_serving_adapter=None)
            from swarm.runtime import ROOT
            with patch("run_eval.Path.cwd",return_value=ROOT):
                plan=plan_for(a,role,source,items)
            with patch.dict(sys.modules,{"swarm.ours_a12":module,"swarm.ours_a42":module}):
                generate(a,plan,items)
                generate(a,plan,items)
                saved=read(a.out/"generated.json")
                (a.out/"generated.json").unlink()
                generate(a,plan,items)
                self.assertEqual(saved,read(a.out/"generated.json"))
            self.assertFalse((a.out/"scores.json").exists())
        summary=compare(directories)
        self.assertEqual([x["short_is_prefix"] for x in summary["pairs"]],[1,1,1])
        commit(self.root/"held.labels.jsonl",self.gold)
        for label in ("base","thinking-1024","thinking-4096","thinking-8192"):
            a.arm=label
            a.out=self.root/label
            score_saved(a,*load_inputs(a))
            self.assertEqual(read(a.out/"scores.json")["correct"],1)
        path=a.out/"batches/0001.json"
        path.write_text("{}")
        with self.assertRaises(ValueError):
            predictions(a.out)


if __name__=="__main__":
    main()
