"""CPU-only synthetic checks for engine53. No checkpoints, data split or accelerator."""
from copy import deepcopy
from dataclasses import dataclass, replace, asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine53 import Grouped, SYSTEM, digest, native_stops, stable_seed
STOPS = [1,130073]


class Tokenizer:
    eos_token_id = 1

    def apply_chat_template(self,messages,**opts):
        assert opts==dict(tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False)
        assert [m["role"] for m in messages]==["system","user"]
        return [0]+list(map(ord,"|".join(m["content"] for m in messages)))

    def decode(self,ids,skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(map(chr,ids))


@dataclass(frozen=True)
class Query:
    problem: str
    episode: str
    action: str
    seed: int
    cap: int
    adapter: bool
    text: str = "Synthetic test."
    thinking: bool = False
    system: str = SYSTEM
    temperature: float | None = None
    input_ids: list | None = None
    stop_text: str | None = None
    min_tokens: int = 0
    prompt_score_tokens: int = 0
    prompt_score_tokenwise: bool = False
    logprobs: int | None = None
    logprob_token_ids: tuple = ()
    card_token_limit: int | None = None
    force_first_token: int | None = None
    thinking_token_limit: int | None = None
    visible_token_limit: int | None = None


def req(mode,name="wave:1:reader:0",problem="q5",caps=(32,16)):
    e = f"I8:A1:16:{problem}:2"
    answering = name.endswith("answerer")
    return Query(problem,e,name,stable_seed(e,name),caps[int(answering)],not answering or mode=="both")


class Live:
    def __init__(self,mode="base",predict=None,mutate=None):
        self.lora = None if mode=="base" else SimpleNamespace(lora_int_id=1,lora_name="example")
        self.stops = list(STOPS)
        self.tokenizer = Tokenizer()
        self.calls = []
        self.predict = predict
        self.mutate = mutate

    def generate(self,qs,temperature):
        assert temperature==.7
        rows = []
        self.calls.append(deepcopy(qs))
        for i,q in enumerate(qs):
            ids = [0]+list(map(ord,q.system+"|"+q.text))
            text = self.predict(q) if self.predict else "NONE"
            cut = q.problem=="cut"
            text = "u"*q.cap if cut else text
            tokens = list(map(ord,text))+([] if cut else [STOPS[i%2]])
            assert len(tokens)<=q.cap
            rows.append(dict(problem=q.problem,episode=q.episode,action=q.action,seed=q.seed,
                     cap=q.cap,adapter=self.lora is not None and q.adapter,thinking=False,temperature=.7,
                     prompt_ids=ids,completion_ids=tokens,prompt_tokens=len(ids),completion_tokens=len(tokens),
                     cached_prompt_tokens=i%3,text=text,finish="length" if cut else "stop",
                     start=1.,end=1.1,sequence_start=1.,sequence_end=1.1,wall_seconds=.1))
        if self.mutate:
            self.mutate(rows)
        return rows


def reseal(archive):
    archive["sha256"] = digest({k:v for k,v in archive.items() if k!="sha256"})


class TestEngine(unittest.TestCase):
    def test_native_stops(self):
        root = Path("synthetic")
        with patch.object(Path,"is_file",return_value=True), patch.object(
                Path,"read_bytes",return_value=b'{"eos_token_id":[1,130073,1]}'):
            self.assertEqual(native_stops(root,Tokenizer()),STOPS)
        with patch.object(Path,"is_file",return_value=False), patch.object(
                Path,"read_bytes",return_value=b'{"text_config":{"eos_token_id":8}}'):
            self.assertEqual(native_stops(root,Tokenizer()),[8,1])

    def test_modes_caps_tails_costs_and_replay(self):
        for mode in ("base","reader","both"):
            for caps in ((32,16),(64,32)):
                with self.subTest(mode=mode,caps=caps):
                    live = Live(mode)
                    proxy = Grouped(live.tokenizer,STOPS,mode,engine=live,caps=caps)
                    r = req(mode,caps=caps)
                    a = req(mode,"wave:4:answerer",caps=caps)
                    schedule = [[r,req(mode,problem="x",caps=caps),req(mode,problem="cut",caps=caps)],
                                [a],[r],[a]]
                    outputs = [proxy.generate(g) for g in schedule]
                    self.assertEqual(live.calls,schedule)
                    flat = sum(outputs,[])
                    self.assertEqual(len(set(c["request_id"] for c in flat)),6)
                    self.assertEqual(outputs[0][0]["request"],digest(asdict(r)))
                    self.assertEqual(outputs[0][0]["request"],outputs[2][0]["request"])
                    self.assertEqual(outputs[0][0]["adapter"],mode!="base")
                    self.assertEqual(outputs[1][0]["adapter"],mode=="both")
                    self.assertEqual(outputs[0][1]["completion_ids"][-1],130073)
                    self.assertEqual(outputs[0][2]["completion_tokens"],caps[0])
                    self.assertEqual(outputs[0][1]["text"],"NONE")
                    archive = json.loads(json.dumps(proxy.finish()))
                    stats = archive["stats"]
                    self.assertEqual(stats["submissions"],[3,1,1,1])
                    self.assertEqual(stats["calls"],6)
                    self.assertEqual(stats["cut"],1)
                    self.assertEqual(stats["adapted_calls"],dict(base=0,reader=4,both=6)[mode])
                    self.assertEqual(stats["roles"]["answerer"]["completion_tokens"],10)
                    self.assertEqual(stats["roles"]["reader"]["completion_tokens"],15+caps[0])
                    self.assertEqual(stats["total_tokens"],6*(2+len(SYSTEM)+len(r.text))+25+caps[0])
                    self.assertEqual(stats["uncached_tokens"],stats["total_tokens"]-3)
                    replay = Grouped(live.tokenizer,STOPS,mode,saved=archive,caps=caps)
                    self.assertEqual([replay.generate(g) for g in schedule],outputs)
                    self.assertEqual(replay.finish(),archive)
                    with self.assertRaises(ValueError): replay.generate([r])

    def test_mismatched_request_or_policy(self):
        q = req("base")
        for bad in [replace(q,cap=64),replace(q,adapter=False),replace(q,system="changed"),
                    replace(q,thinking=True),replace(q,seed=9),replace(q,stop_text="stop"),
                    replace(q,temperature=.8),replace(q,input_ids=[1]),replace(q,text="x"*40960),
                    replace(q,episode="invalid")]:
            live = Live()
            with self.assertRaises(ValueError):
                Grouped(Tokenizer(),STOPS,engine=live).generate([bad])
            self.assertFalse(live.calls)
        with self.assertRaises(ValueError):
            Grouped(Tokenizer(),STOPS,mode="reader",engine=Live())
        with self.assertRaises(ValueError):
            Grouped(Tokenizer(),STOPS,engine=Live("both"))
        with self.assertRaises(ValueError):
            Grouped(Tokenizer(),STOPS,engine=Live()).generate([q,q])
        with self.assertRaises(ValueError):
            Grouped(Tokenizer(),STOPS,engine=Live()).generate([req("both","wave:2:answerer")])
        live = Live("reader")
        proxy = Grouped(Tokenizer(),STOPS,mode="reader",engine=live)
        live.lora.lora_int_id += 1
        with self.assertRaises(ValueError): proxy.generate([q])

    def test_bad_responses(self):
        for field,x in (("adapter",True),("finish","length"),("completion_tokens",3),
                        ("cached_prompt_tokens",-1),("prompt_tokens",1),("prompt_ids",[1]),
                        ("completion_ids",[1,1,1,1,1]),("text","wrong"),("temperature",.6),
                        ("action","wave:1:reader:2")):
            live = Live(mutate=lambda rows:rows[0].update({field:x}))
            proxy = Grouped(Tokenizer(),STOPS,engine=live)
            with self.assertRaises(ValueError): proxy.generate([req("base")])
            with self.assertRaises(ValueError): proxy.finish()

    def test_tamper_and_missing_group(self):
        q = req("base")
        proxy = Grouped(Tokenizer(),STOPS,engine=Live())
        proxy.generate([q])
        archive = proxy.finish()
        for field,x in (("input_hash","wrong"),("request_id","wrong"),("request","wrong"),
                        ("completion_ids",[1]),("completion_hash","wrong"),("group",2),("text","bad"),
                        ("adapter",True),("uncached_tokens",99),("position",4)):
            corrupt = deepcopy(archive)
            corrupt["groups"][0][0][field] = x
            with self.assertRaises(ValueError): Grouped(Tokenizer(),STOPS,saved=corrupt)
            reseal(corrupt)
            replay = Grouped(Tokenizer(),STOPS,saved=corrupt)
            with self.assertRaises(ValueError): replay.generate([q])
        with self.assertRaises(ValueError): Grouped(Tokenizer(),STOPS,saved=archive).finish()
        with self.assertRaises(ValueError):
            Grouped(Tokenizer(),STOPS,saved=archive).generate([replace(q,text="other")])
        with self.assertRaises(ValueError): Grouped(Tokenizer(),STOPS,saved=archive,mode="reader")
        with self.assertRaises(ValueError): Grouped(Tokenizer(),STOPS,saved=archive,caps=(64,32))
        changed = deepcopy(archive)
        changed["stats"]["calls"] += 1
        reseal(changed)
        replay = Grouped(Tokenizer(),STOPS,saved=changed)
        replay.generate([q])
        with self.assertRaises(ValueError): replay.finish()

    def test_frozen_branches(self):
        # Optional integration with locally mirrored, pinned A13 source, not model weights.
        sys.path[:0] = [str(HERE.parent/"relay51"),str(HERE.parent/"relay52")]
        from test_fixture import ROOT, frozen, make, as_item, Scripted
        import branches, fixed
        if not (ROOT/"ours_a13_relay.py").is_file():
            self.skipTest("pinned A13 sources unavailable")
        api = frozen(ROOT)
        v,k = make("distinct_titles",0,0,[2,0,1],[1,0,2],False,1)
        item = as_item(v,"opaque0",task_type=api.TaskInput)
        for mode,runner in [(m,r) for m in ("base","reader","both") for r in (branches,fixed)]:
            def execute(proxy):
                return runner.run(api,proxy,[item],[(k["primary"],k["backup"])],
                                    ordinal=1,train_answerer=mode=="both")
            live = Live(mode,Scripted().predict)
            engine = Grouped(live.tokenizer,STOPS,mode,engine=live)
            rows = execute(engine)
            archive = json.loads(json.dumps(engine.finish(),allow_nan=False))
            replay = Grouped(live.tokenizer,STOPS,mode,saved=archive)
            self.assertEqual(execute(replay),rows)
            self.assertEqual(replay.finish(),archive)
            n = sum(len(branch[0]["audit52"]["calls"]) for branch in rows.values())
            self.assertEqual(n,archive["stats"]["calls"])
            if runner is fixed:
                self.assertEqual(archive["stats"]["roles"]["answerer"]["calls"],7)
                self.assertTrue(all(r[0]["waves"][-1]["wave"]==4 for r in rows.values()))
            self.assertEqual(sum(c["action"].startswith("wave:1:")
                                 for group in archive["groups"] for c in group),32)


if __name__=="__main__":
    unittest.main()
