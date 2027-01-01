"""Synthetic local tests of identity54. No dataset, models, inference or GPU required."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import identity54 as I

EVIDENCE = HERE.parent/"evidence"
MIRROR = HERE.parents[4]/"swarm-revert-credit/server/rounds/clean_qa_20261221"
RUN = "S-s1"


def put(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw = payload if isinstance(payload,bytes) else json.dumps(payload).encode()
    path.write_bytes(raw)
    return I.sha(raw)


def write_adapter(directory,prefix,reverse=False):
    header = {"__metadata__":{"format":"pt"}}
    blob = bytearray()
    for i in (reversed(range(256)) if reverse else range(256)):
        key = prefix+str(i//2)+".projection.lora_"+("AB"[i%2])+".weight"
        b = struct.pack("<f",float(i))
        header[key] = dict(dtype="F32",shape=[1,1],data_offsets=[len(blob),len(blob)+len(b)])
        blob.extend(b)
    encoded = json.dumps(header).encode()
    encoded += b" "*((-len(encoded))%8)
    return put(directory/I.WEIGHT,struct.pack("<Q",len(encoded))+encoded+bytes(blob))


def tokenizer(model):
    return NS(name_or_path=str(I.snapshot(model)),chat_template="synthetic",
              backend_tokenizer=NS(to_str=lambda:"synthetic"),bos_token_id=0,
              eos_token_id=I.MODELS[model][3][0],pad_token_id=0,apply_chat_template=lambda *a,**kw:[7,8])


def engine(model,export):
    k,_,_,stops = I.MODELS[model]
    model_path = str(I.snapshot(model))
    cfg = NS(model_config=NS(model=model_path,tokenizer=model_path,max_model_len=40960,
                       dtype="torch.bfloat16",enforce_eager=False,seed=20261126),
             scheduler_config=NS(max_num_seqs=64,max_num_batched_tokens=16384,async_scheduling=False),
             cache_config=NS(block_size=16,enable_prefix_caching=True,gpu_memory_utilization=.45),
             lora_config=NS(max_lora_rank=16))
    return NS(key=k,tokenizer=tokenizer(model),max_context=40960,record_token_timing=True,
              prime_shared_prefixes=False,prefix_warmups=[],stops=list(stops),
              stack=dict(I.stack_expected(model),cache_block_size=16,gpu_memory_utilization=.45),
              llm=NS(llm_engine=NS(vllm_config=cfg)),lora=None if export is None else
              NS(lora_name="update-8",lora_int_id=8,lora_path=str(export)))


class Pins(unittest.TestCase):
    def test_real_approved_anonymous_receipts(self):
        folder = EVIDENCE/"fit50/verified/wiki"
        if not folder.is_dir():
            self.skipTest("no local anonymous evidence")
        rows = (EVIDENCE/"fit50/locked.sha256").read_text().splitlines()
        for ds in ("musique","hotpot","wiki"):
            value, = [s.split()[0] for s in rows if s.endswith(f"/fit50/{ds}/runtime.sha256")]
            self.assertEqual(value,I.RUNTIMES["qwen",ds])
        checks = set()
        for (ds,name),pin in I.RECEIPTS.items():
            h,ck = I.receipt(folder,name,ds,I.RUNTIMES["qwen",ds])
            self.assertEqual(h,pin)
            checks.add(ck[I.WEIGHT])
        self.assertEqual(len(checks),4)
        with self.assertRaises(ValueError):
            I.receipt(folder,RUN,"wiki",I.RUNTIMES["qwen","wiki"],"0"*64)
        with self.assertRaises(ValueError):
            I.receipt(folder,"RD-s2","wiki",I.RUNTIMES["qwen","wiki"])

    def test_exact_historical_transform(self):
        if not (MIRROR/"code/swarm/ours_a42.py").exists():
            self.skipTest("no mirrored historical Python source")
        a,b = I.prefixes(MIRROR)
        self.assertEqual((a,b),("base_model.model.model.layers.","base_model.model.model.language_model.layers."))


class Binding(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home/"tree"
        self.approved = self.home/"receipts"
        self.src = self.root/f"adapters/clean_train/{RUN}/update_8"
        self.export = self.home/"isolated/vllm"
        self.start(patch.object(I,"HUB",self.home/"hub"))
        self.start(patch.dict(I.RUNTIMES,{}))
        self.start(patch.dict(I.FILES,{}))
        self.start(patch.dict(I.RECEIPTS,{}))
        self.start(patch.object(I.inspect,"getfile",return_value=str(self.root/"code/swarm/engine.py")))
        self.start(patch.object(I,"reference_identity",side_effect=lambda path:I.tokenizer_identity(
            tokenizer("qwen" if "Qwen" in str(path) else "mini"),path)))
        sw = {}
        for module in ("engine","runtime","ours_v4","ours_a13_relay","ours_a12","ordered_batch_v2"):
            sw[f"code/swarm/{module}.py"]=b"# unloaded fixture"
        a42 = b'def qwen_serving_adapter(checkpoint):\n    prefix = "plain."\n    serving_prefix = "serve."\n'
        sw["code/swarm/ours_a42.py"] = a42
        self.start(patch.object(I,"A42",I.sha(a42)))
        sw["plan/models.json"] = {k:dict(repo=repo,revision=rev,max_num_seqs=64)
                                for k,repo,rev,_ in I.MODELS.values()}
        sw["plan/a27_models.json"] = {}
        sw["plan/smoke_v4pp.json"] = {"requested_cache_block_size":16}
        manifest = "".join(f"{put(self.root/rel,b)}  {rel}\n" for rel,b in sw.items())
        rt = put(self.root/"runtime.sha256",manifest.encode())
        for key in I.RUNTIMES:
            I.RUNTIMES[key] = rt
        for model in ("qwen","mini"):
            path = I.snapshot(model)
            I.FILES[model] = {k:put(path/k,v) for k,v in {
                "config.json":dict(eos_token_id=I.MODELS[model][3]),"tokenizer.json":{},
                "model.safetensors.index.json":dict(weight_map=dict(x="a.safetensors")),
                "a.safetensors":b"test bytes"}.items()}
        cfg = dict(base_model_name_or_path=str(I.snapshot("qwen")),r=16,lora_alpha=32,lora_dropout=0.,
                   task_type="CAUSAL_LM",peft_type="LORA")
        put(self.export/I.CONFIG,cfg)
        write_adapter(self.export,"serve.",True)
        ck = {I.CONFIG:put(self.src/I.CONFIG,cfg),I.WEIGHT:write_adapter(self.src,"plain.")}
        receipt = dict(dataset="wiki",run=RUN,runtime=rt,initial=I.INIT,backend="trainer_union50",
                       optimizer_steps=64,rollouts=512,caps=[32,16],review=[],checkpoint=ck,
                       files={f"adapters/clean_train/{RUN}/update_8/{k}":v for k,v in ck.items()})
        I.RECEIPTS["wiki",RUN] = put(self.approved/(RUN+".json"),receipt)
        self.args = dict(root=self.root,receipts=self.approved,mode="reader",run=RUN,export=self.export,
                         adapter_id=8)

    def start(self,p):
        self.addCleanup(p.stop)
        return p.start()

    def test_valid(self):
        e = engine("qwen",self.export)
        self.assertEqual(I.source(self.root,self.approved,RUN),self.src)
        pre = I.preflight(tokenizer=e.tokenizer,**self.args)
        actual = I.bind(e,**self.args)
        self.assertEqual(actual,dict(pre,scripted=False,inference_stack=e.stack))
        self.assertEqual(actual["adapter"]["proof"]["tensors"],256)
        self.assertEqual(I.verify(actual,tokenizer=e.tokenizer,**self.args),actual)
        self.assertNotIn(str(self.home),json.dumps(actual))
        bad = deepcopy(actual)
        bad["train_answerer"] = True
        with self.assertRaises(ValueError):
            I.verify(bad,tokenizer=e.tokenizer,**self.args)

    def test_base_only(self):
        for model,ds in I.RUNTIMES:
            e = engine(model,None)
            rec = I.bind(e,root=self.root,model=model,dataset=ds)
            self.assertIsNone(rec["adapter"])
            self.assertEqual(rec["caps"],[32,16] if ds=="wiki" else [64,32])
        with self.assertRaises(ValueError):
            I.bind(engine("mini",self.export),model="mini",dataset="musique",**self.args)
        with self.assertRaises(ValueError):
            I.bind(engine("qwen",self.export),root=self.root)

    def test_stale_engine_or_adapter(self):
        for bad in (
                lambda e:setattr(e.lora,"lora_path",str(self.src)),
                lambda e:setattr(e.lora,"lora_int_id",2),
                lambda e:setattr(e.tokenizer,"chat_template","other"),
                lambda e:e.stops.pop(),
                lambda e:e.stack.update(enforce_eager=True),
                lambda e:e.stack.update(model_revision="old"),
                lambda e:setattr(e.llm.llm_engine.vllm_config.model_config,"model",str(self.root)),
                lambda e:setattr(e.llm.llm_engine.vllm_config.scheduler_config,"max_num_seqs",16),
                lambda e:setattr(e.llm.llm_engine.vllm_config.cache_config,"enable_prefix_caching",False)):
            e = engine("qwen",self.export)
            bad(e)
            with self.assertRaises(ValueError): I.bind(e,**self.args)
        e = engine("qwen",self.export)
        with self.assertRaises(ValueError): I.bind(e,**dict(self.args,mode="both"))
        put(I.snapshot("qwen")/"a.safetensors",b"changed")
        with self.assertRaises(ValueError): I.bind(e,**self.args)

    def test_tensors_and_config(self):
        e = engine("qwen",self.export)
        f = self.export/I.WEIGHT
        original = f.read_bytes()
        put(f,original[:-1]+bytes([original[-1]^1]))
        with self.assertRaises(ValueError): I.bind(e,**self.args)
        write_adapter(self.export,"wrong.",True)
        with self.assertRaises(ValueError): I.bind(e,**self.args)
        put(f,original)
        put(self.export/I.CONFIG,{})
        with self.assertRaises(ValueError): I.bind(e,**self.args)

    def test_frozen_answerer(self):
        rec = I.bind(engine("qwen",self.export),**self.args)
        pairs = dict(p0=[2,3])
        group = [dict(problem="p0",action="wave:1:reader:2",adapter=True),
                 dict(problem="p0",action="wave:2:reader:4",adapter=False),
                 dict(problem="p0",action="wave:4:answerer",adapter=False)]
        def archive():
            a = dict(mode="reader",stops=rec["tokenizer"]["stops"],caps=rec["caps"],groups=[group],
                     stats=dict(calls=3,adapted_calls=1))
            a["partners"] = dict(grouped_sha256=I.digest(a),mode="sources",pairs_sha256=I.digest(list(pairs.items())))
            return dict(a,sha256=I.digest(a))
        args = dict(pairs=pairs,partner_mode="sources")
        self.assertEqual(I.check_archive(rec,archive(),**args),dict(reader=2,answerer=1))
        group[-1]["adapter"] = True
        with self.assertRaises(ValueError): I.check_archive(rec,archive(),**args)


if __name__=="__main__":
    unittest.main()
