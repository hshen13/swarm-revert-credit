"""No-label base swarm interface check. Use the Qwen relay or adapted Mini workspace."""
from collections import Counter
from dataclasses import dataclass, asdict
import argparse
import json
import os
from pathlib import Path
import sys

from preflight import KEY, REV, SEED, digest, load_runtime, read, sha

DEVID = "611d619f7d57b3da3a167326e5f0edaca263e2da778d32f75f513aa1cdbe19da"
MUS = "a8aaccb955450a73be9dd64b7c7aafd7b144ec26335998266d16dedbceb6d193"
PINS = dict(musique=MUS,hotpot="0760513251660ef0fb38bd7a117dab863301fc7678bb495c9d4c7af22df0b76d",
            wiki="d2f5d1a9e2bdc109aad545a887c14a742c44dab7196cb540cc9d0b51c99ec006")
PROJECT = Path("/workspace/arr_swarm/rounds")
MODELS = dict(qwen=("qwen35_9b","c202236235762e1c871ad0ccb60c8ee5ba337b9a"),mini=(KEY,REV))


@dataclass(frozen=True)
class Visible:
    id: str
    question: str
    evidence: tuple

    def policy_input(self):
        from swarm.tasks import TaskInput
        return TaskInput(self.id,"T1",self.question,self.evidence,())


def items(path,ds):
    import hashlib
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==PINS[ds]
    rows = []
    for x in map(json.loads,data.splitlines()):
        assert set(x)=={"id","question","evidence"} and x["id"].startswith(ds+":")
        assert isinstance(x["question"],str) and x["question"] and type(x["evidence"]) is list
        assert x["evidence"] and all(type(e) is str and "\n" in e for e in x["evidence"])
        rows.append(Visible(x["id"],x["question"],tuple(x["evidence"])))
    assert len(rows)==len({r.id for r in rows})==50
    if ds=="musique": assert hashlib.sha256("\n".join(r.id for r in rows).encode()).hexdigest()==DEVID
    return rows


class Grouped:
    def __init__(self,tokenizer,stops,engine=None,saved=None):
        assert (engine is None)!=(saved is None)
        self.stops = set(stops)
        self.tok,self.engine,self.saved = tokenizer,engine,saved
        self.records,self.stats,self.calls = [],[],Counter()

    def generate(self,qs):
        from swarm.runtime import prompt_ids, SYSTEM
        from swarm.ours_v3 import compact
        from swarm.ours_v4 import VALUE_PROMPTS
        from swarm.tasks import stable_seed
        ix = len(self.records)
        bundle = qs
        assert qs
        if self.engine is not None:
            out = self.engine.generate(bundle,temperature=.7)
        else:
            out = self.saved[ix]
        records = []
        for j,(q,c) in enumerate(zip(bundle,out,strict=True)):
            role = q.action.split(":")[2]
            assert q.episode==f"I8:A1:16:{q.problem}:0"
            assert q.seed==stable_seed(SEED,q.episode,q.action) and q.system==VALUE_PROMPTS["system"]
            assert q.cap=={"reader":32,"answerer":16}[role] and q.input_ids is q.stop_text is None
            assert not q.thinking and q.temperature is None
            ids = list(prompt_ids(self.tok,q.text,False,system=q.system or SYSTEM))
            if self.engine is not None:
                assert ids==c["prompt_ids"]
                rec = dict(compact(c),problem=c["problem"],adapter=c["adapter"],episode=c["episode"],
                           completion_ids=c["completion_ids"],input_hash=digest(ids),request=digest(asdict(q)))
            else:
                rec = c
            assert rec["request"]==digest(asdict(q)) and rec["input_hash"]==digest(ids)
            assert (rec["problem"],rec["episode"],rec["action"],rec["seed"],rec["cap"]) == (
                    q.problem,q.episode,q.action,q.seed,q.cap)
            assert not rec["thinking"] and not rec["adapter"] and rec["temperature"]==.7
            new = rec["completion_ids"]
            assert len(ids)==rec["prompt_tokens"] and len(ids)+q.cap <= 40960
            assert 0<len(new)==rec["completion_tokens"]<=q.cap and not self.stops&set(new[:-1])
            assert rec["finish"] in ("stop","length")
            assert (new[-1] in self.stops) if rec["finish"]=="stop" else len(new)==q.cap
            visible = new[:-1] if new[-1] in self.stops else new
            assert rec["text"]==self.tok.decode(visible,skip_special_tokens=False)
            self.calls[role]+=1
            self.calls[role+"_prompt_tokens"]+=len(ids)
            self.calls[role+"_generated_tokens"]+=len(new)
            self.calls[role+"_cut"]+=int(rec["finish"]=="length")
            records.append(rec)
        self.records.append(records)
        self.stats.append(len(bundle))
        return records


def diagnostic(proxy,dev):
    from swarm.ours_a13_relay import run_batch
    options = dict(triggered_relay=True,initial_board=(),score_outcome=False,train_answerer=False)
    rows = run_batch(proxy,[(q,0,options) for q in dev],16)
    assert [r["problem"] for r in rows]==[q.id for q in dev]
    checks = Counter()
    for r,q in zip(rows,dev,strict=True):
        assert r["em"] is r["f1"] is None and not q.policy_input().supporting
        assert not r["waves"][0]["board_before"] and len(r["waves"][0]["readers"])==16
        assert r["waves"][-1]["answerer"] is not None
        hands = q.policy_input().policy_evidence_indices(16)
        for wave in r["waves"]:
            checks.update(w["check"] for w in wave["readers"])
            for card in wave["board"]:
                assert card["paragraph"] in hands[card["reader"]]
    if proxy.saved is not None: assert len(proxy.saved)==len(proxy.records)
    return rows,dict(n=len(rows),parsable=sum(r["parsable"] for r in rows),
                nonempty=sum(bool(r["waves"][-1]["board"]) for r in rows),
                posted=sum(len(r["waves"][-1]["board"]) for r in rows),checks=dict(checks),
                requests=dict(proxy.calls),submissions=proxy.stats,row_hash=digest(rows))


def check_stack(stack,rev,stops):
    assert stack["model_revision"]==stack["tokenizer_revision"]==rev
    assert stack["stop_token_ids"]==stops and stack["scheduler_verified"]
    assert stack["max_num_seqs"]==64 and stack["max_num_batched_tokens"]==16384
    assert not stack["enforce_eager"] and not stack["async_scheduling"]
    assert stack["framework"]=="vllm" and stack["vllm"]=="0.30.0+cu129"
    assert stack["seed"]==SEED and stack["dtype"]=="bfloat16" and stack["max_model_len"]==40960
    assert stack["enable_prefix_caching"] and stack["enable_lora"] and not stack["batch_invariant"]
    assert stack["submission"]=="pause_enqueue_resume"


def groups(raw):
    i = 0
    bank = []
    for n in raw["stats"]["submissions"]:
        assert type(n) is int and n>0
        bank.append(raw["calls"][i:i+n])
        i+=n
    assert i==len(raw["calls"]) and len(bank[0])==800
    return bank

def native_stops(folder,tok):
    g = folder/"generation_config.json"
    eos = read(g).get("eos_token_id") if g.exists() else None
    if eos is None:
        raw = read(folder/"config.json")
        eos = raw.get("text_config",{}).get("eos_token_id",raw.get("eos_token_id"))
    ids = (eos if isinstance(eos,list) else [eos])+[tok.eos_token_id]
    return list(dict.fromkeys(x for x in ids if x is not None))


def main():
    from swarm.runtime import ROOT, MODEL_CATALOG, snapshot, write_json
    from transformers import AutoTokenizer
    from swarm.ours_a12 import resident_engine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev",action="store_true",required=True)
    parser.add_argument("--model",choices=list(MODELS),required=True)
    parser.add_argument("--dataset",choices=list(PINS),required=True)
    parser.add_argument("--inputs",type=Path,help="optional dev.inputs.jsonl file or parent directory")
    parser.add_argument("--out",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true",help="CPU replay only")
    mode.add_argument("--check",action="store_true",help="CPU input and template check only")
    args = parser.parse_args()
    key,rev = MODELS[args.model]
    ds = args.dataset
    assert ROOT==Path.cwd().resolve() and MODEL_CATALOG[key]["revision"]==rev
    if args.model=="mini":
        assert ds=="musique"
        manifest = ROOT/"plan/mini46.json"
        for name,h in read(manifest)["after"].items(): assert sha(ROOT/name)==h,name
    src = PROJECT/("clean_qa_20261221" if ds=="musique" else f"cross35/qa36/stratified/{ds}")
    path = args.inputs or src/"plan/clean"
    dev = items(path/"dev.inputs.jsonl" if path.is_dir() else path,ds)
    tok = AutoTokenizer.from_pretrained(snapshot(key),local_files_only=True,trust_remote_code=False)
    stops = native_stops(snapshot(key),tok)
    assert stops and (args.model!="mini" or stops==[1,130073])
    plan = dict(role="dev",dataset=ds,model=args.model,base=key,revision=rev,inputs_sha256=PINS[ds],
                labels_read=False,adapter=False,seed=SEED,temperature=.7,thinking=False,width=16,
                source=digest(SOURCES),script=sha(Path(__file__)),preflight=sha(Path(__file__).with_name("preflight.py")),
                stops=stops,reader_cap=32,answerer_cap=16,n=len(dev),max_num_seqs=64,max_num_batched_tokens=16384)
    result = args.out.resolve()
    raw = result/"blind.json"
    final = result/"receipt.json"
    if args.check:
        from swarm.ours_a13_relay import episode
        from swarm.runtime import prompt_ids
        requests = [r for q in dev for r in next(episode(q,16,triggered_relay=True,score_outcome=False))]
        assert len(requests)==800
        lengths = [len(prompt_ids(tok,r.text,False,system=r.system)) for r in requests]
        assert max(lengths)+32<=40960
        print(json.dumps(dict(plan=plan,max_first_reader=max(lengths))),flush=True)
        return
    if args.verify:
        h = sha(raw)
        saved = read(raw)
        assert saved["plan"]==plan
        check_stack(saved["stack"],rev,stops)
        proxy = Grouped(tok,stops,saved=groups(saved))
        rows,stats = diagnostic(proxy,dev)
        assert rows==saved["rows"] and stats==saved["stats"] and sha(raw)==h
        receipt = dict(passed=True,blind_sha256=h,plan=plan,stats=stats)
        if final.exists():
            assert read(final)==receipt
        else:
            write_json(final,receipt)
        print(json.dumps(receipt),flush=True)
        return
    import fcntl
    result.mkdir(parents=True,exist_ok=True)
    with (result/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not raw.exists() and not final.exists()
        engine = resident_engine(key,async_scheduling=False,max_num_seqs=64,
                                 logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
        try:
            cfg = engine.llm.llm_engine.vllm_config
            assert cfg.scheduler_config.max_num_seqs==64 and cfg.scheduler_config.max_num_batched_tokens==16384
            assert not cfg.model_config.enforce_eager and engine.lora is None
            stack = dict(engine.stack,enforce_eager=False,scheduler_verified=True)
            check_stack(stack,rev,stops)
            proxy = Grouped(tok,stops,engine=engine)
            rows,stats = diagnostic(proxy,dev)
            calls = [c for block in proxy.records for c in block]
            write_json(raw,dict(plan=plan,stack=stack,rows=rows,calls=calls,stats=stats))
            print(json.dumps(dict(blind_sha256=sha(raw),stats=stats)),flush=True)
        finally:
            engine.close()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Use standard unoptimized Python")
    if "--verify" in sys.argv or "--check" in sys.argv: os.environ["CUDA_VISIBLE_DEVICES"]=""
    SOURCES = load_runtime(Path.cwd())
    from swarm.runtime import guarded
    guarded(main)
