"""Development-only budget calibration. No label files, LoRA adapters or source edits."""
from dataclasses import asdict, replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

SECOND = Path(__file__).resolve().parents[1]/"second"
PREFLIGHT = "313af9aaab09fcb272b5eab8948ff55633fb18d91c73904ec3896d141d088aa7"
BASE_DRIVER = "85899c560e0d45ffd432b2417b512c82340b3debe30f609cb0042e06c42cb4c9"
for name,expected in (("preflight.py",PREFLIGHT),("dev46.py",BASE_DRIVER)):
    if hashlib.sha256((SECOND/name).read_bytes()).hexdigest()!=expected:
        raise RuntimeError("Original helper drift "+name)

sys.path.insert(0,str(SECOND))
from dev46 import (MODELS, PROJECT, PINS, SEED, Visible, Grouped as Original,
                   check_stack, diagnostic, digest, groups, items, load_runtime, native_stops, read, sha)

CAPS = {"reader":64,"answerer":32}


def calibrate(q):
    # Replace only the cap, at the request boundary. The same conversion runs on CPU replay.
    role = q.action.split(":")[2]
    assert q.cap == {"reader":32,"answerer":16}[role], "Expected the original development worktree"
    return replace(q,cap=CAPS[role])


class Grouped(Original):
    def generate(self,qs):
        from swarm.runtime import prompt_ids, SYSTEM
        from swarm.ours_v3 import compact
        from swarm.ours_v4 import VALUE_PROMPTS
        from swarm.tasks import stable_seed
        ix = len(self.records)
        bundle = [calibrate(q) for q in qs]
        assert qs
        if self.engine is not None:
            out = self.engine.generate(bundle,temperature=.7)
        else:
            out = self.saved[ix]
        records = []
        for q,c in zip(bundle,out,strict=True):
            role = q.action.split(":")[2]
            assert q.episode==f"I8:A1:16:{q.problem}:0"
            assert q.seed==stable_seed(SEED,q.episode,q.action) and q.system==VALUE_PROMPTS["system"]
            assert q.cap==CAPS[role] and q.input_ids is q.stop_text is None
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
        manifest = ROOT/"plan/mini46.json"
        for name,h in read(manifest)["after"].items():
            assert name.startswith(("code/","eval/","train/","plan/")) and not name.endswith(".jsonl")
            assert "label" not in name and sha(ROOT/name)==h,name
    src = PROJECT/("clean_qa_20261221" if ds=="musique" else f"cross35/qa36/stratified/{ds}")
    path = args.inputs or src/"plan/clean"
    app = path/"dev.inputs.jsonl" if path.is_dir() else path
    assert app.name==app.resolve(strict=True).name=="dev.inputs.jsonl"
    dev = items(app,ds)
    tok = AutoTokenizer.from_pretrained(snapshot(key),local_files_only=True,trust_remote_code=False)
    stops = native_stops(snapshot(key),tok)
    assert stops and (args.model!="mini" or stops==[1,130073])
    plan = dict(role="dev",dataset=ds,model=args.model,base=key,revision=rev,inputs_sha256=PINS[ds],
                labels_read=False,adapter=False,seed=SEED,temperature=.7,thinking=False,width=16,
                source=digest(SOURCES),script=sha(Path(__file__)),preflight=PREFLIGHT,original_driver=BASE_DRIVER,
                stops=stops,reader_cap=CAPS["reader"],answerer_cap=CAPS["answerer"],n=len(dev),max_num_seqs=64,max_num_batched_tokens=16384)
    result = args.out.resolve()
    raw = result/"blind.json"
    final = result/"receipt.json"
    if args.check:
        from swarm.ours_a13_relay import episode
        from swarm.runtime import prompt_ids
        requests = [calibrate(r) for q in dev for r in next(episode(q,16,triggered_relay=True,score_outcome=False))]
        assert len(requests)==800
        lengths = [len(prompt_ids(tok,r.text,False,system=r.system)) for r in requests]
        assert max(lengths)+CAPS["reader"]<=40960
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
