"""No GPU or corpus required. All records and IDs in this file are synthetic."""
import contextlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import devscore46 as s


def fixture(home, ds, correct=10, final_cut=2, reader_cut=0):
    keys = [f"{ds}:{i}" for i in range(50)]
    plan = home / "plan"
    labels = [dict(id=k, answers=["New York", "NYC"]) for k in keys]
    s.commit(plan / "split.json", dict(train=list(range(128)), held=list(range(128,428)), dev=keys))
    for name, rows in [("dev.inputs.jsonl", [dict(id=k, question="Which city?", evidence=["C\nNew York."]) for k in keys]),
                       ("dev.labels.jsonl", labels)]:
        (plan / name).write_bytes(b"".join((s.json.dumps(x) + "\n").encode() for x in rows))
    signatures = {p.name:s.checksum(p) for p in plan.iterdir()}
    s.commit(plan / "split_audit.json", dict(files_sha256=signatures))
    rev = s.REVISIONS["qwen"]
    config = dict(role="dev",dataset=ds,model="qwen",revision=rev,inputs_sha256=signatures["dev.inputs.jsonl"],
                  labels_read=False,adapter=False,seed=20261126,temperature=.7,thinking=False,width=16,
                  n=50,reader_cap=32,answerer_cap=16,max_num_seqs=64,max_num_batched_tokens=16384)
    stack = dict(model_revision=rev,tokenizer_revision=rev,seed=20261126,framework="vllm",vllm="0.30.0+cu129",
                 max_num_seqs=64,max_num_batched_tokens=16384,scheduler_verified=True,enforce_eager=False,
                 async_scheduling=False,dtype="bfloat16",max_model_len=40960,enable_lora=True,
                 enable_prefix_caching=True,batch_invariant=False)
    readers, finals, rows = [], [], []
    for i, k in enumerate(keys):
        def call(action, cap, text, cut):
            n = cap if cut else 2
            return dict(problem=k,action=action,episode=f"I8:A1:16:{k}:0",cap=cap,thinking=False,adapter=False,
                        temperature=.7,completion_tokens=n,completion_ids=[42]*n,prompt_tokens=3,text=text,
                        finish="length" if cut else "stop")
        for r in range(16):
            readers.append(call(f"wave:1:reader:{r}",32,"NONE",len(readers)<reader_cut))
        text = "ANSWER: NYC" if i < correct else "missing prefix"
        finals.append(call("wave:2:answerer",16,text,i<final_cut))
        rows.append(dict(problem=k,em=None,f1=None,answer=s.parse(text),parsable=i<correct,
                        waves=[dict(wave=1,answerer=None,readers=[dict(reader=r) for r in range(16)]),
                               dict(wave=2,answerer=dict(text=text),readers=[],board=[])]))
    counts = dict(reader=800,answerer=50,reader_prompt_tokens=2400,reader_generated_tokens=1600+30*reader_cut,
                  reader_cut=reader_cut,answerer_prompt_tokens=150,answerer_generated_tokens=100+14*final_cut,
                  answerer_cut=final_cut)
    stats = dict(n=50,row_hash=s.digest(rows),submissions=[800,50],requests=counts,parsable=correct,posted=0,nonempty=0)
    s.commit(home / "blind.json",dict(plan=config,stack=stack,rows=rows,calls=readers+finals,stats=stats))
    s.commit(home / "receipt.json",dict(plan=config,stats=stats,passed=True,blind_sha256=s.checksum(home/"blind.json")))
    return plan


def test_gate(home, cfg, expected):
    ds = "musique"
    plan = fixture(home, ds, *cfg)
    out = home/"out.json"
    args = ["test","--inputs",str(plan),"--model","qwen","--dataset",ds,"--out",str(out),"--predictions",str(home)]
    with patch.object(sys, "argv", args), patch.dict(s.PINS, {ds:s.checksum(plan/"split_audit.json")}), \
         contextlib.redirect_stdout(io.StringIO()):
        assert s.main() == s.main() == (0 if expected else 2)
        report = s.data(out)
        assert report["passed"] is expected and report["em"] == cfg[0]/50
        assert report["unparsable"] == 50-cfg[0]
        assert report["truncation"]["all"]["cut"] == sum(cfg[1:])
        assert report["truncation"]["final"]["cut"] == cfg[1]
        assert len(report["observations"]) == 50
        assert "NYC" not in out.read_text() and "musique:" not in out.read_text()
        with (home / "blind.json").open("ab") as f:
            f.write(b"\n")
        try:
            s.main()
        except ValueError as e:
            assert "digest mismatch" in str(e)
        else:
            raise AssertionError("changed blind file accepted")


def test_rows(home, ds):
    # Exercise exact source row selection with test doubles, no real references.
    hot = ds == "hotpot"
    paths = [home/f"train-0000{i}-of-00002.parquet" for i in range(2)] if hot else [home/"train.parquet"]
    for i,p in enumerate(paths):
        p.write_bytes(bytes([i]))
    receipt = dict(raw_sha256=[s.checksum(p) for p in paths], rows=[None]*128 + [[0,7,"bridge"],[int(hot),0,"other"]]*25)
    args = SimpleNamespace(dataset=ds,hotpot=home,wiki=paths[0])
    def read(path, columns):
        uid = "id" if hot else "_id"
        assert columns == [uid,"answer","type"]
        def one(i,n):
            assert n == 1 and path == paths[0 if i == 7 else int(hot)]
            row = {uid:str(i),"answer":str(i),"type":"bridge" if i == 7 else "other"}
            return SimpleNamespace(to_pylist=lambda:[row])
        return SimpleNamespace(slice=one)
    pq = SimpleNamespace(read_table=read)
    names = {"pyarrow":SimpleNamespace(parquet=pq),"pyarrow.parquet":pq}
    with patch.dict(sys.modules,names):
        assert s.references(args,home,receipt,[ds+":7",ds+":0"]*25)[0] == [["7"],["0"]]*25
        try:
            s.references(args,home,receipt,[ds+":0",ds+":7"]*25)
        except ValueError:
            pass
        else:
            raise AssertionError("source rotation undetected")


if __name__ == "__main__":
    s.check(__debug__, "no -O")
    assert s.score("Tokyo", ["the Tokyo!"]) == (1,1)
    assert s.score("New", ["New York"]) == (0,2/3)
    assert s.score("yes",["yes indeed"]) == (0,0)
    assert s.score(None,["yes"]) == (0,0)
    for cfg, expected in [((10,2,0),True),((40,2,40),True),((9,0,0),False),
                          ((41,0,0),False),((10,3,0),False),((10,2,41),False)]:
        with TemporaryDirectory() as d:
            test_gate(Path(d),cfg,expected)
    with TemporaryDirectory() as d:
        for ds in ["hotpot","wiki"]:
            test_rows(Path(d),ds)
    print("PASS: dev eligibility boundaries, truncation, parse failures, receipts and locked source order")
