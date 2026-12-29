"""Fixed-prompt final-only readout of the frozen 300-question board inventory.

Run from the isolated Linux relay experiment directory. Input manifests are the
published amendment-04 inventory. No original outcomes or reader models are run.
"""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import shutil
import sys
import tempfile
import time

ROOT = Path.cwd().resolve()
OLD = ROOT.parent.parent / "clean_qa_20261221"
sys.path[:0] = [str(ROOT/"eval"),str(ROOT/"code"),str(ROOT)]
from clean_io import check, checkpoint_digest, commit, digest, lines, predictions, read, sha
from run_eval import BASE, REV, load_inputs, probe, serial_metadata

SPLIT = ROOT/"plan/clean/split.json"
OUT = ROOT/"results/readout"
PLAN = OUT/"plan.json"
STACK = OUT/"stack.json"
GENERATED = OUT/"generated.json"
RECEIPT = OUT/"blind_receipt.json"
MATRIX = OUT/"matrix.json"
SPLIT_SHA = "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
INPUT_SHA = "5a98c1f8697471b27c44aafe99401bdaedcbef484997fa4ea7636b8cd00877ff"
LABEL_SHA = "153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2"
# First digest is the pre-score generated.json. Second is the verified serving export.
PINS = {
    "F-CS-s1": ("948f9f0455439ac8eae362e2b7bb8fd78712762685b45f9735bee823a1812b69", "5d66ed4eb17b296c21170e45c38d03b3caab78b41cf984c0ba323d7b937afabb"),
    "F-CS-s2": ("349441c19c0bb178bca949ae99303672813cf1867043562a932e3d23d41894dc", "025bc8617976102c93de0c2dd54d8e1fd588a44a7b1c432091869f2dd58eea22"),
    "F-CS-s3": ("246cf327ff31772a84b016f2b6652f0ba06a872e412af5412491c969269ac5e3", "372c02157ae6a237473fbe7147d1a8af965fd7df8c7c13d7043828ed5ebea1ab"),
    "F-GS-s1": ("e1737701c83b0852073f57a84f4cc808bafb4cc6d4857ec3550a7a153dc100e8", "b850638a03c3f9ed54627b6d97cb35a1a3b23d6d35fcf60773e602bf9baf2df1"),
    "F-GS-s2": ("cfbcd8781f2fa47b7e6c975c6f21e6a018e11dc5d76af4faf312dc3b0a6d2305", "00f35c11b98ece344a24ca2d2057227de33092e70ca5bb3cc8c40bcf3ac8f973"),
    "F-GS-s3": ("3ad1617f87ec762cc091ac3b7697533f2244f54281fe90700851c794e30d17be", "1a41b3c49377e5e5fe2e3670efaa585bf7c4e8a72fc7f770c87b43a826d4f3f9"),
    "S-s1": ("215c45f4a32e70963ba5f9e348144b1121610d4a09d08a47c2eadf1595cced33", "745e752b238a755723198df64d0036b3b4558de8b52fa33e5a4306f6d7520e0b"),
    "S-s2": ("b9fc45c17b28ef99e85d7d2491a26efde9b8107b2a201bfedbd7dc8d66762efa", "10896321069110c47fde760844417834bd45d888abea59c68f6bf9066ccf1e62"),
    "S-s3": ("420b8ca0930a4a3da4a2104cff1f825bc502b51cefab682a3085fad5a8be897c", "5655360b4219fe9937c2065f534702f1e4591ae19163be68177c5ede292632ba"),
    "base": ("6f2a2e0e19223353930812d3b94742731822d4fc98bd7e5d0b51d5a524a7a090", None),
}
TRAINED = tuple(f"{a}-s{i}" for a in ("F-GS","F-CS","S") for i in (1,2,3))
ARMS = ("base",*TRAINED)
VIEWS = ("full","first","no_quotes","empty")
N = 300
SIZE = 16
TOTAL = 17400


def layout():
    """Stable blocks by answerer. Reuse one base/base cell in all nine crosses."""
    cells = {}
    for head in ARMS:
        pairs = [(head,v) for v in VIEWS]
        pairs.extend((board,"full") for board in (TRAINED if head=="base" else ("base",)))
        for board,view in pairs:
            name = f"{board}__{head}__{view}"
            cells[name] = dict(board=board,answerer=head,view=view)
    check(len(cells)==58 and len(cells)*N==TOTAL, "wrong design")
    return cells


def checkpoint(arm):
    return None if arm=="base" else OLD/"adapters/clean_train"/arm/"update_8"


def view_of(saved, view):
    first,full=saved
    if view=="first":
        return first
    if view=="full":
        return full
    if view=="no_quotes":
        return [dict(c,sentence="") for c in full]
    check(view=="empty","unknown board treatment")
    return []


def read_sources():
    check(sha(SPLIT)==SPLIT_SHA,"split drift")
    role,path,items=load_inputs(SimpleNamespace(split=SPLIT,dev=False,limit=None))
    ids=[q.id for q in items]
    check(role=="held" and len(set(ids))==len(ids)==N and sha(path)==INPUT_SHA,"visible input drift")
    episodes,boards,checkpoints=[],{},{}
    modules=('engine','ours_a13_relay','ours_v3','ours_v4','episodes','tasks','scoring','runtime','ours_a12','ours_a42')
    source={n:sha(ROOT/'code/swarm'/(n+'.py')) for n in modules}
    for arm in ARMS:
        src=OLD/"results/eval"/arm
        check(sha(src/"generated.json")==PINS[arm][0],"unrecognized source inventory "+arm)
        plan,rows=predictions(src)
        checkpoints[arm]=checkpoint_digest(checkpoint(arm))
        expect=dict(arm=arm,role="held",model=BASE,revision=REV,ids=ids,adapter=checkpoints[arm],
                    mode="swarm",thinking=False,batch_size=1,split_sha256=SPLIT_SHA,inputs_sha256=INPUT_SHA,
                    source_sha256=source,driver_sha256=sha(ROOT/"eval/run_eval.py"),
                    io_sha256=sha(ROOT/"eval/clean_io.py"))
        check(all(plan[k]==v for k,v in expect.items()),"source settings changed "+arm)
        check(sha(src/"generated.json")==PINS[arm][0],"source changed during read")
        states=[]
        for j,(q,row) in enumerate(zip(items,rows,strict=True)):
            check(row["problem"]==q.id and row["width"]==16,"source alignment error")
            if arm=="base":
                episodes.append(row["episode"])
            check(episodes[j]==row["episode"]==f"I8:A1:16:{q.id}:0","inconsistent episode")
            waves=row["waves"]
            check(waves[0]["wave"]==1 and waves[0]["board_before"]==[], "nonempty initial board")
            first,full=waves[0]["board"],waves[-1]["board"]
            check(first==[c for c in full if c["wave"]==1],"missing or changed first-wave cards")
            # Pass only the fields consumed by board_text(prime=True).
            states.append(tuple([{k:c[k] for k in ("key","value","sentence")} for c in cards]
                                for cards in (first,full)))
        boards[arm]=states
        del rows
    return items,episodes,boards,checkpoints


def make_request(q,episode,board,head):
    from swarm.ours_v4 import answer_request, VALUE_PROMPTS
    from swarm.tasks import stable_seed
    req=answer_request(q.policy_input(),episode,2,board,True,VALUE_PROMPTS,prime=True)
    req=replace(req,adapter=head!="base",temperature=.7)
    check(req.problem==q.id and req.episode==episode and req.action=="wave:2:answerer" and
          req.seed==stable_seed(20261126,episode,req.action) and req.cap==16 and not req.thinking and
          req.input_ids is None and req.stop_text is None and req.system==VALUE_PROMPTS["system"],
          "request configuration drift")
    expected = "Problem:\n"+q.question+"\n\n\nBoard:"+''.join(
        f'\n\n- {c["key"]} → {c["value"]}: "{c["sentence"]}"' for c in board)
    check(req.text==expected+"\n\n"+VALUE_PROMPTS["final"],"final prompt or quote format drift")
    return req


def prepare():
    from swarm.runtime import MODEL_CATALOG, SEED
    check(SEED==20261126 and MODEL_CATALOG[BASE]["revision"]==REV,"wrong model or seed")
    items,episodes,boards,checkpoints=read_sources()
    cells=layout()
    schedules={}
    seeds={}
    fingerprints={}
    for name,c in cells.items():
        bank=[]
        for i,q in enumerate(items):
            state=view_of(boards[c["board"]][i],c["view"])
            req=make_request(q,episodes[i],state,c["answerer"])
            check(seeds.setdefault(i,req.seed)==req.seed,"seed mismatch across conditions")
            # Same board across heads means the request differs only in adapter routing.
            if c["view"]=="full":
                signature=digest(asdict(replace(req,adapter=False)))
                check(fingerprints.setdefault((c["board"],i),signature)==signature,"crossed prompt drift")
            bank.append(req)
        schedules[name]=bank
    req_hash={n:digest([asdict(r) for r in requests]) for n,requests in schedules.items()}
    plan=dict(schema=1,split_sha256=SPLIT_SHA,inputs_sha256=INPUT_SHA,model=BASE,revision=REV,
              checkpoint_sha256=checkpoints,source_manifests={k:v[0] for k,v in PINS.items()},
              freeze_sha256=sha(ROOT/"freeze.sha256"),script_sha256=sha(__file__),
              cells=cells,requests_sha256=req_hash,batch_size=SIZE,items=N,total=TOTAL)
    return plan,schedules


def blocks(plan,schedules):
    i=0
    for name,c in plan["cells"].items():
        for start in range(0,N,SIZE):
            i+=1
            yield i,name,c["answerer"],start,schedules[name][start:start+SIZE]


def location(i):
    return OUT/"batches"/f"{i:04d}.json"


def record(req,call):
    check(call["episode"]==req.episode and call["adapter"]==req.adapter and
          all(call[k]==getattr(req,k) for k in ("seed","action","cap","problem","temperature","thinking")),
          "generation order or adapter drift")
    return dict(serial_metadata(call),completion_ids=call["completion_ids"],text=call["text"])


def validate(blob,plan_id,block,tokenizer=None,stops=()):
    i,name,head,start,requests=block
    rows=blob["rows"]
    check((blob["plan_id"],blob["index"],blob["cell"],blob["head"],blob["start"])==
          (plan_id,i,name,head,start),"batch index or checkpoint mismatch")
    check(blob["adapter_id"]==ARMS.index(head) and blob["export_sha256"]==PINS[head][1],
          "wrong serving adapter")
    check(len(rows)==len(requests) and blob["sha256"]==digest(rows),"corrupt batch")
    fields={"problem","action","seed","cap","thinking","adapter","temperature","prompt_tokens",
            "cached_prompt_tokens","completion_tokens","finish","prompt_sha256","completion_sha256",
            "completion_ids","text"}
    for req,r in zip(requests,rows,strict=True):
        check(set(r)==fields and all(r[k]==getattr(req,k) for k in
              ("problem","action","seed","cap","thinking","adapter","temperature")),
              "stored request mismatch or unexpected fields")
        ids=r["completion_ids"]
        check(r["finish"] in ("length","stop") and 0<len(ids)==r["completion_tokens"]<=16 and
              all(type(x) is int and x>=0 for x in ids) and digest(ids)==r["completion_sha256"] and
              r["prompt_tokens"]>0 and 0<=r["cached_prompt_tokens"]<=r["prompt_tokens"]<=40960-16 and isinstance(r["text"],str),
              "invalid stored response")
        if tokenizer is not None:
            from swarm.runtime import prompt_ids
            prompt=list(prompt_ids(tokenizer,req.text,False,system=req.system))
            check(len(prompt)==r["prompt_tokens"] and digest(prompt)==r["prompt_sha256"],"prompt mismatch")
            shown=ids[:-1] if ids[-1] in stops else ids
            check(tokenizer.decode(shown,skip_special_tokens=False)==r["text"],"output token/text mismatch")
    return rows



@contextmanager
def routed(engine,head,plan):
    from swarm.ours_a12 import select_adapter
    from swarm.ours_a42 import qwen_serving_adapter
    check(engine.lora is None,"stale adapter")
    if head=="base":
        check(engine.reset_cache(),"base prefix reset failed")
        yield None
        return
    step=ARMS.index(head)
    with tempfile.TemporaryDirectory(prefix=head+"-",dir=ROOT/"tmp") as tmp:
        dst=Path(tmp)
        frozen=plan["checkpoint_sha256"][head]
        for name in ("adapter_config.json","adapter_model.safetensors"):
            shutil.copyfile(checkpoint(head)/name,dst/name)
        check(checkpoint_digest(dst)==frozen,"checkpoint changed during staging")
        export=qwen_serving_adapter(dst)
        weights=PINS[head][1]
        check(checkpoint_digest(export)=={**frozen,"adapter_model.safetensors":weights},
              "serving adapter mismatch "+head)
        select_adapter(engine,export,step)
        try:
            check(engine.lora.lora_int_id==step and engine.lora.lora_path==str(export),"adapter routing failed")
            yield weights
        finally:
            select_adapter(engine,None,step)


def inventory(plan,schedules,tok=None,stops=()):
    check(read(PLAN)==plan,"readout plan drift")
    plan_id=digest(plan)
    bank={name:[] for name in schedules}
    paths=[]
    for block in blocks(plan,schedules):
        i,name,head,start,requests=block
        path=location(i)
        paths.append(path)
        check(len(bank[name])==start,"block overlap")
        bank[name].extend(validate(read(path),plan_id,block,tok,stops))
    check(all(len(x)==N for x in bank.values()) and len(bank)*N==TOTAL,"incomplete readouts")
    check(sorted((OUT/"batches").glob("*.json"))==paths,"extra or missing batches")
    manifest=dict(plan_id=plan_id,plan_sha256=sha(PLAN),stack_sha256=sha(STACK),n=TOTAL,
                  batch_sha256=[sha(path) for path in paths])
    return manifest,bank


def generate(plan,schedules):
    check(not MATRIX.exists() or RECEIPT.exists(),"results without a seal")
    if GENERATED.exists() or RECEIPT.exists():
        check(read(GENERATED)==inventory(plan,schedules)[0],"changed completed predictions")
        print("already complete",TOTAL,flush=True)
        return
    commit(PLAN,plan)
    plan_id=digest(plan)
    missing={head:[] for head in ARMS}
    done=0
    for block in blocks(plan,schedules):
        i,name,head,start,requests=block
        if location(i).is_file():
            done+=len(validate(read(location(i)),plan_id,block))
        else:
            missing[head].append(block)
    check(not done or STACK.is_file(),"missing original engine stack")
    if done<TOTAL:
        from swarm.ours_a12 import resident_engine
        (ROOT/"tmp").mkdir(exist_ok=True)
        engine=resident_engine(BASE,async_scheduling=False,
                               logits_processors=["swarm.ours_a16_logits:FirstTokenProcessor"])
        try:
            commit(STACK,dict(stack=engine.stack,template=probe(engine.tokenizer)))
            for head,todo in missing.items():
                if not todo:
                    continue
                with routed(engine,head,plan) as weights:
                    for block in todo:
                        i,name,_,start,requests=block
                        if (ROOT/"STOP").exists() or (OUT/"STOP").exists():
                            raise RuntimeError("STOP requested")
                        calls=engine.generate(requests)
                        rows=[record(q,c) for q,c in zip(requests,calls,strict=True)]
                        blob=dict(plan_id=plan_id,index=i,cell=name,head=head,start=start,
                                  rows=rows,sha256=digest(rows),adapter_id=ARMS.index(head),
                                  export_sha256=weights)
                        validate(blob,plan_id,block)
                        commit(location(i),blob)
                        done+=len(rows)
                        if i%10==0 or start==0 or done==TOTAL:
                            print(f"{name} batch={i} saved={done}/{TOTAL}",flush=True)
        finally:
            engine.close()
    commit(GENERATED,inventory(plan,schedules)[0])
    print("complete",TOTAL,sha(GENERATED),flush=True)


def receipt(plan):
    return dict(schema=1,plan_id=digest(plan),generated_sha256=sha(GENERATED),
                verified_prompts=TOTAL,verified_completions=TOTAL,held_labels_opened=False)


def seal(plan,schedules):
    from verify_runs import tokenizer_setup
    check(GENERATED.is_file(),"generation is incomplete")
    check(not MATRIX.exists() or RECEIPT.exists(),"refusing to seal after scoring")
    tok,stops=tokenizer_setup()
    stack=read(STACK)
    required=dict(model_revision=REV,tokenizer_revision=REV,stop_token_ids=stops,seed=20261126,
                  dtype="bfloat16",enable_lora=True,enable_prefix_caching=True,
                  max_model_len=40960,batch_invariant=False,async_scheduling=False)
    check(required.items()<=stack["stack"].items() and probe(tok)==stack["template"],"engine/template drift")
    manifest,_=inventory(plan,schedules,tok,stops)
    check(read(GENERATED)==manifest,"changed predictions")
    commit(RECEIPT,receipt(plan))
    print("sealed",TOTAL,sha(RECEIPT),flush=True)


def grade(row,gold):
    from swarm.ours_v3 import check_answer
    from swarm.scoring import score as score_qa
    from verify_runs import parse, normalized, f1
    check(row["problem"]==gold["id"],"prediction and label misaligned")
    answer=check_answer(row["text"])
    check(answer==parse(row["text"],swarm=True),"independent parser mismatch")
    em,token_f1=score_qa(answer,gold["answers"],"T1")
    pred=normalized(answer) if answer is not None else None
    refs=set(map(normalized,gold["answers"]))
    check(em==int(pred in refs) and token_f1==(0. if pred is None else max(f1(pred,x) for x in refs)),
          "independent score mismatch")
    return dict(em=int(em),f1=token_f1,parsable=answer is not None,cut=row["finish"]=="length",
                prompt_tokens=row["prompt_tokens"],completion_tokens=row["completion_tokens"])


def score(plan,schedules):
    check(RECEIPT.is_file() and read(RECEIPT)==receipt(plan),"missing or mismatched blind receipt")
    manifest,bank=inventory(plan,schedules)
    check(read(GENERATED)==manifest,"changed sealed predictions")
    # First and only label read in the workflow. The original held set was already
    # studied before this diagnostic, so its estimates remain exploratory.
    labels=SPLIT.with_name("held.labels.jsonl")
    check(sha(labels)==LABEL_SHA,"label checksum mismatch")
    gold=list(lines(labels))
    check(sha(labels)==LABEL_SHA and [g["id"] for g in gold]==read(SPLIT)["held"] and
          all(isinstance(g["answers"],list) and g["answers"] and
              all(isinstance(x,str) for x in g["answers"]) for g in gold),"unaligned or malformed labels")
    runs={name:[grade(row,g) for row,g in zip(rows,gold,strict=True)] for name,rows in bank.items()}
    commit(MATRIX,dict(schema=1,n=N,total=TOTAL,cells=plan["cells"],runs=runs))
    print("scored",TOTAL,sha(MATRIX),flush=True)


def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","generate","seal","score"))
    args=parser.parse_args()
    plan,schedules=prepare()
    if args.action=="check":
        print(json.dumps(dict(checked=sum(map(len,schedules.values())),cells=len(schedules),
                              batches=sum(1 for _ in blocks(plan,schedules)),plan_id=digest(plan))),flush=True)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {"generate":generate,"seal":seal,"score":score}[args.action](plan,schedules)


if __name__=="__main__":
    from swarm.runtime import guarded
    guarded(main)
