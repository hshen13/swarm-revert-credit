"""CPU tests for role caps and the runtime seal.
With an installed SOURCE, stage only a temporary copy. Without it, run local frozen-source fixtures.
"""
import argparse
import ast
from collections import namedtuple
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import tune_fit as c

SECOND = c.HERE.parent / "second"


def local(root, dataset, mini=False):
    """Build source-only fixtures. The archived local plans are redacted.
    Bind their local hashes only here. Real installations must match their original source receipt.
    """
    sys.path[:0] = [str(c.HERE.parent/"learning"), str(SECOND)]
    import install
    src = c.HERE.parents[4] / "acl_verified_20261224/private/runtime"
    manifest = (c.HERE.parents[2]/"ref" if dataset == "musique" else
                c.HERE.parents[1]/"qa36"/dataset) / "split_audit.json"
    orig = {f.name:f.read_bytes() for f in (src/"code/swarm").glob("*.py")}
    orig["verify_train.py"] = (src/c.CHECK).read_bytes()
    files = {"code/swarm/"+k:v for k,v in orig.items() if k != "verify_train.py"}
    full = dataset == "musique"
    files.update(install.modify(dataset, install.FULL if full else install.CORE,
                                orig, manifest.read_bytes(), 5 if full else 3))
    for f in (c.PLAN, c.SMOKE, "plan/models.json", "plan/a27_models.json"):
        files[f] = (src/f).read_bytes()
    plan = json.loads(files[c.PLAN])
    plan["stage_a"]["sha256"] = c.sha(files[c.SMOKE])
    files[c.PLAN] = c.encode(plan)
    files["plan/clean/split_audit.json"] = manifest.read_bytes()
    for name,blob in files.items():
        path = root/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(blob)
    (root/"runtime.sha256").write_bytes("".join(f"{c.sha(b)}  {k}\n" for k,b in sorted(files.items())).encode())
    if mini:
        import adapt
        import preflight
        stub = root / "synthetic.json"
        stub.write_bytes(c.encode(dict(passed=True,repo=adapt.MODEL["repo"],revision=preflight.REV,
                            prompt_check=dict(stops=[1,130073]),script=preflight.sha(SECOND/"preflight.py"),
                            tests=[dict(tensors=28,grad_norm=1)])))
        before, staged = adapt.build(root,src,stub)
        adapt.write_all(root,staged,before)


def exercise_requests(files, checker):
    """Use the actual relay and v4 request constructors with a no-model Request type."""
    Request = namedtuple("Request","problem episode action text seed cap adapter system logprobs")
    prompts = dict(system="system",reader="reader",answerer="MORE?",final="answer")
    ns = dict(Request=Request,SEED=checker.SEED,stable_seed=checker.stable,
              body=lambda q:q.question,VALUE_PROMPTS=prompts)
    for key, names in [
        (c.REQUEST, ("make_request","answer_request","board_text")),
        (c.RELAY, ("reader_request",)),
    ]:
        chosen = []
        for n in ast.parse(files[key]).body:
            if isinstance(n,ast.FunctionDef) and n.name in names:
                chosen.append(n)
            if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and
                    x.id in ("READER_CAP","TRIGGER_INSTRUCTION") for x in ast.walk(n.targets[0])):
                chosen.append(n)
        exec(compile(ast.Module(body=chosen,type_ignores=[]),key,"exec"),ns)
    task = SimpleNamespace(id="test",question="Which city?")
    ep = "I8:C:train:1:16:test:0"
    calls = []
    for wave in range(1,6):
        if wave >= 3:
            request = ns["answer_request"](task,ep,wave,[],wave==5,prompts,prime=True)
            assert request.cap == 32
            calls.append(request)
        for reader in range(16 if wave < 5 else 0):
            request = ns["reader_request"](task,ep,wave,reader,"share",[],["Paris"] if wave > 1 else ())
            assert request.cap == 64 and request.adapter
            calls.append(request)
    assert len(calls) == 67 and sum(x.cap for x in calls) == 4192
    assert all(x.seed==checker.stable(checker.SEED, ep, x.action) for x in calls)
    return calls


def expect_failure(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid state accepted")


def run(src,target,second):
    old, source_digest = c.read_tree(src)
    c.build(src,target,second)
    files, calibrated = c.read_tree(target)
    record = c.validate(files)
    assert record["source_runtime_sha256"] == source_digest and source_digest != calibrated
    assert c.read_tree(src) == (old,source_digest)
    assert record["bounds"] == c.CAPS
    assert files["code/swarm/learning46.py"] == old["code/swarm/learning46.py"]
    assert files["code/swarm/alias_scoring.py"] == old["code/swarm/alias_scoring.py"]
    assert files[c.RELAY] == old[c.RELAY]
    assert b'width=16' in files[c.CHECK] and b'r=16, lora_alpha=32' in files[c.CHECK]
    assert b'8, 8, 4, 16' in files[c.TRAIN]
    env = dict(__name__="audit47")
    exec(compile(files[c.CHECK], c.CHECK, "exec"), env)
    v = SimpleNamespace(**env)
    calls = exercise_requests(files,v)
    q = dict(id="test", question="Which city?",evidence=[f"Title {i}\nParis Berlin Lyon Tokyo." for i in range(16)])
    ep = calls[0].episode
    sample = {}
    for item in calls:
        wave = int(item.action.split(":")[1])
        if item.action.endswith(":answerer"):
            reply = "MORE" if wave < 5 else "ANSWER: Tokyo"
        else:
            reply = "VALUE: "+("Paris","Berlin","Lyon","Tokyo")[wave-1]
        sample[item.action] = dict(action=item.action,seed=item.seed,thinking=False,temperature=.7,cap=item.cap,
                                   completion_tokens=item.cap,cached_prompt_tokens=0,prompt_tokens=128,text=reply)
    do = lambda payload: v.route(payload,q,["Tokyo"],ep,0,v.hands_for(q))
    assert do(sample) == 1
    for action in ("wave:1:reader:0","wave:3:answerer","wave:5:answerer"):
        bad = deepcopy(sample)
        bad[action]["cap"] //= 2
        bad[action]["completion_tokens"] = bad[action]["cap"]
        expect_failure(lambda:do(bad))
        bad = deepcopy(sample)
        bad[action]["completion_tokens"] += 1
        expect_failure(lambda:do(bad))
    expect_failure(lambda:c.build(src,target,second))
    if c.MINI in files:
        assert files["plan/preflight46.json"] == old["plan/preflight46.json"]
        assert b"plan/preflight47.json" in files["cal47/qualify.py"]
        assert b'64 if j<2 else 32' in files["cal47/preflight.py"]
        assert b"q.cap == (32 if answering else 64)" in files[c.EVAL]
    for key in (c.REQUEST,c.TRAIN,c.CHECK,c.SMOKE,c.PLAN):
        stale = files.copy()
        stale[key] = old[key]
        expect_failure(lambda:c.validate(stale))
    with (target/c.TRAIN).open("ab") as f:
        f.write(b"# invalid change\n")
    expect_failure(lambda:c.read_tree(target))
    assert c.read_tree(src) == (old,source_digest)
    print("PASS",record["model"],"67 calls, 4192 completion tokens, unchanged source, drift detected")


def main():
    c.check(__debug__,"use regular Python")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",nargs="?",type=Path)
    p.add_argument("--second",default=SECOND,type=Path)
    args = p.parse_args()
    if args.source:
        with TemporaryDirectory() as tmp:
            run(args.source.absolute(), Path(tmp).resolve()/"copy", args.second)
    else:
        for name,mini in (("musique",False),("hotpot",False),("wiki",False),("musique",True)):
            with TemporaryDirectory() as tmp:
                base = Path(tmp).resolve()
                local(base/"source",name,mini)
                run(base/"source",base/"copy",args.second)


if __name__ == "__main__":
    main()
