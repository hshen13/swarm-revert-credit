"""Create a separate 64/32 worker after install.py and optional second/adapt.py.
Usage: python -B tune_fit.py SOURCE EMPTY_DEST
       python -B tune_fit.py --verify DEST
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

HERE = Path(__file__).resolve().parent
TRAIN = "code/swarm/clean_train.py"
CHECK = "train/verify_train.py"
REQUEST = "code/swarm/ours_v4.py"
RELAY = "code/swarm/ours_a13_relay.py"
SMOKE = "plan/smoke_v4pp.json"
PLAN = "plan/train_v4pp.json"
EVAL = "eval/verify_runs.py"
MINI = "plan/mini46.json"
RECORD = "plan/caps47.json"
CAPS = dict(reader_cap=64, answerer_cap=32, max_reader_waves=4, width=16, max_answerer_calls=3,
            max_policy_calls=67, max_generated_tokens_per_rollout=4192)
PINS = {
    REQUEST: "95befb409ad439268cf807fc0006618903796d1b00117151fbc1e9d2cd716acc",
    RELAY: "3ba66ebb4acdfb0bdb531ee3afc5ecf2e744e8174922c49b12d4d1e3e56d7f46",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def once(s, a, b):
    check(s.count(a) == 1, f"expected one source match for {a!r}")
    return s.replace(a, b)


def read_tree(root):
    manifest = root / "runtime.sha256"
    check(root.resolve() == root and manifest.resolve() == manifest, "worker or manifest redirected")
    result = {}
    raw = manifest.read_bytes()
    for line in raw.decode().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        check(name == PurePosixPath(name).as_posix() and "\\" not in name and
              name not in result and name != manifest.name and root in path.parents and
              path.resolve() == path and path.is_file(), "invalid inventory path")
        data = path.read_bytes()
        check(sha(data) == expected, "source drift: " + name)
        result[name] = data
    check(set(PINS) | {TRAIN,CHECK,SMOKE,PLAN,"code/swarm/learning46.py","code/swarm/engine.py",
                        "code/swarm/alias_scoring.py","plan/clean/split_audit.json"} <= set(result),
          "not an installed worker")
    actual = {p.relative_to(root).as_posix() for p in (root/"code/swarm").glob("*.py")}
    check(actual <= set(result), "unsealed Python source")
    return result, sha(raw)


def trainer(s):
    s = once(s, '"reader_cap": 32, "answerer_cap": 16,',
             '"reader_cap": 64, "answerer_cap": 32,')
    s = once(s, '(16 if ":answerer" in c["action"] else 32)', '(32 if ":answerer" in c["action"] else 64)')
    s = once(s, '        for c in a19.stage_d.all_calls(row):',
             '''        recorded47 = list(a19.stage_d.all_calls(row))
        require(len(recorded47) <= 67 and sum(x["completion_tokens"] for x in recorded47) <= 4192,
                "Swarm generation budget exceeded")
        for c in recorded47:
            require(0 < c["completion_tokens"] <= c["cap"] and c["prompt_tokens"]+c["cap"] <= 40960,
                    "Invalid recorded length")''')
    return once(s, '        results = self.engine.generate(requests)',
                '''        require(all(r.cap == (32 if r.action.endswith(":answerer") else 64)
                    for r in requests), "Incorrect role cap")
        results = self.engine.generate(requests)''')


def verifier(s):
    s = once(s, 'reader_cap=32, answerer_cap=16,', 'reader_cap=64, answerer_cap=32,')
    s = once(s, 'cap=16 if role == "answerer" else 32', 'cap=32 if role == "answerer" else 64')
    # Legacy solo ablation is unreachable in these registered arms. Keep its answerer consistent.
    s = once(s, 'temperature=0.7, cap=16)', 'temperature=0.7, cap=32)')
    s = once(s, '        calls = factual_calls(row)\n        route(calls, q, gold, ep, offset, hands_for(q),',
             '''        calls = factual_calls(row)
        check(len(calls) <= 67 and sum(x["completion_tokens"] for x in calls.values()) <= 4192,
              "generation budget exceeded")
        check(all(c["prompt_tokens"] + c["cap"] <= 40960 and c["finish"] in ("length","stop") and
                  (c["finish"] != "length" or c["completion_tokens"] == c["cap"])
                  for c in calls.values()), "context length or termination")
        route(calls, q, gold, ep, offset, hands_for(q),''')
    return once(s, '    report.update(credit=credit, calls=len(all_calls), stack_sha256=digest(stack),',
                '''    report["termination"] = dict(
        calls=len(all_calls), cut=sum(c["finish"]=="length" for _, c in all_calls.values()),
        final_calls=len(rows), final_cut=sum(r["waves"][-1]["answerer"]["finish"]=="length" for r in rows),
        parse_failures=sum(not r["parsable"] for r in rows))
    report.update(credit=credit, calls=len(all_calls), stack_sha256=digest(stack),''')


def adapt_mini(files, old, source_manifest, second):
    proof = json.loads(old[MINI])
    for name,h in proof["after"].items():
        check(sha(old[name]) == h, "MiniCPM provenance mismatch: " + name)
    for name in ("preflight.py","qualify.py"):
        raw = (second/name).read_bytes()
        check(sha(raw) == proof["scripts"][name], "Mini adapter script drift " + name)
        text = raw.decode()
        if name == "preflight.py":
            text = once(text, 'q.cap == (32 if j<2 else 16)', 'q.cap == (64 if j<2 else 32)')
        else:
            check(text.count("plan/preflight46.json") == 2, "unexpected qualification report path")
            text = text.replace("plan/preflight46.json", "plan/preflight47.json")
            text = once(text, '    assert cpu["passed"] and cpu["files"]==files',
                        '''    assert cpu["sources"] == {p.name:sha(p) for p in (root/"code/swarm").glob("*.py")}
    assert cpu["passed"] and cpu["files"]==files''')
        files["cal47/"+name] = text.encode()
    files[TRAIN] = once(files[TRAIN].decode(), 'gate["manifest_sha256"] == digest(proof) and',
                        '''gate["manifest_sha256"] == digest(proof) and
            gate["cpu_sha256"] == digest(ROOT/"plan/preflight47.json") and
            gate["script_sha256"] == digest(ROOT/"cal47/qualify.py") and''').encode()
    files[CHECK] = once(files[CHECK].decode(), 'gate["manifest_sha256"]==file_sha(Path("plan/mini46.json")) and',
                        '''gate["manifest_sha256"]==file_sha(Path("plan/mini46.json")) and
              gate["cpu_sha256"]==file_sha(Path("plan/preflight47.json")) and
              gate["script_sha256"]==file_sha(Path("cal47/qualify.py")) and''').encode()
    proof.update(source_manifest47=source_manifest, source_proof47=sha(old[MINI]),
                 source_scripts46=proof["scripts"].copy())
    for name in ("preflight.py","qualify.py"):
        proof["scripts"][name] = sha(files["cal47/"+name])
    for rel in set(proof["after"]) | {SMOKE, PLAN, "cal47/qualify.py", "cal47/preflight.py"}:
        proof["after"][rel] = sha(files[rel])
    files[MINI] = encode(proof)


def transform(old, manifest_hash, second):
    check(RECORD not in old, "already calibrated")
    for name,h in PINS.items():
        check(sha(old[name]) == h, "unexpected historical request code " + name)
    check(b"compiled_vllm" in old["code/swarm/alias_scoring.py"] and
          b"scheduler_verified" in old["code/swarm/engine.py"], "unqualified serving stack")
    files = old.copy()
    files[REQUEST] = once(old[REQUEST].decode(), 'READER_CAP, ANSWER_CAP, MAX_WAVES = 32, 16, 4',
                          'READER_CAP, ANSWER_CAP, MAX_WAVES = 64, 32, 4').encode()
    files[TRAIN] = trainer(old[TRAIN].decode()).encode()
    files[CHECK] = verifier(old[CHECK].decode()).encode()
    smoke, training = json.loads(old[SMOKE]), json.loads(old[PLAN])
    check((smoke["reader_cap"], smoke["answerer_cap"], smoke["max_reader_waves"]) == (32,16,4),
          "unexpected role caps")
    check(training["stage_a"]["path"] == SMOKE and training["stage_a"]["sha256"] == sha(old[SMOKE]),
          "unbound smoke plan")
    smoke.update(reader_cap=64, answerer_cap=32)
    files[SMOKE] = encode(smoke)
    training["stage_a"]["sha256"] = sha(files[SMOKE])
    files[PLAN] = encode(training)
    if EVAL in files:
        ev = once(files[EVAL].decode(), "reader_cap=32, answerer_cap=16", "reader_cap=64, answerer_cap=32")
        files[EVAL] = once(ev, "q.cap == (16 if answering else 32)", "q.cap == (32 if answering else 64)").encode()
    if MINI in files:
        adapt_mini(files, old, manifest_hash, second)
    changed = {k:dict(before=sha(old[k]) if k in old else None,after=sha(b))
               for k,b in files.items() if b != old.get(k)}
    files[RECORD] = encode(dict(schema=1, source_runtime_sha256=manifest_hash,
                                script_sha256=sha(Path(__file__).read_bytes()), changed=changed,
                                bounds=CAPS, model="mini" if MINI in files else "qwen",
                                split_audit_sha256=sha(files["plan/clean/split_audit.json"])))
    validate(files)
    return files


def validate(files):
    record = json.loads(files[RECORD])
    check(record["bounds"] == CAPS and record["script_sha256"] == sha(Path(__file__).read_bytes()),
          "wrong cap version")
    check(record["split_audit_sha256"] == sha(files["plan/clean/split_audit.json"]),
          "split mismatch")
    for name, proof in record["changed"].items():
        check(sha(files[name]) == proof["after"], "changed after calibration " + name)
        if name.endswith(".py"):
            compile(files[name], name, "exec")
    train = files[TRAIN].decode()
    audit = files[CHECK].decode()
    check('READER_CAP, ANSWER_CAP, MAX_WAVES = 64, 32, 4' in files[REQUEST].decode()
          and 'ANSWER_CAP, prompts, adapter=False' in files[REQUEST].decode()
          and sha(files[RELAY]) == PINS[RELAY] and b'text, READER_CAP,' in files[RELAY],
          "request caps")
    check('"reader_cap": 64, "answerer_cap": 32' in train and
          '32 if ":answerer" in c["action"] else 64' in train and
          '32 if r.action.endswith(":answerer") else 64' in train and
          'reader_cap=64, answerer_cap=32' in audit and
          'cap=32 if role == "answerer" else 64' in audit and all('<= 4192' in s for s in (train,audit)),
          "training or audit caps")
    check(not re.search(r'\bcap\s*=\s*16\b|reader_cap"?\s*[:=]\s*32\b|answerer_cap"?\s*[:=]\s*16\b',
                        train+audit+files.get(EVAL,b"").decode()), "legacy cap")
    check(json.loads(files[PLAN])["stage_a"]["sha256"] == sha(files[SMOKE]) and
          json.loads(files[SMOKE])["reader_cap"] == 64 and json.loads(files[SMOKE])["answerer_cap"] == 32,
          "plan cap mismatch")
    if EVAL in files:
        check(b"reader_cap=64, answerer_cap=32" in files[EVAL] and
              b"q.cap == (32 if answering else 64)" in files[EVAL], "eval caps")
    if MINI in files:
        proof = json.loads(files[MINI])
        check(record["model"] == "mini" and all(sha(files[k]) == h for k,h in proof["after"].items())
              and b'64 if j<2 else 32' in files["cal47/preflight.py"]
              and b"plan/preflight47.json" in files["cal47/qualify.py"], "MiniCPM qualification")
    return record


def build(source, target, second):
    check(source.is_absolute() and target.is_absolute() and target.resolve() == target,
          "use absolute, non-symlink paths")
    check(source not in (target,*target.parents) and target not in source.parents,
          "use separate worker directories")
    check(not target.exists() or not any(target.iterdir()), "output must be a new empty directory")
    original, digest = read_tree(source)
    files = transform(original, digest, second)
    for name, raw in files.items():
        p = target/name
        check(p.resolve() == p and target in p.parents, "unexpected destination")
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb") as f:
            f.write(raw)
    with (target/"runtime.sha256").open("xb") as f:
        f.write("".join(f"{sha(files[k])}  {k}\n" for k in sorted(files)).encode())
    check(read_tree(source)[1] == digest, "source changed during copy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path,nargs="?")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--second",type=Path,default=HERE.parent/"second")
    args = parser.parse_args()
    check(__debug__, "standard Python required")
    if args.verify:
        check(args.out is None, "use --verify DEST")
        target = args.source
    else:
        check(args.out is not None, "expected SOURCE and EMPTY_DEST")
        build(args.source,args.out,args.second)
        target = args.out
    files, signature = read_tree(target)
    receipt = validate(files)
    print(json.dumps(dict(passed=True, model=receipt["model"], runtime_sha256=signature,
                          changed=sorted(receipt["changed"]), path=str(target), **CAPS)))


if __name__ == "__main__":
    main()
