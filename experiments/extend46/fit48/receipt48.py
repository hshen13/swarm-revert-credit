"""Verify fit48 stage membership, development eligibility and committed training outputs."""
from pathlib import Path
from hashlib import sha256
import json
import math
import os
import sys

D = Path(__file__).resolve().parent
J = D.parent
FIT = Path("/dev/shm/arr_swarm_extend46/fit48")
STAGES = {"wiki": ("wiki",), "rest": ("musique","hotpot")}
BACKEND = "trainer_forward48"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def put(path, data):
    if path.exists():
        assert path.read_bytes() == data, "existing receipt changed"
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def jobs():
    records = [tuple(x) for x in read(J/"fit_plan.json")["jobs"]]
    arms = ("S","F-GP","F-CS","F-GS","R0","RD")
    goal = {(ds,a,i) for ds in ("wiki","hotpot","musique")
            for a in (arms + ("MATCH","SHUFFLE") if ds == "musique" else arms)
            for i in range(1, 6 if ds == "musique" else 4)}
    assert len(records) == 76 and set(records) == goal
    assert "".join("%s %s %s\n"%row for row in records) == (J/"jobs.txt").read_text()
    return records


def gate(folder, ds):
    base = folder / "dev" / ("qwen-" + ds)
    p = base.with_suffix(".json")
    score = read(p)
    assert score["dataset"] == ds and score["model"] == "qwen" and score["n"] == 50
    assert score["em"] == score["correct"] / 50
    cut = False
    for key in ("all","final"):
        x = score["truncation"][key]
        assert 0 <= x["cut"] <= x["n"] and x["cut_rate"] == x["cut"] / x["n"]
        cut |= 20*x["cut"] >= x["n"]
    passed = 10 <= score["correct"] <= 40 and not cut
    assert passed == score["passed"]
    assert base.with_suffix(".status").read_text().strip() == ("pass" if passed else "ineligible")
    return passed, cut, sha(p)


def decision(ds):
    assert ds in ("wiki","musique","hotpot")
    passed, cut, h = gate(J,ds)
    if ds == "wiki":
        assert passed, "2Wiki must pass the original 32/16 gate"
        return True, (32,16), h
    if not cut:
        assert not (J/"cal47/dev"/f"qwen-{ds}.status").exists(), "unplanned recalibration"
        return passed, (32,16), h
    passed, _, h = gate(J/"cal47", ds)
    return passed, (64,32), h


def plan(stage):
    chosen = {}
    for ds in STAGES[stage]:
        passed, caps, h = decision(ds)
        if passed:
            chosen[ds] = (caps,h)
    records = [x for x in jobs() if x[0] in STAGES[stage]]
    assert len(records) == (18 if stage == "wiki" else 58)
    return {D/"verified"/ds/f"{a}-s{i}.json": chosen[ds] for ds,a,i in records if ds in chosen}


def seal(stage, count):
    assert Path.cwd().resolve() == J
    expected = plan(stage)
    actual = {p for ds in STAGES[stage] for p in (D/"verified"/ds).glob("*.json")}
    assert actual == set(expected) and count == len(expected)
    for path, (caps, dev) in expected.items():
        r = read(path)
        assert r["dataset"] == path.parent.name and r["run"] == path.stem
        assert tuple(r["caps"]) == caps and r["dev"] == dev and r["backend"] == BACKEND
        assert not r["review"] and r["runtime"] == sha(FIT/r["dataset"]/"runtime.sha256")
    locks = ["fit48/locked.sha256","train46.sha256","dev46.done","cal47/locked.sha256"]
    if stage == "rest":
        locks.extend(["fit48/wiki.done","cal47/dev47.done"])
    locks.extend(p.relative_to(J).as_posix() for p in sorted(actual))
    put(D/(stage+".done"), "".join(f"{sha(J/k)}  {k}\n" for k in locks).encode())


def verify(ds, head):
    w = Path.cwd().resolve()
    assert w == FIT/ds and ds in ("wiki","musique","hotpot")
    arm, seed = head.rsplit("-s",1)
    assert (ds,arm,int(seed)) in jobs() and head == f"{arm}-s{int(seed)}"
    passed, caps, dev = decision(ds)
    assert passed
    home = w / "results/clean_train" / head
    ck = w / "adapters/clean_train" / head
    cfg = read(home/"config.json")
    assert (cfg["reader_cap"], cfg["answerer_cap"]) == caps
    assert (cfg["arm"],cfg["seed_index"]) == (arm,int(seed))
    r = w / "checks" / (head+".json")
    report = read(r)
    assert not report["errors"] and not report["review"], "review required"
    assert report["status"] in ("pass","incomplete") and report["retokenized_factual_prompts"] > 0
    assert report["verifier_sha256"] == sha(w/"train/verify_train.py")
    run = report["runs"][head]
    assert run["status"] == "complete" and len(run["updates"]) == 8
    last = ck/"update_8"
    final = read(home/"update_8/summary.json")
    assert final["checkpoint"] == {f:sha(last/f) for f in ("adapter_config.json","adapter_model.safetensors")}
    elapsed = 0.
    for i, result in enumerate(run["updates"], 1):
        d = home / f"update_{i}"
        info = read(d/"summary.json")
        assert result["summary_sha256"] == sha(d/"summary.json")
        assert result["credit"]["path"] == BACKEND, "stale scoring backend"
        assert result["step"] == info["step"] == i and info["arm"] == arm
        assert info["seed_index"] == int(seed) and info["rollouts"] == 64 and len(info["optimizer_steps"]) == 8
        assert all(sha(d/n) == v for n,v in info["files"].items())
        assert math.isfinite(info["elapsed_this_attempt"]) and info["elapsed_this_attempt"] > 0
        elapsed += info["elapsed_this_attempt"]
    paths = sorted(f for parent in (ck,home) for f in parent.rglob("*") if f.is_file() and f.name != "run.lock")
    assert all(f.resolve() == f and f.is_relative_to(w) for f in paths)
    manifest = {str(f.relative_to(w)):sha(f) for f in paths}
    entry = dict(dataset=ds, run=head, initial=read(home/"update_1/summary.json")["before"]["weights"],
                 after=final["after"]["weights"], checkpoint=final["checkpoint"], runtime=sha(w/"runtime.sha256"),
                 caps=caps, dev=dev, backend=BACKEND, report=sha(r), rollouts=512, optimizer_steps=64,
                 elapsed=elapsed, files=manifest, sizes=sum(p.stat().st_size for p in paths), review=report["review"])
    out = D/"verified"/ds/(head+".json")
    for other in out.parent.glob("*.json"):
        assert read(other)["initial"] == entry["initial"] and read(other)["runtime"] == entry["runtime"]
    put(out, (json.dumps(entry,ensure_ascii=True,allow_nan=False,sort_keys=True,indent=2)+"\n").encode())
    print("verified", ds, head, sha(out), int(elapsed), entry["sizes"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("standard Python required")
    mode, name, *args = sys.argv[1:]
    if mode == "--plan":
        print("eligible", name, len(plan(name)), flush=True)
    elif mode == "--decision":
        print("pass" if decision(name)[0] else "ineligible")
    elif mode == "--seal":
        seal(name, int(args[0]))
    else:
        verify(mode, name)
