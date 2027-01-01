"""Read-only local consistency check for one already reviewed relay58 trial.

    python -B audit75/activation75.py TRIAL --reviewed-seal-sha256 HEX

HEX must come from an independent record of the successful server review.
Never derive it from the supplied folder. The mirror contains 25 anonymous
JSON files only. No private logs, data, weights or server programs are read.
This cannot establish execution, verify log contents, attest a live adapter,
qualify a new model, or replace the queue checks and relay58/run.sh review.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

J = Path(__file__).resolve().parents[1]
E = J/"evidence"
D = J/"relay58"
READY = "43c1ae5d1b5dff0d18891ca9cfa0c271d6e14952cda4491c76596ee919c2046a"
EXTERNAL = {"/workspace/arr_sd_shared/fetch_then_run.sh", "/workspace/arr_shared/gpu_run.sh",
            "/workspace/arr_sd_shared/launch.sh", "../clean_qa_20261221/environment.sh"}
MIRROR = {"relay58/prepared.json", "relay54/preflight-qwen.json", "relay55/qwen.json",
          "fit50/verified/wiki/RD-s1.json", "fit50/locked.sha256"}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def h(raw):
    return sha256(raw).hexdigest()


def _pin(x):
    return type(x) is str and bool(re.fullmatch("[a-f0-9]{64}", x))


def _read(path, cap=None):
    need(path.resolve(strict=True) == path and path.is_file(), "noncanonical file")
    if cap is not None:
        need(path.stat().st_nlink == 1 and 0 < path.stat().st_size < cap, "unexpected file size or link")
    return path.read_bytes()


def _pins():
    # Authenticate the fixed inventory before importing any pilot modules.
    ready = _read(D/"ready.sha256")
    need(h(ready) == READY, "ready pin drift")
    locked = {}
    for file in ("relay58/ready.sha256","relay58/inputs.sha256"):
        source = ready if file.endswith("/ready.sha256") else locked[file]
        for line in source.decode("ascii").splitlines():
            pin, name = line.split("  ", 1)
            if name in EXTERNAL:
                continue
            need(_pin(pin) and name not in locked and not Path(name).is_absolute()
                 and ".." not in Path(name).parts, "invalid inventory")
            raw = _read((E if name in MIRROR else J)/name)
            need(h(raw) == pin, "local input drift: " + name)
            locked[name] = raw
    need(len(locked) == 18 and set(locked) >= MIRROR, "incomplete trusted inputs")
    return locked


_TRUST = _pins()
sys.path.insert(0, str(D))
import pilot as p

for mod in (p, p.verify, p.supplement):
    f = Path(mod.__file__).resolve()
    need(f.parent == D and _TRUST["relay58/"+f.name] == f.read_bytes(), "wrong pilot import")


def _references():
    locked = _pins()
    need(locked == _TRUST, "input changed after import")

    def load(name):
        return json.loads(locked[name], object_pairs_hook=p.i.distinct)

    receipt = "fit50/verified/wiki/RD-s1.json"
    rec = load(receipt)
    profile, = (r for r in load("relay54/preflight-qwen.json")["records"] if r["run"] == "RD-s1")
    a = profile["adapter"]
    need(rec["run"] == p.RUN == "RD-s1" and profile["dataset"] == rec["dataset"] == "wiki"
         and profile["model"] == "qwen" and profile["mode"] == "reader"
         and profile["model_revision"] == p.i.MODELS["qwen"][2]
         and profile["caps"] == rec["caps"] == [32,16]
         and profile["train_answerer"] is False and p.ID == a["adapter_id"] == 5
         and h(locked[receipt]) == p.PIN == a["receipt_sha256"] == p.i.RECEIPTS["wiki","RD-s1"]
         and rec["checkpoint"] == a["source"] and rec["initial"] == p.i.INIT
         and rec["runtime"] == profile["runtime_sha256"] == p.i.RUNTIMES["qwen","wiki"]
         and rec["backend"] == "trainer_union50" and rec["rollouts"] == 512
         and rec["optimizer_steps"] == 64 and rec["review"] == [], "receipt or profile mismatch")
    m = load("relay55/qwen.json")["manifest"]
    p.verify._manifest(m)
    need(p.digest(p.supplement.policy()) == p.EXTRA, "supplement changed")
    anchor = dict(schema=1,run=p.RUN,receipt=p.PIN,profile=p.digest(profile),manifest=p.digest(m),
                  stages=list(p.STAGES),labels=list(p.LABELS),policy=p.verify.POLICY,supplement=p.EXTRA,
                  lock=h(locked["relay58/inputs.sha256"]),code=h(locked["relay58/pilot.py"]),
                  limits=list(p.TIMES),pilot_only=True)
    prompts = [q["prompt_tokens"]+k for q in m for k in range(q["completion_tokens"])]
    expected = dict(scope="CPU preflight only. No HF/vLLM inference or numerical qualification.",
                    anchor=anchor,export=profile["adapter_sha256"],map=a["proof"]["tensor_map_sha256"],
                    tensors=a["proof"]["tensors"],requests=len(m),roles=dict(Counter(q["role"] for q in m)),
                    hf_forwards=4*len(m),vllm_requests=len(p.verify.SERVE)*len(prompts),
                    vllm_input_tokens=len(p.verify.SERVE)*sum(prompts))
    need(p.digest(load("relay58/prepared.json")) == p.digest(expected)
         and (len(m), len(prompts), sum(prompts)) == (64,221,31252), "prepare mismatch")
    return m, profile, anchor


FIELDS = {f"{stage}.{part}.json" for stage in p.STAGES for part in ("begin","end","exit")}
FILES = FIELDS | {k+".json" for k in p.LABELS} | {"start.json","result.json"}
# run.sh redirects the outer fetch command to ticket.log before the EXIT trap
# calls finalize. The three stage logs live at the same directory level.
LOGS = {k+".log" for k in (*p.STAGES,"ticket")}
LIMIT = 512*1024


def _wire(obj):
    # pilot.put preserves order, including the two reference modes.
    return (json.dumps(obj, ensure_ascii=True, separators=(",",":"), allow_nan=False)+"\n").encode()


def _parse(raw):
    need(type(raw) is bytes and 0 < len(raw) < LIMIT, "invalid record size")
    val = json.loads(raw.decode("ascii"), object_pairs_hook=p.i.distinct)
    need(type(val) is dict and _wire(val) == raw, "noncanonical record")
    return val


def _seal(raw, reviewed):
    need(_pin(reviewed) and type(raw) is bytes and h(raw) == reviewed, "wrong detached review pin")
    s = _parse(raw)
    need(set(s) == {"status","exit","files","log_hashes"} and s["status"] == "pass"
         and type(s["exit"]) is int and s["exit"] == 0, "unsuccessful trial")
    files, logs = s["files"], s["log_hashes"]
    need(type(files) is dict and list(files) == sorted(FILES) and all(map(_pin, files.values())),
         "unexpected trial inventory")
    need(type(logs) is dict and list(logs) == sorted(LOGS) and all(map(_pin, logs.values())),
         "unexpected log commitments")
    return s


def _sequence(data):
    seen = set()
    last = 0
    for stage in p.STAGES:
        start, end, code = (data[f"{stage}.{part}.json"] for part in ("begin","end","exit"))
        need(set(start) == {"stage","pid","start_ns"} and set(end) == {"stage","pid","end_ns"}
             and set(code) == {"stage","status"} and start["stage"] == end["stage"] == code["stage"] == stage
             and type(code["status"]) is int and code["status"] == 0, "incomplete stage")
        pid, t0, t1 = start["pid"], start["start_ns"], end["end_ns"]
        need(all(type(x) is int for x in (pid, end["pid"], t0, t1)) and pid == end["pid"]
             and pid > 0 and pid not in seen and last < t0 < t1, "invalid process order")
        seen.add(pid)
        last = t1


def _replay(packet, reviewed):
    need(set(packet) == FILES | {"seal.json"}, "unexpected mirror inventory")
    seal = _seal(packet["seal.json"], reviewed)
    need(all(h(packet[name]) == pin for name, pin in seal["files"].items()), "changed record")
    data = {name: _parse(packet[name]) for name in FILES}
    manifest, profile, anchor = _references()
    need(packet["start.json"] == _wire(anchor), "start anchor mismatch")
    _sequence(data)
    records = {k:data[k+".json"] for k in p.LABELS}
    result = p.validate(manifest, profile, records)
    need(result["status"] == "pass" and result["passed"] is True
         and set(result["reports"]) == {"hf","hf_repeat","supplement"}
         and all(report["status"] == "pass" and report["passed"] is True
                 for report in result["reports"].values()), "numerical gate not satisfied")
    need(packet["result.json"] == _wire(result) and result["records_sha256"] == p.digest(records),
         "result differs from numerical replay")
    return result["records_sha256"]


def audit(trial, *, reviewed_seal_sha256):
    """Read only expected JSON names in a local, independently mirrored folder."""
    need(_pin(reviewed_seal_sha256), "expected external server review SHA-256")
    base = Path(trial).absolute()
    need(not base.drive.startswith("\\\\") and base.resolve(strict=True) == base and base.is_dir(),
         "nonlocal or noncanonical trial path")
    names = FILES | {"seal.json"}
    need({f.name for f in base.iterdir()} == names, "unexpected mirror inventory")
    packet = {"seal.json": _read(base/"seal.json", LIMIT)}
    try:
        _seal(packet["seal.json"], reviewed_seal_sha256)
        for name in FILES:
            packet[name] = _read(base/name, LIMIT)
        digest = _replay(packet, reviewed_seal_sha256)
    except (KeyError, IndexError, AttributeError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError("malformed activation journal") from exc
    need({f.name for f in base.iterdir()} == names
         and all(_read(base/name, LIMIT) == raw for name,raw in packet.items()), "mirror changed")
    return dict(scope="Local consistency only. No qualification or authorization.",
                official_server_review_required=True, log_contents_checked=False, authorizes_use=False,
                run=p.RUN, model="qwen", dataset="wiki", reviewed_seal_sha256=reviewed_seal_sha256,
                records_sha256=digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--reviewed-seal-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.trial, reviewed_seal_sha256=args.reviewed_seal_sha256), sort_keys=True))
