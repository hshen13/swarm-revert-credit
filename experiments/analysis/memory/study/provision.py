"""Portable data binding. The historical machine launcher is not required."""
from pathlib import Path
import hashlib
import json
import os
import shutil

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent / "work"
SOURCE = CODE.parents[1] / "followup"
TMP = ROOT / "scratch"
SPLIT = "plan/clean/split.json"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SPLIT_SHA = "e63c866040c85c52d019c044569b7585000d7fb25161374c9715bcac3e7a5ab6"
IN_SHA = "5a98c1f8697471b27c44aafe99401bdaedcbef484997fa4ea7636b8cd00877ff"
ORDER = "598dccfb16ce25b43fba3db57c9ffe87b08530683bb2bf73e3a21ec05cc67005"
ANS_SHA = "153bb6dd881cee2752d601aab8937b0398c39e108d0efe6bc599144cb95f91d2"
POLICIES = ["base", "S-s1", "F-CS-s1", "S-s2", "F-CS-s2", "S-s3", "F-CS-s3"]
FREEZE = ROOT / "freeze.sha256"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
        return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def adapter(a):
    require(a in POLICIES[1:], "unexpected checkpoint")
    return SOURCE / "adapters/clean_train" / a / "update_8"


def guard():
    require(__debug__ and Path.cwd() == ROOT and ROOT.resolve() == ROOT, "work directory")
    require(ROOT.stat().st_mode & 0o077 == 0, "private work directory required")
    require(not (ROOT / "STOP").exists(), "stop requested")
    require(not list((ROOT / "plan").rglob("*.labels*")), "unexpected label file in work")
    require(TMP.is_dir() and TMP.resolve() == TMP, "private scratch directory required")
    require(shutil.disk_usage(ROOT).free > 40 * 2**30 + 72_000_000, "insufficient space")


def verify():
    guard()
    for row in FREEZE.read_text(encoding="utf8").splitlines():
        h, n = row.split("  ", 1)
        p = (CODE.parents[1] / n).resolve()
        require(p.is_relative_to(CODE.parents[1]) and sha(p) == h, "local file changed: " + n)
    require(sha(SPLIT) == SPLIT_SHA and sha("plan/clean/held.inputs.jsonl") == IN_SHA, "split or visible inputs")
    from swarm.runtime import snapshot
    require((snapshot("qwen35_9b") / "tokenizer.json").is_file(), "missing pinned snapshot")
