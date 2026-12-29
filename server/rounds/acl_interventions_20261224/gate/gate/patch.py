"""Install F-GP only in a fresh, isolated copy of the frozen amendment-04 runtime.
No GPU calls, network access or data access. Patching uses replace, never in-place writes.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
import tempfile

TRAINER = "code/swarm/clean_train.py"
CREDIT = "code/swarm/ours_a25_train.py"
CHECK = "train/verify_train.py"
REPLAY = "eval/verify_runs.py"
BLIND = "blind_audit.py"
ORIGINAL = {
    TRAINER: "6020cc7f338f9f3b824f695254dd4c9237b63da45a038dd28191db368405b805",
    CREDIT: "4adb0d31cbc322d838488e7882944ea25820a9216b99b4b5c2758e51a26650ce",
    CHECK: "40327cbf4ade77352849aa3e6eb4bb9830db2decbab43dc0d06373f123550f47",
    REPLAY: "267da0ddccc1a70418960f2c3f2b5b76aa6f473db7909aed0055af0bc43b72ba",
    BLIND: "3a719515c077ed82c77cc79cef7090c7bb31e728ad036dca83eab671fe863787",
    "eval/run_eval.py": "a3ae4ab087092101985daa287cea821efc7a181294971721e31c2942568d3bd3",
    "verify_exports.py": "f6800e3bf8d068fbe8a65787d420360782221e39e6f2f06ddb82ca6a9c9fd9f9",
}
OLD_ARMS = 'ARMS = ("S", "F-CS", "F-GS", "BL-SHARP", "BL-CCPO", "BL-LEAD-8")'
NEW_ARMS = 'ARMS = ("F-GP",)'
RUNS = ["F-GP-s1", "F-GP-s2", "F-GP-s3"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def replace_once(s, old, new):
    require(s.count(old) == 1, "missing or ambiguous source: " + old[:100])
    return s.replace(old, new)


def adapt(name, original):
    """Freeze the training intervention and separately reconstruct it in the CPU verifier."""
    require(digest(original) == ORIGINAL[name], "unexpected amendment-04 source: " + name)
    s = original.decode("utf-8")
    if name in (TRAINER, CHECK, REPLAY):
        s = replace_once(s, OLD_ARMS, NEW_ARMS)
    if name == CREDIT:
        s = replace_once(s, 'GROUP_ARMS = ("F-GS", "F-GU")', 'GROUP_ARMS = ("F-GS", "F-GU", "F-GP")')
        s = replace_once(s, '                weight = group[episode]', '''                weight = group[episode]
                # Keep the four-rollout peer set fixed, even for a rollout without a post.
                if arm == "F-GP" and not write["posted"]:
                    weight = 0.''')
    elif name == CHECK:
        s = replace_once(s, 'if arm != "F-GS":', 'if arm not in ("F-GS", "F-GP"):')
        s = replace_once(s, 'if arm == "F-GS":\n            peers', 'if arm in ("F-GS", "F-GP"):\n            peers')
        s = replace_once(s, '            group = level - math.fsum(peers) / 3',
                         '            check(len(peers) == 3, "wrong peer count")\n            group = level - math.fsum(peers) / 3')
        s = replace_once(s, '    edits = iter(scores["edits"])', '''    gate = Counter(posted=0, silent=0, rejected=0, kept_nonzero=0, masked_nonzero=0)
    edits = iter(scores["edits"])''')
        s = replace_once(s, '''                if arm == "F-GS":
                    delta = group''','''                if arm == "F-GP":
                    posted = w["check"] == "posted"
                    check(type(w["posted"]) is bool and w["posted"] == posted, "gate status drift")
                    gate["posted" if posted else ("silent" if w["check"] == "none" else "rejected")] += 1
                    gate["kept_nonzero" if posted else "masked_nonzero"] += int(group != 0)
                    delta = group if posted else 0.
                elif arm == "F-GS":
                    delta = group''')
        s = replace_once(s, '    return expected, {"boards": index, "edits": len(removals), "path": paths[0]}',
                         '''    check(arm == "F-GP" and index == len(rows) and not removals, "unexpected edits")
    return expected, {"boards": index, "edits": 0, "path": paths[0], "gate": dict(gate)}''')
        for old,new in [('out["complete_runs"] == 18','out["complete_runs"] == 3'),
                        ('(144, 1152, 9216, 45)','(24, 192, 1536, 0)'),
                        ('expected_runs=18','expected_runs=3'),('report["complete_runs"] < 18','report["complete_runs"] < 3')]:
            s = replace_once(s, old, new)
    elif name == BLIND:
        s = replace_once(s, '("S","F-CS","F-GS","BL-SHARP","BL-CCPO","BL-LEAD-8")','("F-GP",)')
        s = replace_once(s, 'ALL = TRAINED | set(MODES) | {"base"}','ALL = TRAINED')
    elif name == REPLAY:
        s = replace_once(s, 'ALL = set(TRAINED) | set(SINGLE) | {"base"}','ALL = set(TRAINED)')
        s = replace_once(s, 'expected 28 held runs','expected three F-GP held runs')
    compile(s, name, "exec")
    return s.encode("utf-8")


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def install(root, gate, apply):
    require(root == gate.parent and gate.name == "gate", "run from the dedicated experiment root")
    require(root.name != "clean_qa_20261221" and "acl_verified_20261224" not in root.parts,
            "protected study directory")
    paths = {k: root/k for k in ORIGINAL}
    receipt = gate / "manifest.json"
    for p in [*paths.values(), receipt]:
        require(p.resolve() == p, "symlink in source path: " + str(p))
    if receipt.exists():
        doc = json.loads(receipt.read_bytes())
        require(doc["original"] == ORIGINAL and doc["runs"] == RUNS, "unexpected patch manifest")
        require(doc["patch_sha256"] == digest(Path(__file__).read_bytes()), "patch script changed")
        require(doc["installed"] == {k:digest(p.read_bytes()) for k,p in paths.items()}, "installed file changed")
        print("F-GP source hashes verified.")
        return
    require(apply, "not installed. Use --apply once on a fresh copy.")
    for folder in ("results/clean_train","adapters/clean_train","results/eval","results/exports"):
        p = root/folder
        require(p.resolve() == p and (not p.exists() or not any(p.iterdir())), "occupied or shared: " + folder)
    for file in ("results/blind_receipt.json","results/verify.json","results/observations.json",
                 "results/verify_training.json","queue/study.running"):
        require(not (root/file).exists(), "original experiment state: " + file)
    prepared = {k:adapt(k,p.read_bytes()) for k,p in paths.items()}
    doc = {"original":ORIGINAL,"installed":{k:digest(v) for k,v in prepared.items()},
           "runs":RUNS,"patch_sha256":digest(Path(__file__).read_bytes()),
           "reader_weight":"posted * (s_sync - mean(s_sync of the other three rollouts))",
           "answerer":"unchanged","updates":8,"steps_per_update":8,"eval_items_per_seed":300}
    for k,p in paths.items():
        if doc["installed"][k] != ORIGINAL[k]:
            atomic_write(p,prepared[k])
    atomic_write(receipt,(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode())
    install(root,gate,False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="apply once in an isolated copy")
    args = parser.parse_args()
    install(Path.cwd().resolve(),Path(__file__).resolve().parent,args.apply)
