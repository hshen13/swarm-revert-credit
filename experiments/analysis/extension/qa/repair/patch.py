"""Install the F-RP intervention in a fresh, isolated amendment-04 QA copy."""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import tempfile

TRAINER = "code/swarm/clean_train.py"
CREDIT = "code/swarm/ours_a25_train.py"
ADD = "code/swarm/substitute.py"
CHECK = "train/verify_train.py"
REPLAY = "eval/verify_runs.py"
BLIND = "blind_audit.py"
ORIGINAL = {
    "code/swarm/alias_scoring.py": "733c1fc28c08d58263fd40ce5f85810e43ce39cd100b2e9ea01eb45dfc6e06d4",
    TRAINER: "6020cc7f338f9f3b824f695254dd4c9237b63da45a038dd28191db368405b805",
    CREDIT: "d51fba70fb75f219155730a1eb3cf487671a41ab151bafc71109392ee59fdcd9",
    CHECK: "0b03ea50c1caccde5cf98c0cd5397b6d958f57b621223c2a86867e233a5b7044",
    REPLAY: "267da0ddccc1a70418960f2c3f2b5b76aa6f473db7909aed0055af0bc43b72ba",
    BLIND: "3a719515c077ed82c77cc79cef7090c7bb31e728ad036dca83eab671fe863787",
    "eval/run_eval.py": "a3ae4ab087092101985daa287cea821efc7a181294971721e31c2942568d3bd3",
    "verify_exports.py": "f6800e3bf8d068fbe8a65787d420360782221e39e6f2f06ddb82ca6a9c9fd9f9",
    "code/swarm/ours_v4.py": "f5890559c5749f212290ab7eda46acacc3a51076dddcfef4931e85d82cb82000",
    "code/swarm/ours_a21_response.py": "4a9317aa77b2711f205a4b72866f340f451414715c43e1f069513417c0f866e4",
    "code/swarm/ours_a21.py": "dca6170cf8ba6332dc73dd5f5688b49d771120ed07b635c6f7eeb9afb52219c4",
    "code/swarm/ours_a22.py": "42a57c72a5a3770c8e5b32fc79c3e3e3775b77cd253592dc63a63407efe9ace8",
    "code/swarm/ours_v4_credit.py": "891abc77d45e2cd6b9ea49bcd3b8e9adfaef96551cf9e0f2d9a6959ef49c5f29",
    "code/swarm/scoring.py": "c90e483bacd0341950d18fe6875d9cb228a9c61b97a35f5ae659bbc1dae48f48",
    "code/swarm/ours_a13_relay.py": "4498b7efe2aaf9e4df33f3a8a0002e199cf0b1ad70ed830c8e37cf893cfdce01",
}
OLD_ARMS = 'ARMS = ("S", "F-CS", "F-GS", "BL-SHARP", "BL-CCPO", "BL-LEAD-8")'
RUNS = ["F-RP-s1", "F-RP-s2", "F-RP-s3"]
HERE = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def replace_once(source, target, replacement):
    require(source.count(target) == 1, "missing or ambiguous source: " + target[:80])
    return source.replace(target, replacement)


# No imports from production. Uses the pre-existing verifier's independent
# normalizer, turn reconstruction, evidence deal, deletion and span validator.
AUDIT = '''
def verify_repair(row, q, root, survivors, counts):
    identity = lambda c: (c["wave"], c["reader"])
    target = identity(root)
    hands = hands_for(q)
    slots = {identity(c): c for c in survivors}
    removed = [j for j,c in enumerate(row["waves"][-1]["board"]) if identity(c) not in slots]
    counts["edits"] += 1
    counts["cascades"] += int(len(removed) > 1)
    trial, tests, additions = [], [], []
    for wave, layer in enumerate(row["waves"], 1):
        earlier = len(trial)
        for w in layer["readers"]:
            r = w["reader"]
            if (wave, r) in slots:
                trial.append(slots[wave, r])
                continue
            if (wave, r) <= target or w["check"] not in ("duplicate_pair","duplicate_reader_value","duplicate_value"):
                continue
            counts["candidates"] += 1
            original = set(w["triggers"])
            available = {c["value"] for c in trial[:earlier] if c["reader"] != r and c["wave"]+1 == wave}
            if wave > 1 and not original.intersection(available):
                tests.append([wave,r,"trigger_lost"])
                counts["lost_trigger"] += 1
                continue
            status, value = card(w["call"]["text"], r, hands[r], q["evidence"], trial[:earlier], trial[earlier:])
            tests.append([wave,r,status])
            if status == "posted":
                trial.append(dict(value, share=r, wave=wave))
                additions.append([wave,r])
    counts["repaired_edits"] += int(bool(additions))
    counts["insertions"] += len(additions)
    return trial, dict(removed=removed, checked=tests, inserted=additions,
                       erased_sha256=digest(survivors), repaired_sha256=digest(trial))


'''


def adapt(name, original):
    require(digest(original) == ORIGINAL[name], "unexpected amendment-04 source: " + name)
    s = original.decode("utf-8")
    if name in (TRAINER, CHECK, REPLAY):
        s = replace_once(s, OLD_ARMS, 'ARMS = ("F-RP",)')
    if name == CREDIT:
        # Leave the original query generator and first scorer call entirely
        # intact. Additional queries run in their own worker and scratch path.
        s = replace_once(s, 'from .ours_a21_response import board_queries, probabilities',
                         'from .ours_a21_response import board_queries, probabilities\nfrom .substitute import repair_queries, repair_counts')
        s = replace_once(s, '''    scores = scored["log_scores"]''',
                         '''    if card_only or not include_edits:
        raise ValueError("F-RP requires the full S inventory")
    scores = scored["log_scores"]
    extra, selected, traces = repair_queries(tokenizer, rows, items, edits, shared)
    second = None
    if extra:
        second = score_board_queries(trainer, export, extra, folder / "replacement_only")
        if (second["scorer_stack"] != scored["scorer_stack"] or
                set(second["score_paths"]) != set(scored["score_paths"])):
            raise ValueError("mixed scorer paths or stacks")
    def edit_record(key, original):
        before = probabilities(scores, original)
        record = dict(episode=key[0], wave=key[1], reader=key[2],
                      shared_children=sorted(shared[key]), repair=traces[key],
                      scores=before, baseline_scores=None, delta_sync=0.)
        if key in selected:
            # The synced score uses complete aliases only. A substitute with
            # no matching value anywhere on its board still has zero weight
            # in the likelihood sum, regardless of the raw LM likelihood.
            after = probabilities(second["log_scores"], selected[key])
            if not any(selected[key][1]) and (before[1] != 0 or after[1] != 0):
                raise ValueError("ineligible board changed synchronized credit")
            record.update(scores=after, baseline_scores=before, delta_sync=after[1]-before[1])
        return record''')
        s = replace_once(s, '''              "edits": [{"episode": key[0], "wave": key[1], "reader": key[2],
                         "scores": probabilities(scores, board), "shared_children": sorted(shared[key])}
                        for key, board in edits.items()],
              "scoring": scored}''',
                         '''              "edits": [edit_record(k, b) for k, b in edits.items()],
              "scoring": scored, "repair_scoring": second}
    result["repair_counts"] = repair_counts(result["edits"])''')
        s = replace_once(s, '    scored = score_boards(tokenizer',
                         '''    if arm != "F-RP" or card_only:
        raise ValueError("This deployment only implements F-RP")
    scored = score_boards(tokenizer''')
        s = replace_once(s, 'return weights, {"gpu_seconds": scored["scoring"]["gpu_seconds"],',
                         '''elapsed = scored["scoring"]["gpu_seconds"]
    if scored["repair_scoring"] is not None:
        elapsed += scored["repair_scoring"]["gpu_seconds"]
    return weights, {"gpu_seconds": elapsed,''')
        s = replace_once(s, '"answerer_score": "s_sync"}',
                         '"answerer_score": "s_sync", "repair_counts": scored["repair_counts"]}')
    elif name == CHECK:
        head = "def board_credit(arm, rows, tasks, scores, summary, prompts):\n"
        s = replace_once(s, head+'    data = scores["scoring"]',
                         AUDIT + 'def verify_scoring_stream(data):')
        s = replace_once(s, '    fields(summary["credit"], reader_score="s_sync", answerer_score="s_sync",',
                         '''    if paths[0] == "eager_vllm":
        for field in TOKENS:
            check(data[field] == sum(call[field] for b in data["eager_vllm_calls"] for call in b),
                  "scorer token accounting mismatch")
    check(math.isfinite(data["gpu_seconds"]) and data["gpu_seconds"] >= 0, "invalid scorer duration")
    return logps, paths


''' + head + '''    data = scores["scoring"]
    logps, paths = verify_scoring_stream(data)
    secondary = scores["repair_scoring"]
    elapsed = data["gpu_seconds"]
    if secondary is not None:
        extra_logps, extra_paths = verify_scoring_stream(secondary)
        check(extra_paths[0] == paths[0] and secondary["scorer_stack"] == data["scorer_stack"],
              "mixed scorer paths or stacks")
        elapsed += secondary["gpu_seconds"]
    else:
        extra_logps = []
    fields(summary["credit"], gpu_seconds=elapsed, reader_score="s_sync", answerer_score="s_sync",''')
        s = replace_once(s, '    edits = iter(scores["edits"])', '''    check(arm == "F-RP", "wrong repair arm")
    counts = dict(edits=0, cascades=0, candidates=0, lost_trigger=0, repaired_edits=0, insertions=0,
                  diagnostic_boards=0, changed_scores=0, changed_gt_1em6=0, changed_gt_1em3=0)
    substitutions = []
    edits = iter(scores["edits"])''')
        s = replace_once(s, '''                survivors, shared = edit(board, writes, i, arm == "S")
                values = probability(survivors)
                fields(next(edits), episode=ep, wave=report["wave"], reader=report["reader"],
                       scores=values, shared_children=shared)
                removals[ep, report["wave"], report["reader"]] = values[1]''',
                         '''                survivors, shared = edit(board, writes, i, True)
                values = probability(survivors)
                repaired, trace = verify_repair(row, q, report, survivors, counts)
                record = next(edits)
                key = ep, report["wave"], report["reader"]
                fields(record, episode=ep, wave=report["wave"], reader=report["reader"],
                       shared_children=shared, repair=trace)
                if trace["inserted"]:
                    fields(record, baseline_scores=values)
                    substitutions.append((key, q, groups, repaired, values, record))
                else:
                    fields(record, baseline_scores=None, scores=values, delta_sync=0.)
                    removals[key] = values[1]''')
        s = replace_once(s, '    check(index == len(logps) and next(edits, None) is None, "unexpected score query")',
                         '''    check(index == len(logps) and next(edits, None) is None, "unexpected S score query")
    total = index + len(extra_logps)
    check(len(substitutions) == len(extra_logps) and bool(substitutions) == (secondary is not None),
          "repair stream coverage mismatch")
    # Rebind the likelihood source only after the entire S inventory was replayed.
    data, logps, index = secondary, extra_logps, 0
    for key, q, groups, repaired, baseline, record in substitutions:
        values = probability(repaired)
        fields(record, scores=values, delta_sync=values[1]-baseline[1])
        removals[key] = values[1]
        diff = abs(values[1] - baseline[1])
        counts["diagnostic_boards"] += 1
        counts["changed_scores"] += int(diff != 0)
        counts["changed_gt_1em6"] += int(diff > 1e-6)
        counts["changed_gt_1em3"] += int(diff > 1e-3)
    check(index == len(extra_logps), "unconsumed repair queries")''')
        s = replace_once(s, '    return expected, {"boards": index, "edits": len(removals), "path": paths[0]}',
                         '''    check(scores["repair_counts"] == summary["credit"]["repair_counts"] == counts,
          "substitution count mismatch")
    return expected, {"boards": total, "edits": len(removals), "path": paths[0], "repair_counts": counts}''')
        s = replace_once(s, '"first update across matched seeds"', '"per-edit substitutions and board digests"')
        for old,new in [('out["complete_runs"] == 18','out["complete_runs"] == 3'),
                        ('(144, 1152, 9216, 45)','(24, 192, 1536, 0)'),
                        ('expected_runs=18','expected_runs=3'),('report["complete_runs"] < 18','report["complete_runs"] < 3')]:
            s = replace_once(s, old, new)
    elif name == BLIND:
        s = replace_once(s, '("S","F-CS","F-GS","BL-SHARP","BL-CCPO","BL-LEAD-8")','("F-RP",)')
        s = replace_once(s, 'ALL = TRAINED | set(MODES) | {"base"}','ALL = TRAINED')
    elif name == REPLAY:
        s = replace_once(s, 'ALL = set(TRAINED) | set(SINGLE) | {"base"}','ALL = set(TRAINED)')
        s = replace_once(s, 'expected 28 held runs','expected three F-RP held runs')
    compile(s, name, "exec")
    return s.encode("utf-8")


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def install(root, apply):
    require(root == HERE.parent and root.name == "qa" and HERE.name == "repair",
            "only install in an isolated qa directory containing repair/")
    receipt = HERE / "manifest.json"
    module = HERE / "substitute.py"
    paths = {k:root/k for k in [*ORIGINAL, ADD]}
    for path in [*paths.values(), receipt, module]:
        require(path.resolve() == path and not path.is_symlink(), "symlink in source path: "+str(path))
    patch_sha = digest(Path(__file__).read_bytes())
    if receipt.exists():
        doc = json.loads(receipt.read_bytes())
        require(doc["original"] == ORIGINAL and doc["runs"] == RUNS, "unexpected patch manifest")
        require(doc["patch_sha256"] == patch_sha and doc["installed"][ADD] == digest(module.read_bytes()),
                "patch script or module changed")
        require(doc["installed"] == {k:digest(p.read_bytes()) for k,p in paths.items()}, "installed file changed")
        print("F-RP source hashes verified.")
        return
    require(apply, "not installed. Use --apply once on a fresh copy.")
    for folder in ("results/clean_train","adapters/clean_train","results/eval","results/exports"):
        p = root/folder
        require(p.resolve() == p and (not p.exists() or not any(p.iterdir())), "occupied or shared: "+folder)
    for file in ("results/blind_receipt.json","results/verify.json","results/observations.json",
                 "results/verify_training.json","queue/study.running",ADD):
        require(not (root/file).exists(), "original experiment state: "+file)
    prepared = {k:adapt(k,paths[k].read_bytes()) for k in ORIGINAL}
    prepared[ADD] = module.read_bytes()
    compile(prepared[ADD], ADD, "exec")
    doc = {"original": ORIGINAL, "installed": {k:digest(v) for k,v in prepared.items()},
           "runs": RUNS, "patch_sha256": patch_sha, "answerer": "unchanged", "updates": 8,
           "reader_weight": "s_sync(factual) - s_sync(repaired cone deletion) for accepted cards, else zero",
           "steps_per_update": 8, "eval_items_per_seed": 300}
    for k,p in paths.items():
        if doc["installed"][k] != ORIGINAL.get(k):
            atomic_write(p,prepared[k])
    atomic_write(receipt,(json.dumps(doc,sort_keys=True,indent=2)+"\n").encode())
    install(root,False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="apply once on an isolated copy")
    args = parser.parse_args()
    install(Path.cwd().resolve(),args.apply)
