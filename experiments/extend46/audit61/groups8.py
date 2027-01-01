"""CPU audit of eight accepted fit50 MuSiQue training runs for one seed.

From fit50/musique run CUDA_VISIBLE_DEVICES='' python -B /path/to/groups8.py musique 1
Repeat for seeds 2 through 5. No calls to a model, test inputs or new labels.
The receipt-bound scores are the source of probabilities. This rechecks assignment,
not the teacher forward pass. Only the first update has common sampled actions.
"""
from collections import Counter
from hashlib import blake2s, sha256
from pathlib import Path
import importlib.util
import json
import math
import os
import re
import string
import sys


D = Path(__file__).resolve().parent
J = D.parent
W = Path("/dev/shm/arr_swarm_extend46/fit50/musique")
ARMS = ("F-CS", "S", "R0", "RD", "F-GS", "F-GP", "MATCH", "SHUFFLE")
BASE_SEED = 20261126
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
RUNTIME = "8aeb0c72662d7469719f74cba9d6f97c7c480b2d30b311ddf11e7673279667f9"
INITIAL = "58ed8e16479d5d12d52edeeca9f7e7b882a6ae50a2b19d9b18e96ad8590d8c71"
GROUPS = J / "audit54/groups.py"
COST = J / "audit50/cost.py"
VER = W / "train/verify_train.py"


def sha(path):
    h = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(x):
    return sha256(canonical(x)).hexdigest()


def unique(pairs):
    result = dict(pairs)
    assert len(result) == len(pairs)
    return result


def read(path, pin=None):
    assert path.resolve() == path
    raw = path.read_bytes()
    assert pin is None or sha256(raw).hexdigest() == pin
    return json.loads(raw, object_pairs_hook=unique)


def load(path, pin):
    assert path.resolve() == path and sha(path) == pin
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def norm(value):
    words = value.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", words).split())


def expected_seed(ep, action, seed):
    assert type(seed) is int and 1 <= seed <= 5
    raw = blake2s(canonical([BASE_SEED, ep, action]), digest_size=8).digest()
    return (int.from_bytes(raw, "big") >> 1) + (seed - 1) * 1000


def permute(ep, seeds, raw):
    """Destination receives its successor's raw S credit in digest order."""
    n = len(seeds)
    assert len(raw) == n
    tags = [digest(["shuffle46", ep, s, j]) for j, s in enumerate(seeds)]
    assert len(set(tags)) == n
    ring = sorted(range(n), key=tags.__getitem__)
    source = dict(zip(ring, ring[1:] + ring[:1], strict=True))
    assert set(source.values()) == set(range(n))
    assert n < 2 or all(i != j for i, j in source.items())
    return [raw[source[i]] for i in range(n)]


def index_actions(rows, outputs, seed, step, questions):
    """Validate role, ordering, replicate and independently derived per-action seed."""
    by_key = {(m["episode"], m["action"]): m for m in outputs}
    assert len(by_key) == len(outputs)
    calls, observed = {}, {}
    distinct = set()
    for r, (p, j) in zip(rows, ((p, j) for p in questions for j in range(4)), strict=True):
        ep = f"I8:C:train:{step}:16:{p}:{j}"
        assert (r["problem"], r["episode"], r["replicate"]) == (p, ep, j)
        assert r["cell"] == f"C:train:{step}" and r["share_count"] == r["width"] == 16
        for w, wave in enumerate(r["waves"], 1):
            assert wave["wave"] == w
            batch = [(a["reader"], a["call"]) for a in wave["readers"]]
            batch += [(None, c) for c in wave.get("answerer_samples", ())]
            for reader, call in batch:
                role = "answerer" if reader is None else f"reader:{reader}"
                action = f"wave:{w}:{role}"
                key = (ep, action)
                m = by_key.pop(key)
                target = expected_seed(ep, action, seed)
                assert call["action"] == action and call["cap"] == (32 if reader is None else 64)
                assert type(call["seed"]) is type(m["seed"]) is int and call["seed"] == m["seed"] == target
                assert call["temperature"] == 0.7 and call["thinking"] is False
                assert (m["problem"], m["reader"], m["text"]) == (p, reader, call["text"])
                assert m["factual"] is True and math.isfinite(m["advantage"])
                if reader is not None:
                    assert type(reader) is int and 0 <= reader < 16 and m["wave"] == w
                assert key not in calls and (action, target) not in distinct
                distinct.add((action, target))
                calls[key] = (p, call)
                observed[key] = m["advantage"]
    assert not by_key
    return calls, observed


def check_credits(arm, rows, tasks, scores, observed):
    """No call to the trainer's shuffle, group advantage, or assignment routines."""
    assert scores["arm"] == arm and scores["binary_policy"] is False
    assert arm in ARMS
    edits = iter(scores["edits"])
    tally = Counter()
    original_s = {}
    remaining = observed.copy()
    for r in rows:
        p, ep = r["problem"], r["episode"]
        gold = set(map(norm, tasks[p][1]))
        level = scores["factual"][ep][1]
        board = r["waves"][-1]["board"]
        values = {norm(c["value"]) for c in board}
        assert math.isfinite(level) and (level == 0 or values & gold)
        em = r["answer"] is not None and norm(r["answer"]) in gold
        assert bool(r["em"]) == em
        target = float(em and norm(r["answer"]) in values)
        answers = [c for w in r["waves"] for c in w.get("answerer_samples", ())]
        assert 1 <= len(answers) <= 3
        for i, call in enumerate(answers):
            advantage = remaining.pop((ep, call["action"]))
            assert advantage == (target - level if i + 1 == len(answers) else 0.)
        tally.update(rollouts=1, credited=int(target), correct=int(em), answerers=len(answers))
        posted = []
        for wave in r["waves"]:
            for a in wave["readers"]:
                key = (ep, a["call"]["action"])
                val = remaining.pop(key)
                if a["posted"]:
                    posted.append((wave["wave"], a, key, val))
                elif arm != "F-GS":
                    assert val == 0.
        raw, hits, seen, seeds = [], [], [], []
        for c, (wave, a, key, val) in zip(board, posted, strict=True):
            slot = (ep, wave, a["reader"])
            assert (c["wave"], c["reader"], c["value"]) == (wave, a["reader"], a["card"]["value"])
            hits.append(float(norm(c["value"]) in gold))
            seen.append(val)
            seeds.append(a["call"]["seed"])
            if arm in ("F-GS", "F-GP"):
                continue  # groups.analyze checks all group weights, including unposted readers.
            edit = next(edits)
            assert (edit["episode"], edit["wave"], edit["reader"]) == slot
            counterfactual = edit["scores"]
            if arm == "RD" and edit["correction"] is not None:
                counterfactual = edit["correction"]
            v = level - counterfactual[1]
            assert math.isfinite(v)
            raw.append(v)
            if arm in ("S", "MATCH", "SHUFFLE"):
                original_s[key] = v
        n = len(board)
        tally.update(posts=n, empty=int(not n))
        if arm == "MATCH":
            assert seen == hits and Counter(seen) == Counter(hits)
            tally.update(matching_posts=int(sum(hits)), matching_rollouts=int(any(hits)))
        elif arm == "SHUFFLE":
            assert seen == permute(ep, seeds, raw)
            assert Counter(seen) == Counter(raw)
            changes = sum(a != b for a, b in zip(seen, raw, strict=True))
            tally.update(multisets_checked=1, singleton_rollouts=int(n == 1),
                         permutable_rollouts=int(n > 1), shuffled_post_count=n if n > 1 else 0,
                         changed_assignments=changes, changed_rollouts=int(changes > 0),
                         unchanged_despite_move=n - changes if n > 1 else 0)
        elif arm not in ("F-GS", "F-GP"):
            assert seen == raw
    assert not remaining and next(edits, None) is None
    return tally, original_s


def validate_runtime():
    manifest = W / "runtime.sha256"
    assert manifest.resolve() == manifest and sha(manifest) == RUNTIME
    paths = {}
    for line in manifest.read_text().splitlines():
        pin, name = line.split("  ", 1)
        f = W / name
        assert f.resolve() == f and W in f.parents and f not in paths and sha(f) == pin
        paths[f] = pin
    v = load(VER, paths[VER])
    assert set(v.ARMS) == set(ARMS) and v.BINARY46 is False
    assert (v.BASE, v.REV, v.SEED) == ("qwen35_9b", REV, BASE_SEED)
    tasks, fixed = v.sources()
    assert len(tasks) == 128 and (fixed["reader_cap"], fixed["answerer_cap"]) == (64, 32)
    return v, tasks, fixed


def prove(arm, seed):
    run = f"{arm}-s{seed}"
    path = J / f"fit50/verified/musique/{run}.json"
    pin = sha(path)
    r = read(path, pin)
    assert (r["dataset"], r["run"], r["backend"]) == ("musique", run, "trainer_union50")
    assert not r["review"] and r["runtime"] == RUNTIME and r["caps"] == [64, 32]
    assert r["initial"] == INITIAL and r["rollouts"] == 512 and r["optimizer_steps"] == 64
    assert all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("dev", "report", "after", "union_sha256"))
    report = read(W / "checks" / f"{run}.json", r["report"])
    assert report["status"] in ("incomplete", "pass") and not report["errors"] and not report["review"]
    assert report["expected_runs"] == 40 and report["retokenized_factual_prompts"] > 0
    assert report["verifier_sha256"] == sha(VER)
    result = report["runs"][run]
    assert result["status"] == "complete" and len(result["updates"]) == 8
    for name, h in r["files"].items():
        f = W / name
        assert f.resolve() == f and any(W / b / "clean_train" / run in f.parents for b in ("results", "adapters"))
        assert sha(f) == h
    return r, pin, result["updates"]


def zero_steps(summary, rows, factual, update):
    zeros = []
    for i, opt in enumerate(summary["optimizer_steps"]):
        if opt["gradient_norm"] != 0:
            continue
        batch = [r for r in rows if r["problem"] in opt["tasks"]]
        assert len(batch) == 16
        if not opt["actions"]:
            assert opt["loss"] == opt["prompt_tokens"] == opt["completion_tokens"] == 0
        readers = [a for r in batch for w in r["waves"] for a in w["readers"]]
        zeros.append(dict(update=update, epoch=opt["epoch"], batch=i % 4 + 1, actions=opt["actions"],
                          samples=len(batch), zero_factual=sum(factual[r["episode"]][1] == 0 for r in batch),
                          em_count=sum(int(r["em"]) for r in batch), binary_rollouts=0, proposed=len(readers),
                          posts=sum(len(r["waves"][-1]["board"]) for r in batch),
                          cut=sum(m["call"]["finish"] == "length" for m in readers)))
    return zeros


def audit(seed):
    assert Path.cwd().resolve() == W and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert type(seed) is int and 1 <= seed <= 5
    groups = load(GROUPS, "949ccc369e437dc6c9b7d3a48fbc44c94de2b8a342ca7446eb262f5b7df227a8")
    cost = load(COST, "87c3e70b545a095a52c560276076cab67e649d150974aab5d9bfa38d76143f96")
    assert groups.ARMS == ARMS[:6]
    proofs = {a: prove(a, seed) for a in ARMS}
    assert len({(p["union_sha256"], p["dev"]) for p, _, _ in proofs.values()}) == 1
    v, tasks, fixed = validate_runtime()
    out = dict(scope="Retrospective training audit only. No held-out metrics or new model responses.",
               comparison="Identical configuration except arm, within one seed. Common trajectories only at update one.",
               shuffle="Within each trajectory, only posted actions move. Equal values may conceal a permutation.",
               probability_source="Accepted teacher scores with verified union projections. No new forward pass.",
               dataset="musique", seed=seed, seed_offset=(seed - 1) * 1000, caps=[64, 32], binary_policy=False,
               base="qwen35_9b", revision=REV, backend="trainer_union50", base_seed=BASE_SEED,
               script=sha(Path(__file__)), verifier=sha(VER), cost=sha(COST), groups=sha(GROUPS),
               runtime=RUNTIME, initial=INITIAL, dev=proofs["S"][0]["dev"], fixed_config=digest(fixed),
               policy_step=sha(W / "code/swarm/ours_a19_train.py"), arms={})
    first, controls, base_s = None, {}, None
    for arm in ARMS:
        proof, receipt, verified = proofs[arm]
        home = W / "results/clean_train" / proof["run"]
        def pin(path):
            return proof["files"][path.relative_to(W).as_posix()]
        cfg = read(home / "config.json", pin(home / "config.json"))
        assert cfg == dict(fixed, arm=arm, seed_index=seed, seed_offset=out["seed_offset"])
        charges, totals, credits = Counter(), Counter(), Counter()
        steps, zeros, previous = [], [], None
        for i, result in enumerate(verified, 1):
            work = home / f"update_{i}"
            summary_pin = pin(work / "summary.json")
            assert result["step"] == i and result["summary_sha256"] == summary_pin
            assert result["credit"]["path"] == out["backend"]
            summary = read(work / "summary.json", summary_pin)
            for f, h in summary["files"].items():
                assert pin(work / f) == h
            if i == 1:
                assert summary["before"]["weights"] == INITIAL
            else:
                assert summary["before"] == previous
            previous = summary["after"]
            rule = summary["credit"]
            assert rule["reader_score"] == ("match" if arm == "MATCH" else "s_sync")
            assert rule["answerer_score"] == "s_sync" and rule["reader_credit"] == arm
            questions = list(tasks)[16*(i-1):16*i]
            assert summary["questions"] == questions
            charge, union = cost.inspect_update(work, cfg, summary_pin)
            rollout = read(work / "rollout.json", pin(work / "rollout.json"))
            stack = rollout["inference_stack"]
            assert stack["model_revision"] == stack["tokenizer_revision"] == REV
            assert stack["seed"] == BASE_SEED and rollout["seed_offset"] == out["seed_offset"]
            rows = rollout["rows"]
            outputs = read(work / "advantages.json", pin(work / "advantages.json"))["outputs"]
            scores = read(work / "scores.json", pin(work / "scores.json"))
            assert digest(stack) == result["stack_sha256"] == out.setdefault("policy_stack", digest(stack))
            teacher = digest(scores["scoring"]["scorer_stack"])
            assert teacher == out.setdefault("scorer_stack", teacher)
            calls, weights = index_actions(rows, outputs, seed, i, questions)
            stats, raw_s = check_credits(arm, rows, tasks, scores, weights)
            stats["action_seeds_checked"] = len(calls)
            counts, ctx = groups.analyze(rows, outputs, scores, arm, v, set())
            assert stats["posts"] == counts["posted"] == charge["posts"]
            assert len(calls) == len(ctx) == charge["policy_calls"]
            diag = result["credit"]["diagnostics"]
            assert diag["binary_questions"] == 0 and diag["posted"] == stats["posts"]
            for key in ("matching_posts", "shuffled_post_count", "singleton_rollouts", "changed_assignments"):
                assert diag.get(key, 0) == stats[key]
            rechecked = v.optimizer(rows, outputs, weights.copy(), summary, questions, calls)
            assert all(result[k] == n for k, n in rechecked.items())
            zeros.extend(zero_steps(summary, rows, scores["factual"], i))
            if i == 1:
                assert union == proof["union_sha256"]
                aligned = digest([[{k: v0 for k, v0 in m.items() if k != "advantage"} for m in outputs],
                                  [r["waves"][-1]["board"] for r in rows], scores["factual"],
                                  [m["advantage"] for m in outputs if m["reader"] is None]])
                if first is None:
                    first = aligned
                assert first == aligned
                controls[arm] = ctx
                if arm == "S":
                    base_s = raw_s
                if arm in ("MATCH", "SHUFFLE"):
                    assert base_s == raw_s
            totals.update(counts)
            credits.update(stats)
            charges.update(charge)
            steps.append(dict(step=i, summary=summary_pin, counts=dict(counts), audit=dict(stats)))
        assert proof["after"] == previous["weights"] and proof["checkpoint"] == summary["checkpoint"]
        assert math.isclose(charges["elapsed_this_attempt"], proof["elapsed"], abs_tol=0.001)
        assert totals["questions"] == 128 and credits["rollouts"] == charges["policy_trajectories"] == 512
        assert charges["optimizer_steps"] == 64 and charges["zero_gradient_steps"] == len(zeros)
        if arm == "SHUFFLE":
            assert credits["multisets_checked"] == 512
            assert credits["singleton_rollouts"] + credits["shuffled_post_count"] == credits["posts"]
        out["arms"][arm] = dict(steps=steps, counts=dict(totals), cost=dict(charges), audit=dict(credits),
                                zero_gradient_steps=zeros, receipt=receipt, verification=proof["report"])
    pair = Counter()
    for key, (role, a) in controls["F-GS"].items():
        other, b = controls["F-GP"][key]
        assert role == other
        if role == "unposted":
            assert all(ctx[key][1] == 0 for k, ctx in controls.items() if k != "F-GS")
        else:
            assert a == b
        pair[role] += 1
        pair[role + "_changed"] += int(a != b)
    out.update(step_one=dict(group_all_vs_posted=dict(pair), same_sampled_actions=True,
                             same_answers_credit=True, same_boards=True, same_factual=True,
                             same_preassignment_S_credit_for_MATCH_and_SHUFFLE=True,
                             same_union=proofs["S"][0]["union_sha256"]),
               same_tasks_and_replicates=True, same_training_config_except_arm=True)
    return out


def main(ds, seed):
    if not __debug__ or ds != "musique" or seed not in ("1", "2", "3", "4", "5"):
        raise ValueError("Use standard Python with musique and seed 1-5")
    data = audit(int(seed))
    path = D / f"groups8-musique-s{seed}.json"
    payload = (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    assert not path.is_symlink()
    if path.exists():
        assert path.read_bytes() == payload
    else:
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    print(path.name, sha(path), "verified", len(data["arms"]), "training arms")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except Exception as error:
        # Avoid printing a problem ID, trace or generated text from a failed assertion.
        tb = error.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        raise SystemExit(f"Training audit failed ({type(error).__name__}, {Path(tb.tb_frame.f_code.co_filename).name} line {tb.tb_lineno})") from None
