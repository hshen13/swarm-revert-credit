"""CPU audit of one accepted MuSiQue training run. No generation or new teacher scores.

From fit50/musique use CUDA_VISIBLE_DEVICES='' python -B "$J/audit62/credit_signal.py" R0-s1
"""
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
J = HERE.parents[1]
W = Path("/dev/shm/arr_swarm_extend46/fit50/musique")
PINS = {
    "audit61/groups8.py": "c901bbb69220b8b72ae39469b8e035e22902e2ace73e915ed043661b4937afaa",
    "audit50/shadow.py": "29740bfe508206f6cbd32b43aa0239062ffb6ae229b0efe743a51dcf403fbcc5",
    "audit51/decompose.py": "dfdc6dd48d369fa3cc7c1b8a8e8a5c40f324b7f8f248e4decd6b1fa8d6f1fe55",
    "audit61/rescue.py": "cc8ea66907c7b8aa4a1f8d578124ea42c9b7746fdd1fc65ac8f055022e5324d0",
}
MODES = ("F-CS", "S", "R0", "RD")
PARTITION = ("no_cascade", "cascade_no_rescue", "partial_rescue", "full_rescue")
CONTRASTS = ("S_vs_FCS", "RD_vs_R0", "interaction", "R0_vs_FCS", "RD_vs_S")


def setup():
    assert Path.cwd() == W and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    for name, pin in PINS.items():
        path = J/name
        assert path.resolve() == path and sha256(path.read_bytes()).hexdigest() == pin
    spec = importlib.util.spec_from_file_location("groups8", J/"audit61/groups8.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert g.J == J and g.W == W
    return g


def location(card):
    return card["wave"], card["reader"]


def matches(parent, child, links):
    return (parent["wave"] + 1 == child["wave"] and parent["reader"] != child["reader"]
            and parent["value"] in links[location(child)])


def rescue_counts(board, root, links, hard, repaired, trace):
    """Count original descendants by source position, ignoring inserted posts as outcomes."""
    original = {location(c) for c in board}
    assert len(original) == len(board)
    new = [c for c in repaired if location(c) not in original]
    assert [list(location(c)) for c in new] == trace["inserted"]
    assert [c for c in repaired if location(c) in original] == [
        c for i, c in enumerate(board) if i not in trace["removed"]]
    lost = [c for c in board if c != root and c not in hard]
    assert len(lost) == len(board)-1-len(hard)
    counts = Counter(roots=1, hard_cascades=int(bool(lost)), hard_lost=len(lost),
                     inserted=len(new), roots_with_insertion=int(bool(new)), joint=int(bool(lost and new)),
                     deep=int(any(c["wave"] > root["wave"]+1 for c in lost)),
                     descendants_with_insertion=len(lost) if new else 0)
    for c in lost:
        parents = [p for p in repaired if matches(p, c, links)]
        assert bool(parents) == (c in repaired)
        if not parents:
            continue
        support = [p for p in parents if p in new]
        assert support or any(p in lost for p in parents)
        counts.update(saved_original_descendants=1, saved_direct=int(bool(support)),
                      saved_indirect=int(not support),
                      saved_with_root_value=int(any(p["value"] == root["value"] for p in support)),
                      saved_via_third_reader=int(any(p["reader"] != root["reader"] for p in support)),
                      saved_beyond_next=int(c["wave"] > root["wave"]+1))
    saved = counts["saved_original_descendants"]
    assert saved == len(lost) + 1 - len(trace["removed"])
    counts.update(roots_with_rescue=int(saved > 0), fully_restored_roots=int(0 < saved == len(lost)))
    return counts


def measure(v, prompts, tasks, arm, rows, scores, observed):
    d = scores["scoring"]
    idx, flat = d["union_index"], d["union_calls"]
    n, pending = 0, len(idx["D"])
    for j, row in enumerate(rows):
        problem, ep = row["problem"], row["episode"]
        q, gold = tasks[problem]
        aliases = [set(map(v.norm, group)) for group in prompts.aliases(gold)]

        def evaluate(cards, indices):
            visible = {v.norm(c["value"]) for c in cards}
            mask = tuple(bool(a & visible) for a in aliases)
            values = [math.exp(math.fsum(flat[t]["tokens"])) for t in indices]
            return mask, sum(x for x, ok in zip(values, mask, strict=True) if ok)

        board = row["waves"][-1]["board"]
        links = {(w["wave"], a["reader"]): a["triggers"] for w in row["waves"] for a in w["readers"]}
        assert idx["G"][j] == idx["D"][n] == idx["H"][n] == idx["P"][n]
        _, factual = evaluate(board, idx["G"][j])
        assert scores["factual"][ep][1] == factual
        n += 1
        for i, root in enumerate(board):
            direct = board[:i]+board[i+1:]
            hard, _ = v.edit(board, links, i, True)
            repair, t0 = v.replay46(row, q, i, False)
            rd, td = v.replay46(row, q, i, True)
            rc = rescue_counts(board, root, links, hard, rd, td)
            lost, saved = rc["hard_lost"], rc["saved_original_descendants"]
            extra = rd != repair
            assert extra == (lost > saved) == (len(td["removed"]) > 1)
            assert t0["removed"] == [i] and i in td["removed"]
            if not lost:
                assert direct == hard and idx["D"][n] == idx["H"][n]
            indices = [idx["D"][n], idx["H"][n], idx["P"][n], idx["P"][pending if extra else n]]
            masks, values = zip(*(evaluate(cards, keys) for cards, keys in
                                  zip((direct, hard, repair, rd), indices, strict=True)))
            pending += int(extra)
            n += 1
            a, b, u, z = credits = tuple(factual - x for x in values)
            assert observed[ep, f"wave:{root['wave']}:reader:{root['reader']}"] == credits[MODES.index(arm)]
            if saved == lost:
                assert rd == repair and td == t0 and indices[2] == indices[3]
                assert masks[2] == masks[3] and values[2] == values[3] and z == u
            kind = (PARTITION[0] if not lost else PARTITION[1] if not saved else
                    PARTITION[2] if saved < lost else PARTITION[3])
            term = (z-u)-(b-a)
            gate_change = masks[0] != masks[2] or masks[1] != masks[3]
            all_off = not any(map(any, masks))
            if all_off:
                assert a == b == u == z == factual
            joint = bool(lost and (direct != repair or hard != rd))
            assert joint or term == 0
            asym = td["inserted"] != t0["inserted"]
            dc = Counter(roots=1, hard_cascades=int(lost > 0), repaired_cascades=int(extra),
                         inserted=len(td["inserted"]), roots_with_insertion=int(bool(td["inserted"])),
                         roots_with_rescue=int(saved > 0), saved_original_descendants=saved,
                         joint=int(joint), joint_gate_change=int(joint and gate_change),
                         joint_saved=int(joint and saved > 0), joint_insertion_asymmetry=int(joint and asym),
                         any_gate_change=int(gate_change), direct_score_changed=int(a != u),
                         recursive_score_changed=int(b != z), hard_sign_flips=int(a*b < 0),
                         repaired_sign_flips=int(u*z < 0))
            if term:
                dc.update(binary=0, nonbinary=1, saved=int(saved > 0), gate_changed=int(gate_change),
                          gate_unchanged=int(not gate_change), insertions_differ=int(asym),
                          positive=int(term > 0), negative=int(term < 0))
            metrics = dict(roots=1, hard_lost=lost, saved_original_descendants=saved,
                           saved_direct=rc["saved_direct"], saved_indirect=rc["saved_indirect"],
                           deep=rc["deep"], with_indirect=int(rc["saved_indirect"] > 0),
                           all_gates_off=int(all_off), any_gate_change=int(len(set(masks)) > 1),
                           readmission_gate_change=int(gate_change),
                           hard_sign_flips=int(a*b < 0), repaired_sign_flips=int(u*z < 0),
                           interaction_positive=int(term > 0), interaction_negative=int(term < 0),
                           rd_equals_r0=int(z == u), rd_board_equals_r0=int(rd == repair),
                           observed_nonzero=int(credits[MODES.index(arm)] != 0))
            for label, value in zip(("card", "hard", "r0", "rd"), credits, strict=True):
                metrics[label+"_nonzero"] = int(value != 0)
            deltas = dict(zip(CONTRASTS, (b-a, z-u, term, u-a, z-b), strict=True))
            for label, delta in deltas.items():
                metrics[label+"_changed"] = int(delta != 0)
                metrics[label+"_gt_1em3"] = int(abs(delta) > .001)
            yield problem, ep, kind, rc, dc, metrics, deltas
    assert n == len(idx["D"]) == len(idx["H"]) and pending == len(idx["P"]) and len(rows) == len(idx["G"])


def contrast(events, key):
    changed = [(e[-1][key], e[0], e[1]) for e in events if e[-1][key]]
    return dict(changed=len(changed), affected_questions=len({x[1] for x in changed}),
                affected_rollouts=len({x[2] for x in changed}),
                gt_1em3=sum(abs(x[0]) > .001 for x in changed),
                sum_abs=math.fsum(abs(x[0]) for x in changed), sum_signed=math.fsum(x[0] for x in changed))


def summarize(events, keys):
    counts = Counter(dict.fromkeys(keys, 0))
    questions = defaultdict(set)
    for problem, _, _, _, _, metrics, _ in events:
        counts.update(metrics)
        for k, n in metrics.items():
            if n:
                questions[k].add(problem)
    return dict(counts=dict(counts), questions={k:len(questions[k]) for k in counts},
                contrasts={k:contrast(events, k) for k in CONTRASTS})


def audit(head):
    assert head in {f"{a}-s{s}" for a in MODES for s in range(1, 6)}
    arm, seed = head.split("-s")
    seed = int(seed)
    dest = HERE.parent/f"signal-musique-{head}.json"
    assert not dest.exists()
    g = setup()
    proof, receipt, updates = g.prove(arm, seed)
    v, tasks, fixed = g.validate_runtime()
    assert not v.BINARY46
    home = W/"results/clean_train"/head

    def pin(f):
        return proof["files"][f.relative_to(W).as_posix()]

    def read(f):
        return g.read(f, pin(f))

    cfg = read(home/"config.json")
    assert cfg == dict(fixed, arm=arm, seed_index=seed, seed_offset=(seed-1)*1000)

    def archive(name):
        path = J/name
        h = g.sha(path)
        return g.read(path, h), h

    decomp, dh = archive(f"audit51/decomp-musique-{head}.json")
    rescue, rh = archive(f"audit61/rescue-musique-{head}.json")
    assert decomp["script"] == PINS["audit51/decompose.py"] and decomp["dataset"] == "musique"
    assert rescue["script"] == PINS["audit61/rescue.py"] and rescue["partial"] is False
    assert rescue["inputs"] == g.sha(W/"plan/clean/train.inputs.jsonl") and rescue["runtime"] == g.RUNTIME
    assert decomp["head"] == rescue["head"] == head and decomp["receipt"] == rescue["proof"] == receipt
    assert len(decomp["steps"]) == len(rescue["steps"]) == len(updates) == 8
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    model_dir = Path(snapshot(v.BASE))
    assert model_dir.name == v.REV
    prompts = v.PromptCheck(AutoTokenizer.from_pretrained(model_dir, local_files_only=True))
    events, steps = [], []
    combined_d, combined_r = Counter(), Counter()
    distinct = defaultdict(set)
    previous = None
    for i, result in enumerate(updates, 1):
        folder = home/f"update_{i}"
        info = read(folder/"summary.json")
        sig = pin(folder/"summary.json")
        assert result["step"] == info["step"] == i and result["summary_sha256"] == sig
        assert (info["arm"], info["seed_index"], info["config_digest"]) == (arm, seed, v.digest(cfg))
        assert info["before"]["weights"] == proof["initial"] if i == 1 else info["before"] == previous
        previous = info["after"]
        assert all(pin(folder/k) == h for k,h in info["files"].items())
        shadow, sh = archive(f"audit50/shadow-musique-{head}-{i}.json")
        ds, rs = decomp["steps"][i-1], rescue["steps"][i-1]
        assert shadow["head"] == head and shadow["dataset"] == "musique" and shadow["training_only"] is True
        assert shadow["script"] == PINS["audit50/shadow.py"] and shadow["runtime"] == g.RUNTIME
        assert shadow["step"] == ds["step"] == i and shadow["source"] == rs["summary"] == sig
        assert ds["shadow"] == rs["shadow"] == sh
        rows = read(folder/"rollout.json")["rows"]
        scores = read(folder/"scores.json")
        outputs = read(folder/"advantages.json")["outputs"]
        questions = list(tasks)[16*(i-1):16*i]
        assert info["questions"] == questions and len(rows) == result["rollouts"] == info["rollouts"] == 64
        calls, observed = g.index_actions(rows, outputs, seed, i, questions)
        expected, credit = v.board_credit(arm, rows, tasks, scores, info, prompts)
        assert credit == result["credit"] and credit["path"] == "trainer_union50"
        assert expected == observed and len(calls) == result["calls"]
        table = scores["scoring"]
        assert table["union_sha256"] == shadow["union_sha256"] and len(table["union_calls"]) == shadow["physical"]
        if i == 1:
            assert proof["union_sha256"] == table["union_sha256"]
        batch = list(measure(v, prompts, tasks, arm, rows, scores, observed))
        dcounts, rcounts = Counter(), Counter()
        for problem, _, _, rc, dc, _, _ in batch:
            dcounts.update(dc)
            rcounts.update(rc)
            for k, n in rc.items():
                if n:
                    distinct[k].add(problem)
        assert dict(dcounts) == ds["counts"] and dict(+rcounts) == rs["counts"]
        assert all(dcounts[k] == n for k,n in shadow["counts"].items())
        assert shadow["contrasts"] == {k:contrast(batch,k) for k in CONTRASTS[:3]}
        combined_d.update(dcounts)
        combined_r.update(rcounts)
        events.extend(batch)
        steps.append(dict(step=i, summary=sig, shadow=sh, union_sha256=table["union_sha256"],
                          strata=dict(Counter(e[2] for e in batch))))
    assert proof["after"] == previous["weights"] and proof["checkpoint"] == info["checkpoint"]
    assert dict(combined_d) == decomp["totals"] and dict(+combined_r) == rescue["totals"]
    assert {k:len(q) for k,q in distinct.items()} == rescue["questions"]
    groups = {k:[e for e in events if e[2] == k] for k in PARTITION}
    groups.update(all=events, cascade=[e for e in events if e[3]["hard_lost"]],
                  any_rescue=[e for e in events if e[3]["saved_original_descendants"]],
                  deep=[e for e in events if e[3]["deep"]],
                  indirect_rescue=[e for e in events if e[3]["saved_indirect"]])
    strata = {k:summarize(batch, events[0][-2]) for k,batch in groups.items()}
    assert sum(len(groups[k]) for k in PARTITION) == len(events) == combined_r["roots"]
    assert len(groups["full_rescue"]) == combined_r["fully_restored_roots"]
    full = strata["full_rescue"]["counts"]
    assert full["rd_equals_r0"] == full["rd_board_equals_r0"] == full["roots"]
    assert not full["RD_vs_R0_changed"] and not full["repaired_sign_flips"]
    out = dict(dataset="musique", head=head, training_only=True, updates=8, rollouts=512, questions=128,
               script=g.sha(HERE), runtime=g.RUNTIME, receipt=receipt, report=proof["report"],
               decomp=dh, rescue=rh, dependencies=PINS, steps=steps, strata=strata,
               partition=PARTITION,
               definitions=dict(
                   scope="Static contrasts of raw reader credit on this run's accepted training proposals. "
                         "Only the selected arm supplied optimizer inputs. No regenerated responses.",
                   unit="One root deletion. Descendants count original posts per root. Questions are distinct per metric.",
                   deep="At least one hard-lost original descendant more than one wave after the root.",
                   indirect_rescue="At least one restored original with no newly inserted immediate supporting parent.",
                   overlap="Only partition strata are disjoint. Deep and indirect_rescue are overlapping subsets.",
                   credit="Factual gated probability minus edited gated probability. X_vs_Y subtracts Y from X.",
                   interaction="(RD minus R0) minus (S minus F-CS). gt_1em3 is strict absolute difference above 0.001.",
                   sign="Strictly opposite nonzero credit signs within each recursion comparison.",
                   gate="Per-alias eligibility on the four edited boards. All gates off can leave equal nonzero credits.",
                   full_rescue="Every hard-lost original restored. RD and R0 share the same board and teacher input."))
    raw = (json.dumps(out, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()
    with dest.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(dest.name, sha256(raw).hexdigest(), {k:len(batch) for k,batch in groups.items()})


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run with assertions and exactly one accepted arm-seed")
    audit(sys.argv[1])
