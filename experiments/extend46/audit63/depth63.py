"""One versus all downstream waves, on fixed accepted MuSiQue training trajectories.

In the fit50/musique worker with the frozen PYTHONPATH and no CUDA, run
python -B "$J/audit63/depth63.py" R0-s1 RD-s1
Each named main arm needs its final receipt and accepted audit62 signal.
No generation, forward passes, new grades, or example-level outputs.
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
SIGNAL = "3949bbfcfc6f9853d14efa3961e2860ad2a19bddc156ec3c27e8f8407375952f"
ARMS = ("R0", "RD", "F-CS", "S")
DUPLICATES = ("duplicate_pair", "duplicate_value", "duplicate_reader_value")
STATES = ("none", "next_only", "deep")


def slot(card):
    return card["wave"], card["reader"]


def replay(v, row, q, i, repair, depth):
    """Depth limits erasure of original posts only. Candidates never get a trigger waiver."""
    assert depth in (0, 1, None)
    board = row["waves"][-1]["board"]
    root = slot(board[i])
    original = {slot(c):c for c in board}
    assert len(original) == len(board)
    hands = v.hands_for(q) if repair else None
    history, previous = [], []
    for layer in row["waves"]:
        wave, accepted = layer["wave"], []
        for proposal in layer["readers"]:
            reader = proposal["reader"]
            key = wave, reader
            assert proposal["posted"] == (key in original)
            if key == root:
                continue
            enabled = wave == 1 or any(c["reader"] != reader and c["value"] in proposal["triggers"]
                                       for c in previous)
            if key in original:
                erase = wave > root[0] and (depth is None or wave <= root[0] + depth)
                if enabled or not erase:
                    accepted.append(original[key])
            elif repair and key > root and proposal["check"] in DUPLICATES and enabled:
                status, card = v.card(proposal["call"]["text"], reader, hands[reader], q["evidence"],
                                      history, accepted)
                if status == "posted":
                    accepted.append(dict(card, wave=wave, share=reader))
        history.extend(accepted)
        previous = accepted
    return history


def structure(board, i, one, full):
    """Return original loss sets and counts. Newly admitted proposals are not originals."""
    w = board[i]["wave"]
    original = {slot(c) for c in board}
    direct = original - {slot(board[i])}
    def split(cards):
        keys = {slot(c) for c in cards}
        assert len(keys) == len(cards) and slot(board[i]) not in keys
        assert [c for c in cards if slot(c) in original] == [c for c in board if slot(c) in keys]
        return direct-keys, keys-original
    first, early_new = split(one)
    lost, final_new = split(full)
    assert first == {k for k in lost if k[0] == w+1}
    later = lost-first
    assert all(k[0] > w+1 for k in later) and (not later or first)
    assert [c for c in one if c["wave"] <= w+1] == [c for c in full if c["wave"] <= w+1]
    assert (one != full) == bool(later)
    state = "deep" if later else "next_only" if first else "none"
    return state, lost, dict(roots=1, no_loss=int(not lost), cascade=int(bool(lost)),
        next_only=int(state == "next_only"), deep=int(bool(later)),
        later_original_available=int(any(k[0] > w+1 for k in direct)),
        lost=len(lost), next_lost=len(first), later_lost=len(later),
        one_inserted=len(early_new), full_inserted=len(final_new),
        changed_insertions=int(early_new != final_new), board_changed=int(one != full))


def visible(board):
    # The answerer sees these three fields in board order. The verifier also checks token IDs.
    return tuple((c["key"], c["value"], c["sentence"]) for c in board)


class Catalog:
    """All measured edited and factual projections of one question in one policy update."""
    def __init__(self, v, prompts, q, gold, flat):
        self.v, self.prompts, self.q, self.flat = v, prompts, q, flat
        groups = prompts.aliases(gold)
        self.aliases = [set(map(v.norm, a)) for a in groups]
        self.suffixes = [prompts.tokenizer.encode("ANSWER: "+a[0], add_special_tokens=False) for a in groups]
        self.views, self.exact = {}, set()

    def add(self, board, keys):
        view = visible(board)
        indices = tuple(keys)
        assert indices and self.views.setdefault(view, indices) == indices
        self.exact.add(self.v.digest(board))

    def gate(self, board):
        have = {self.v.norm(c["value"]) for c in board}
        return tuple(bool(names & have) for names in self.aliases)

    def value(self, board, keys):
        return sum(math.exp(math.fsum(self.flat[k]["tokens"]))
                   for ok, k in zip(self.gate(board), keys, strict=True) if ok)

    def lookup(self, board):
        keys = self.views.get(visible(board))
        if keys is None:
            return "missing", None
        # Never use a partial match, a different suffix, or a different training update.
        prefix = self.prompts.encode(self.v.policy_text(self.q, board, final=True))
        for key, target in zip(keys, self.suffixes, strict=True):
            call = self.flat[key]
            signature = sha256(json.dumps([prefix, target], separators=(",", ":")).encode()).hexdigest()
            assert (call["inputs_sha256"], call["prompt_tokens"], call["completion_tokens"]) == (
                signature, len(prefix), len(target))
        source = "exact" if self.v.digest(board) in self.exact else "visible_only"
        return source, self.value(board, keys)


def compare(cat, factual, one, full, full_keys):
    source, s1 = cat.lookup(one)
    sf = cat.value(full, full_keys)
    a, b = cat.gate(one), cat.gate(full)
    assert cat.views[visible(full)] == tuple(full_keys)
    if one == full:
        assert source == "exact" and s1 == sf
    matched = source != "missing"
    metrics = dict(exact=int(source == "exact"), visible_only=int(source == "visible_only"),
                   missing=int(not matched), matched=int(matched), visible_changed=int(visible(one) != visible(full)),
                   gate_changed=int(a != b), one_gate_off=int(not any(a)), full_gate_off=int(not any(b)),
                   both_gates_off=int(not any(a) and not any(b)))
    # Zero counts below are indicators of identified events. Missing credits are never set to zero.
    for name in ("changed", "gt_1em3", "sign_flip", "positive", "negative", "exact_changed"):
        metrics[name] = 0
    if matched:
        c1, cf = factual-s1, factual-sf
        delta = cf-c1
        metrics.update(changed=int(delta != 0), gt_1em3=int(abs(delta) > .001),
                       sign_flip=int(c1 < 0 < cf or cf < 0 < c1),
                       positive=int(delta > 0), negative=int(delta < 0),
                       exact_changed=int(source == "exact" and delta != 0))
    return metrics


def batch_events(a, v, tasks, prompts, rows, scores):
    data = scores["scoring"]
    index = data["union_index"]
    n, tail = 0, len(index["D"])
    catalogs, pending = {}, []
    for j, row in enumerate(rows):
        p = row["problem"]
        q, gold = tasks[p]
        if p not in catalogs:
            catalogs[p] = Catalog(v, prompts, q, gold, data["union_calls"])
        cat = catalogs[p]
        board = row["waves"][-1]["board"]
        links = {(w["wave"], r["reader"]):r["triggers"] for w in row["waves"] for r in w["readers"]}
        assert index["D"][n] == index["H"][n] == index["P"][n] == index["G"][j]
        cat.add(board, index["G"][j])
        factual = cat.value(board, index["G"][j])
        assert factual == scores["factual"][row["episode"]][1]
        n += 1
        for i, root in enumerate(board):
            direct = board[:i]+board[i+1:]
            hard = v.edit(board, links, i, True)[0]
            r0, _ = v.replay46(row, q, i, False)
            rd, trace = v.replay46(row, q, i, True)
            assert r0 == replay(v, row, q, i, True, 0)
            assert rd == replay(v, row, q, i, True, None)
            assert hard == replay(v, row, q, i, False, None)
            h1 = replay(v, row, q, i, False, 1)
            r1 = replay(v, row, q, i, True, 1)
            # Equivalent to the audit58 one-wave cut on original posts, for any root wave.
            assert h1 == [c for c in direct if c in hard or c["wave"] > root["wave"]+1]
            hkeys = index["H"][n]
            rkeys = index["P"][tail if rd != r0 else n]
            for cards, keys in ((direct,index["D"][n]), (hard,hkeys), (r0,index["P"][n]), (rd,rkeys)):
                cat.add(cards, keys)
            tail += int(rd != r0)
            n += 1
            rc = a.rescue_counts(board, root, links, hard, rd, trace)
            hs, hl, hc = structure(board, i, h1, hard)
            rs, rl, rdc = structure(board, i, r1, rd)
            assert rl <= hl and len(hl) == rc["hard_lost"] and len(hl-rl) == rc["saved_original_descendants"]
            assert hc["deep"] == rc["deep"] and hc["later_lost"]-rdc["later_lost"] == rc["saved_beyond_next"]
            pending.append((p, row["episode"], factual, (hs,hc,h1,hard,hkeys), (rs,rdc,r1,rd,rkeys)))
    assert n == len(index["D"]) == len(index["H"]) and tail == len(index["P"]) and len(index["G"]) == len(rows)
    # Wait until every replicate's measured views are known before matching an unmeasured one-wave board.
    for p, ep, factual, h, r in pending:
        result = {}
        for label, (state, counts, one, full, keys) in (("hard", h), ("rd", r)):
            counts.update(compare(catalogs[p], factual, one, full, keys))
            result[label] = (state, counts)
        yield p, ep, result


def summary(events, runs):
    assert events
    out = dict(questions=128, runs=runs, training_rollouts=512*runs, roots=len(events))
    for label in ("hard", "rd"):
        output = {}
        for state in ("all", *STATES):
            counts = Counter(dict.fromkeys(events[0][2][label][1], 0))
            qs, eps = defaultdict(set), set()
            for p, ep, result in events:
                kind, metrics = result[label]
                if state not in ("all", kind):
                    continue
                counts.update(metrics)
                eps.add(ep)
                for k, n in metrics.items():
                    if n:
                        qs[k].add(p)
            assert counts["roots"] == counts["exact"]+counts["visible_only"]+counts["missing"]
            assert counts["deep"] == counts["board_changed"] and counts["missing"] <= counts["deep"]
            assert counts["changed"] == counts["positive"]+counts["negative"] <= counts["matched"]
            assert counts["lost"] == counts["next_lost"]+counts["later_lost"]
            output[state] = dict(counts=dict(counts), questions={k:len(qs[k]) for k in counts}, rollouts=len(eps))
        assert sum(output[k]["counts"]["roots"] for k in STATES) == len(events)
        out[label] = output
    out["hard_to_rd"] = {}
    for h in STATES:
        for r in STATES:
            pairs = [(p, ep) for p, ep, data in events if (data["hard"][0], data["rd"][0]) == (h,r)]
            out["hard_to_rd"][h+"__"+r] = dict(roots=len(pairs), questions=len({p for p,_ in pairs}),
                                               rollouts=len({ep for _,ep in pairs}))
    out["either_deep_questions"] = len({p for p, _, d in events if any(d[k][0] == "deep" for k in d)})
    out["both_deep_questions"] = len({p for p, _, d in events if all(d[k][0] == "deep" for k in d)})
    return out


def profile(a, g, v, tasks, fixed, prompts, head):
    arm, seed = head.split("-s")
    seed = int(seed)
    proof, receipt, updates = g.prove(arm, seed)
    path = J/f"audit62/signal-musique-{head}.json"
    sig = g.sha(path)
    s = g.read(path, sig)
    assert (s["script"], s["head"], s["dataset"], s["runtime"]) == (SIGNAL, head, "musique", g.RUNTIME)
    assert s["receipt"] == receipt and s["report"] == proof["report"] and s["dependencies"] == a.PINS
    assert s["training_only"] and len(updates) == len(s["steps"]) == s["updates"] == 8
    assert s["decomp"] == g.sha(J/f"audit51/decomp-musique-{head}.json")
    assert s["rescue"] == g.sha(J/f"audit61/rescue-musique-{head}.json")
    home = g.W/"results/clean_train"/head
    def read(path):
        return g.read(path, proof["files"][path.relative_to(g.W).as_posix()])
    cfg = read(home/"config.json")
    assert cfg == dict(fixed, arm=arm, seed_index=seed, seed_offset=(seed-1)*1000)
    events, checked, steps = [], [], []
    for i, (result, step) in enumerate(zip(updates, s["steps"], strict=True), 1):
        folder = home/f"update_{i}"
        assert result["step"] == step["step"] == i and result["summary_sha256"] == step["summary"]
        assert step["shadow"] == g.sha(J/f"audit50/shadow-musique-{head}-{i}.json")
        info = g.read(folder/"summary.json", step["summary"])
        assert step["summary"] == proof["files"][(folder/"summary.json").relative_to(g.W).as_posix()]
        assert (info["step"], info["arm"], info["seed_index"], info["config_digest"]) == (i, arm, seed, g.digest(cfg))
        assert all(proof["files"][(folder/name).relative_to(g.W).as_posix()] == h for name,h in info["files"].items())
        rows = read(folder/"rollout.json")["rows"]
        scores = read(folder/"scores.json")
        outputs = read(folder/"advantages.json")["outputs"]
        keys = list(tasks)[16*(i-1):16*i]
        assert len(rows) == 64 and keys == info["questions"]
        calls, observed = g.index_actions(rows, outputs, seed, i, keys)
        expected, credit = v.board_credit(arm, rows, tasks, scores, info, prompts)
        assert expected == observed and credit == result["credit"] and len(calls) == result["calls"]
        assert step["union_sha256"] == scores["scoring"]["union_sha256"]
        if i == 1:
            assert step["union_sha256"] == proof["union_sha256"]
        original = list(a.measure(v, prompts, tasks, arm, rows, scores, observed))
        assert dict(Counter(e[2] for e in original)) == step["strata"]
        checked.extend(original)
        batch = list(batch_events(a, v, tasks, prompts, rows, scores))
        assert len(batch) == len(original)
        assert all((p, ep) == ref[:2] and result["hard"][1]["deep"] == ref[3]["deep"]
                   for (p, ep, result), ref in zip(batch, original, strict=True))
        events.extend((p, (head, ep), result) for p, ep, result in batch)
        steps.append(dict(step=i, roots=len(batch), hard_deep=sum(e[2]["hard"][1]["deep"] for e in batch),
                          rd_deep=sum(e[2]["rd"][1]["deep"] for e in batch)))
        if i == 1:
            first = batch
    assert a.summarize(checked, checked[0][-2]) == s["strata"]["all"]
    result = summary(events, 1)
    assert result["hard"]["deep"]["counts"]["roots"] == s["strata"]["deep"]["counts"]["roots"]
    assert result["hard"]["deep"]["questions"]["roots"] == s["strata"]["deep"]["questions"]["roots"]
    assert result["rd"]["all"]["counts"]["cascade"] == s["strata"]["all"]["counts"]["roots"] - (
        s["strata"]["all"]["counts"]["rd_board_equals_r0"])
    return events, (proof["union_sha256"], first), dict(receipt=receipt, signal=sig, steps=steps, summary=result)


def main(heads):
    assert heads and len(heads) == len(set(heads))
    valid = [f"{arm}-s{seed}" for seed in range(1,6) for arm in ARMS]
    assert set(heads) <= set(valid)
    heads = sorted(heads, key=valid.index)
    destination = HERE.parent/("depth-musique-"+"+".join(heads)+".json")
    assert not destination.exists() and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    path = J/"audit62/credit_signal.py"
    assert path.resolve() == path and sha256(path.read_bytes()).hexdigest() == SIGNAL
    spec = importlib.util.spec_from_file_location("credit_signal", path)
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    g = a.setup()
    v, tasks, fixed = g.validate_runtime()
    assert len(tasks) == 128 and not v.BINARY46
    from transformers import AutoTokenizer
    from swarm.runtime import snapshot
    src = Path(snapshot(v.BASE))
    assert src.name == v.REV
    prompts = v.PromptCheck(AutoTokenizer.from_pretrained(src, local_files_only=True))
    out = dict(script=g.sha(HERE), signal_script=SIGNAL, runtime=g.RUNTIME, dataset="musique",
               training_only=True, heads=heads, runs={}, definitions=dict(
               scope="Static edits of archived training proposals. No reruns, new forward passes or held-out results.",
               one="Erase the root and unsupported original posts in the next wave only. Keep all later originals.",
               hard="No readmission. Compare one wave with hard recursive deletion.",
               rd="Reconsider rejected duplicates in order in both conditions, requiring a valid prior-wave trigger "
                  "from another reader after wave one. Only the erasure horizon for original posts changes.",
               states="none lost beyond the root, next_only lost in the next wave only, deep lost further originals. "
                      "The three states partition all root deletions separately for hard and rd.",
               coverage="Exact matches include all post metadata. Visible_only matches require the identical ordered "
                        "title, value and sentence triples, prompt tokens and every target token. Only the same "
                        "question, arm and update are eligible. No score is assigned to missing views.",
               comparison="changed, gt_1em3 and sign_flip use matched roots only. Credit is factual minus edited "
                          "gated probability. Delta is full credit minus one-wave credit. Threshold uses absolute delta.",
               denominators="Counts are root events except numbers of lost and inserted posts. Questions are distinct "
                            "per metric out of 128. Across runs, roots and rollouts are repeated training exposures."))
    all_events, initial = [], {}
    for head in heads:
        events, first, out["runs"][head] = profile(a, g, v, tasks, fixed, prompts, head)
        seed = head.split("-s")[1]
        assert initial.setdefault(seed, first) == first
        all_events.extend(events)
    if len(heads) > 1:
        out["pooled"] = summary(all_events, len(heads))
    raw = (json.dumps(out, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    with destination.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    print(destination.name, sha256(raw).hexdigest())
    for label, report in [(h, x["summary"]) for h,x in out["runs"].items()] + (
            [("pooled", out["pooled"])] if len(heads) > 1 else []):
        print(label, {k:{m:report[k]["deep"]["counts"][m] for m in ("roots","exact","visible_only","missing","changed")}
                      | {"questions": report[k]["deep"]["questions"]["roots"]} for k in ("hard","rd")})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main(sys.argv[1:])
