"""Falsification check for interpreting relay deletion gains as content use.

Only invented in-memory examples and deterministic Python rules. No corpus,
partitions, model requests, sampling or inference. Run python -B relaycheck71.py.
The first-row policy never consults the board at waves 2 or 3. A router can
still call it, and deletion can prevent that call. Change the dispatch while
keeping the tables, allocation, request seeds and all other inputs fixed.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
import re
import runpy
import sys

J = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(J / x) for x in ("audit59", "answer56", "relay51", "learning", "relay53", "relay52")]
import grade
import predict59
import project
import branches
import fixed
from test_fixture import Scripted, as_item, make
from test_static import api, cone, reconstruct
from test46 import ORIGINAL, consume, extract

pe = grade.pe
check = pe.check
PROTOCOLS = {"natural": branches.run, "fixed_readout_w4": fixed.run}
KINDS = ("exclusive", "same_title")


@lru_cache(maxsize=1)
def verifier():
    # Load only source, without installing a worker or opening a split manifest.
    path = J.parents[3] / "clean_qa_20261221/train/verify_train.py"
    consume(path, ORIGINAL[path.name])
    ns = runpy.run_path(str(path))
    src = consume(J/"learning/audit46.py", "4b65144c4bd6a15bdecca210ab87098edb8d8e298413866ff9bd2dd9f3bad723")
    extract(src, {"replay46"}, ns)
    return SimpleNamespace(**ns)


class FirstRow(Scripted):
    """Use the normal visible source and answer rules. No board input to lookup."""
    @staticmethod
    def local(wave, doc):
        pattern = {2: r"uses carrier ([A-Z][a-z]{5})\.", 3: r"delivers to harbor ([A-Z][a-z]{5})\."}
        match = re.search(pattern[wave], doc) if wave in pattern else None
        return "VALUE: "+match[1] if match else "NONE"

    def predict(self, req):
        _, wave, role, *_ = req.action.split(":")
        if role == "answerer" or wave == "1":
            return super().predict(req)
        _, marker, local = req.text.partition("Your evidence:\n")
        check(marker, "missing private table")
        return self.local(int(wave), local.split("\n\n", 1)[0])


def fixture(kind, first, second, reverse, index):
    rotate = lambda shift: [(i+shift) % 3 for i in range(3)]
    view, key = make(kind, 0, index, rotate(first), rotate(second), reverse=reverse)
    return view, dict(key, kind=kind, id="opaque")


def inspect(view, key, protocol, policy):
    """Keep the scoring key out of all reader calls. Use existing seven branches."""
    item = as_item(view, "opaque", task_type=api.TaskInput)
    pair = [key["primary"], key["backup"]]
    batch = PROTOCOLS[protocol](api, policy, [item], [pair])
    rows = {k: batch[k][0] for k in batch}
    factual = rows["factual"]
    # Same static projection, ordered board predictions, and outcome as audit59.
    src = project.factual(factual, pair)
    ops = dict(sentences=api.sentences, reconstruct=reconstruct, cone=cone)
    static = predict59.board_only(src, item, pair, ops, verifier())
    grade.s.score(batch, [key], protocol=protocol)
    frame = dict(question=0, table=0, codebook=0, kind=key["kind"], variant=0,
                 **{k: key[k] for k in pe.ROLES})
    obs = grade.merge(frame, protocol, key, rows, static)
    stats = pe._measure(obs, *pe._validate(frame, obs, protocol, 0))
    check(all(not v for k, v in stats.items() if ".repeat." in k), "scripted mismatched repeat")
    tag = "drop_first_accepted"
    prefix = "terminal."+tag+"."
    check(stats[tag+".eligible"] == 1, "missing designated source")
    writes = {(w["wave"], t["reader"]): t for w in factual["waves"] for t in w["readers"]}
    linked = grade.s.old.outcomes(factual, key, writes)["linked_all_no_early_exposure"]
    target = [(2, key["mediator"]), (3, key["terminal"])]
    check(all(writes[k]["posted"] for k in target), "incomplete factual route")
    calls = [writes[k]["call"] for k in target]
    trace = (tuple(c["seed"] for c in calls), tuple(writes[k]["card"]["value"] for k in target))
    count = Counter(cases=1, terminal_correct=int(obs["actual"]["factual"]["terminal"] == "correct"),
                    linked_without_early_exposure=int(linked),
                    terminal_uncalled_after_cut=int(obs["actual"][tag]["terminal"] == "uncalled"),
                    factual_em=int(factual["answer"] == key["answer"]),
                    hard_gain_over_one=stats[prefix+"one_vs_hard.gain"],
                    rd_gain_over_hard=stats[prefix+"hard_vs_RD.gain"])
    return count, trace


def compare(kind, protocol, policy):
    total = Counter()
    for first, second, reverse in product(range(3), range(3), (False, True)):
        group = [fixture(kind, first, second, reverse, i) for i in range(3)]
        base, k = group[0]
        sources = {k["primary"]} | ({k["backup"]} if kind == "same_title" else set())
        check(len({key["answer"] for _, key in group}) == 3, "targets did not rotate")
        traces = []
        for view, key in group:
            check(base["question"] == view["question"] and all(x == y for j, (x, y) in
                  enumerate(zip(base["evidence"], view["evidence"], strict=True)) if j not in sources),
                  "non-source evidence changed")
            counts, trace = inspect(view, key, protocol, policy)
            total.update(counts)
            traces.append(trace)
        check(len({s for s, _ in traces}) == 1, "action seeds changed")
        total["dispatch_triplets"] += 1
        for role, values in zip(("mediator", "terminal"), zip(*(v for _, v in traces)), strict=True):
            total[role+"_constant"] += int(len(set(values)) == 1)
            total[role+"_all_distinct"] += int(len(set(values)) == 3)
    return dict(total)


def exercise():
    return dict(scope="Synthetic CPU counterexample only. Same mappings recur. Counts are not independent trials.",
                estimand="Sum of paired reductions in terminal-event mismatch on drop_first_accepted.",
                cells={protocol: {kind: {"first_row": compare(kind, protocol, FirstRow()),
                                        "lookup": compare(kind, protocol, Scripted())}
                                  for kind in KINDS} for protocol in PROTOCOLS})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use normal Python")
    print(json.dumps(exercise(), sort_keys=True, indent=2))
