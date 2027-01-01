"""Custodian-only CPU cross-check of an independently pinned assign76 ledger.

Keep the original ordered *unlabelled* new panel and its approved source_new_pin
in custody. Obtain visible_pin from the approved blind74 review and projection_pin
from the independently saved ledger. This tool neither issues nor replaces those
approvals. Only the anonymous views enter first-wave dispatch. Do not send this
tool's inputs or diagnostics to a generator, redraw a deal or select a subset.

Observe native Python calls on this thread, without patching API functions. Both
schedules stop before any response. Compare input positions, sentence provenance,
ordered hands, rendered shares and requests. Swapping identical bytes in the
source before pinning is unobservable. This does not verify a tokenizer, model
execution, later waves, support ownership or the provenance of any external pin.
The CLI has no input paths and runs invented examples only. Run with python -B.
"""
from collections import Counter
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PIN = "aaf46662ebbc80fbe5a69e619c461f78fb5fdd38f8d9234ea9d7f825ab38a1f7"
MOD = ROOT / "audit76" / "assign76.py"
WIDTH = 16


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


need(MOD.resolve() == MOD and sha256(MOD.read_bytes()).hexdigest() == PIN, "assignment code changed")
sys.path.insert(0, str(MOD.parent))
try:
    import assign76 as prior
finally:
    sys.path.pop(0)
need(Path(prior.__file__).resolve() == MOD, "wrong assignment module")
digest = prior.digest


def _owners(hands, n):
    need(type(hands) is tuple and len(hands) == WIDTH, "bad width")
    owners = [None] * n
    for seat, hand in enumerate(hands):
        need(type(hand) is tuple and len(hand) == n//WIDTH + (seat < n%WIDTH), "bad hand size")
        for j in hand:
            need(type(j) is int and 0 <= j < n and owners[j] is None, "invalid or repeated position")
            owners[j] = seat
    need(None not in owners, "dropped position")
    return owners


def _shares(docs, hands):
    return ["\n\n".join(docs[j] for j in h) for h in hands]


def _dispatch(api, view, ordinal, protocol):
    """Trace the actual hand arguments, including positions with identical text."""
    item = prior.paired.bind(api, view)
    task = item.policy_input()
    docs = view["evidence"]
    need(task.id == view["id"] and task.question == view["question"] and
         task.evidence == tuple(docs) and task.supporting == (), "unexpected task")
    names = ("policy_evidence_indices", "sentences", "render_share", "reader_request")
    functions = (api.TaskInput.policy_evidence_indices, api.sentences, api.render_share, api.reader_request)
    codes = {id(f.__code__): k for k, f in zip(names, functions, strict=True)}
    calls, returns = {k: [] for k in names}, {k: [] for k in names}

    def observe(frame, event, value):
        key = codes.get(id(frame.f_code))
        if key is None:
            return
        if event == "call":
            calls[key].append(dict(frame.f_locals))
        elif event == "return":
            returns[key].append(value)

    need(sys.getprofile() is None, "run in an unprofiled thread")
    try:
        sys.setprofile(observe)
        batch = prior._first(api, item, ordinal, protocol)
    finally:
        sys.setprofile(None)
    for k in names:
        expected = 1 if k == names[0] else WIDTH
        need(len(calls[k]) == len(returns[k]) == expected, "missing stage or extra deal")
    deal, = calls[names[0]]
    need(deal["self"] is task and deal["count"] == WIDTH, "wrong dispatch task")
    hands, = returns[names[0]]
    owners = _owners(hands, len(docs))
    shares = _shares(docs, hands)
    need(len(batch) == WIDTH, "incomplete request batch")
    for seat, (hand, share, req) in enumerate(zip(hands, shares, batch, strict=True)):
        parse, render, read = [calls[k][seat] for k in names[1:]]
        lines, text, request = [returns[k][seat] for k in names[1:]]
        need(parse["task"] is render["task"] is read["task"] is task
             and parse["hand"] is render["hand"] is hand
             and render["prime"] is True and render["numbered"] is lines, "hand substitution")
        need(all(type(line.paragraph) is int and line.paragraph in hand
                 and line.paragraph_text == docs[line.paragraph] for line in lines)
             and tuple(i for i,_ in groupby(line.paragraph for line in lines)) == hand,
             "sentence position differs")
        need(read["slot"] == seat and read["wave"] == 1 and read["share"] is text
             and text == share and request is req and req.problem == task.id
             and req.episode == f"I8:A1:{WIDTH}:{task.id}:{ordinal}"
             and req.action == f"wave:1:reader:{seat}"
             and req.text == ("Problem:\n"+task.question+"\n\n\nBoard:\n\nYour evidence:\n"+
                              share+"\n\n"+api.VALUE_PROMPTS["reader"]), "reader routing differs")
    return hands, owners


def audit(api, source_new, visible, ledger, *, source_new_pin, visible_pin, projection_pin, ordinals):
    """No private annotations. Reconstruct the ledger solely from native dispatch."""
    need(type(ordinals) is list and ordinals and all(type(i) is int and i >= 0 for i in ordinals)
         and len(set(ordinals)) == len(ordinals), "invalid ordinal list")
    need(digest([api.VALUE_PROMPTS[k] for k in ("reader", "system")]) == prior.PROMPTS,
         "prompt templates changed")
    need(digest(source_new) == source_new_pin and digest(ledger) == projection_pin, "unapproved inputs")
    views, _ = prior.blind.bind(visible, visible_pin=visible_pin)
    need(type(source_new) is list and len(source_new) == len(views), "incomplete panel")
    ids, rows, totals = set(), [], Counter()
    for i, raw in enumerate(source_new):
        v = views[i]
        docs = v["evidence"]
        need(type(raw) is dict and set(raw) == {"id","question","evidence"}
             and type(raw["id"]) is str and raw["id"].strip() and raw["id"] not in ids
             and raw["question"] == v["question"] and raw["evidence"] == docs,
             "source identity, question or document order differs")
        ids.add(raw["id"])
        need(all(t.strip() and b.strip() for t,_,b in (s.partition("\n") for s in docs)),
             "missing title or body")
        # The raw ID is used for a counterfactual direct deal only. Never issue a
        # prompt with it. No support-dependent reshuffling on either side.
        original = api.TaskInput(raw["id"], "T1", v["question"], tuple(docs), ())
        old = original.policy_evidence_indices(WIDTH)
        previous = _owners(old, len(docs))
        current = None
        for ordinal in ordinals:
            for protocol in ("natural", "fixed"):
                hands, owners = _dispatch(api, v, ordinal, protocol)
                need(current is None or current == hands, "deal varies across schedules or draws")
                current = hands
        rows.append(dict(row=i, view=digest(v), hands=list(map(list, hands)), owners=owners))
        moved = sum(a != b for a,b in zip(previous, owners, strict=True))
        changed = sum(a != b for a,b in zip(old, hands, strict=True))
        different = sum(a != b for a,b in zip(_shares(docs, old), _shares(docs, hands), strict=True))
        totals.update(documents=len(docs), changed_owner_documents=moved,
                      changed_owner_rows=int(moved > 0), changed_ordered_hands=changed,
                      changed_reader_texts=different, changed_hands_same_text=changed-different,
                      duplicate_title_rows=int(len({s.split("\n",1)[0] for s in docs}) < len(docs)),
                      duplicate_document_rows=int(len(set(docs)) < len(docs)))
    rebuilt = dict(schema=76, visible=visible_pin, width=WIDTH, seed=20261126, rows=rows)
    need(digest(rebuilt) == projection_pin == digest(ledger), "ledger differs from native dispatch")
    need(digest(source_new) == source_new_pin and digest(visible) == visible_pin, "input changed")
    return dict(questions=len(rows), reader_checks=2*WIDTH*len(rows)*len(ordinals),
                projection=projection_pin, model_calls=0, **totals)


def _example():
    api, sample = prior._fixture()
    panels, mock = sample.fixture()
    panels["new"][0]["evidence"] = [f"Cabinet {j%3}\nNote {j}. Second sentence." for j in range(10)]
    panels["new"][1]["evidence"] = ["Mirror\nIdentical passage."] * 35
    args = sample.pins(panels, mock)
    report = prior.blind.review(panels, mock, **args)
    public = prior.blind.release(panels, mock, **args, review_pin=digest(report))
    vp = report["visible"]
    ledger = prior.projection(public, visible_pin=vp)
    return dict(api=api, source_new=panels["new"], visible=public, ledger=ledger,
                source_new_pin=digest(panels["new"]), visible_pin=vp,
                projection_pin=digest(ledger), ordinals=[0,3])


if __name__ == "__main__":
    need(len(sys.argv) == 1, "synthetic demo takes no arguments")
    print(json.dumps(dict(synthetic_only=True, custody=audit(**_example())), sort_keys=True))
