"""Synthetic development receiver test. No model, labels, paths to evaluation, or I/O of requests.

Pass a pure length(request) -> int from the intended, fully wrapped inference
template. A group has three unedited requests and ONE shared matrix of nine
requests. The latter is invariant to which original was used to construct it.
Index both axes by the private table's printed order, never by the native cue.
Diagonal cells agree, off-diagonal cells give two different valid pointers.
This is a conditional pointer-following test, not a natural routing intervention.
"""
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

if not __debug__:
    raise RuntimeError("upstream A13 source checks require assertions")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit72"))
import balanced72
import relay72 as r
import fixture
from relay72 import ARROW, BOARD, LOCAL, START, END, check

DECOY = balanced72.MASKS[1]
N_GROUPS = 144
PERMUTATION_SHA256 = "7553ed0d28b3a18f00dd354d9b49e10f58eabcef1ff996c53f582a6915096dee"


def _matrix(q):
    """Use only visible input. Do not recompute the frontier or the reader's identity."""
    match = re.fullmatch(r"wave:([23]):reader:([0-9]|1[0-5])", q.action)
    check(match and DECOY not in q.text and r.MASK not in q.text, "need native reader")
    wave, slot = match.groups()
    expected = r.api.make_request(SimpleNamespace(id=q.problem), q.episode, int(wave),
                                  "reader:" + slot, q.text, r.api.READER_CAP,
                                  r.api.VALUE_PROMPTS, adapter=True)
    check(asdict(q) == asdict(expected), "unexpected A13 metadata or random stream")
    lead, history, doc, cue, current, table = r.split(q.text)
    left, right = r.routes(doc)
    keys = tuple(table)
    check(cue == current and cue in keys and len(doc.splitlines()) == 4
          and len(set(keys + tuple(table.values()))) == 6
          and bool(left if wave == "2" else right), "bad private table or trigger")
    values = tuple(part.partition(': "')[0] for part in history.split(ARROW)[1:])
    check(len(values) == len(set(values)) == int(wave) - 1
          and all(re.fullmatch(r.CODE, x) for x in values)
          and [history.count(x) for x in values] == ([2] if wave == "2" else [3, 2]),
          "unexpected history or citation")
    # Hide *all* earlier arrows and every cited value, including the copy
    # of the current pointer. Leave question, titles, dates and wording fixed.
    hidden = history
    for x in values:
        hidden = hidden.replace(x, DECOY)
    check(all(x not in lead + hidden for x in (*keys, *table.values(), *values))
          and all(x not in doc for x in values[:-1]), "pointer outside controlled slots")
    prefix, tail = hidden.rsplit(ARROW, 1)
    check(tail.startswith(DECOY + ': "'), "missing final arrow")
    before = lead + BOARD + prefix + ARROW
    middle = tail[len(DECOY):] + LOCAL + doc + START
    cells = tuple(tuple(replace(q, text=before + a + middle + b + END)
                        for b in keys) for a in keys)
    check(len({x.text for row in cells for x in row}) == 9, "incomplete pointer crossing")
    return keys, current, cells


def triplet(requests, *, length):
    """Validate a complete rotation atomically. Do not select length-matched rows."""
    native = tuple(requests)
    check(len(native) == 3 and callable(length), "need three native requests and a length callback")
    grids = [_matrix(q) for q in native]
    keys, _, cells = grids[0]
    check({v for _, v, _ in grids} == set(keys), "missing native rotation")
    check(all(k == keys and m == cells for k, _, m in grids), "history, receiver or table drift")
    queries = native + tuple(q for row in cells for q in row)
    before = [asdict(q) for q in queries]
    lengths = tuple(length(q) for q in queries)
    check(before == [asdict(q) for q in queries], "length callback changed request")
    check(all(type(n) is int and n > 0 for n in lengths), "invalid prompt length")
    check(len(set(lengths)) == 1, "length mismatch across native and crossed requests")
    return dict(native=native, cells=cells, length=lengths[0])


def _recode():
    # Same single development-family permutation as balanced72.produce().
    # Recode the visible documents BEFORE running scripted A13, so the native
    # reference is the untouched genuine request from this codebook.
    record = json.loads((balanced72.D.parent / "evidence/relay51/token_profile.json").read_bytes())
    check(sha256(Path(fixture.__file__).read_bytes()).hexdigest() == record["sources"]["fixture.py"],
          "fixture source changed")
    names = fixture._layout(0)[0]
    order = record["families"][0]["permutation"]
    check(sorted(order) == list(range(len(names))) and names[order[11]] == DECOY == "Bopado"
          and sha256(bytes(order)).hexdigest() == PERMUTATION_SHA256,
          "development permutation or placeholder changed")
    words = dict(zip(names, (names[i] for i in order), strict=True))
    return lambda text: re.sub(r"\b[A-Z][a-z]{5}\b", lambda m: words.get(m[0], m[0]), text)


def _receivers(kind, a, b, reverse, protocol, recode):
    """Find calls to the two lookup tables by parsing visible text alone."""
    rows = {2: [], 3: []}
    for i in range(3):
        shift = lambda n: [(j+n) % 3 for j in range(3)]
        view = fixture.make(kind, 0, i, shift(a), shift(b), reverse=reverse)[0]
        visible = dict(question=recode(view["question"]), evidence=list(map(recode, view["evidence"])))
        calls = r.capture(visible, protocol)
        for w in rows:
            selected = [q for q in calls.values() if q.action.startswith(f"wave:{w}:reader:")
                        and any(r.routes(q.text.split(LOCAL)[1].split(START)[0]))]
            check(len(selected) == 1, "missing or ambiguous scheduled recipient")
            rows[w].append(selected[0])
    return rows


def development(*, length):
    """All-or-nothing. No generator, rejected-row filter or per-example fallback.

    Return a dict keyed by (schedule, kind, table_a, table_b, reverse, wave).
    These keys are for bookkeeping only and must never enter requests.
    """
    check(callable(length), "provide length(request) for the actual inference template")
    recode = _recode()
    out = {}
    for protocol, kind, a, b, reverse in product(r.rc.PROTOCOLS, r.rc.KINDS,
                                                 range(3), range(3), (False, True)):
        for wave, group in _receivers(kind, a, b, reverse, protocol, recode).items():
            out[protocol, kind, a, b, reverse, wave] = triplet(group, length=length)
    check(len(out) == N_GROUPS, "incomplete development roster")
    return out
