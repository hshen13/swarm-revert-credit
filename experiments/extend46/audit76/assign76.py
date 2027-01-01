"""Visible-only CPU checks for the A13 document deal, before any predictions.

Custodian: use ONLY blind74.release output and its independently approved
visible_pin. Keep projection(...) locally. Its digest and the visible pin may
cross to the generator, not the private ledger, source IDs or support metadata.
Use review(...) before joining a ledger by anonymous row and document index.
Do not use title as the document key. Never filter or re-deal any rows.

Generator: bind(api, visible, visible_pin=..., projection_pin=..., ordinals=...)
returns the exact views and frame for answer57, plus a read-only audit summary.
Take api from the authenticated answer57.bound.api_for worker. This check is
not authentication of that worker, a tokenizer test or a numerical pilot.
The two schedules are stopped at the first request batch before any response.
The CLI accepts no arguments and runs an invented fixture only.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import blake2s, sha256
from pathlib import Path
import json
import random
import re
import string
import sys

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 16
SEED = 20261126
PROMPTS = "0be0b571bf049892de29c89a5e777b157da7c1f0934ee200aa6fc4da0433738c"
PINS = {
    "audit74/blind74.py": "61b7932658e6f3044170af61b9deb6fc3e30d747a8d5615d39018a30561e0265",
    "answer56/paired.py": "41baff99a49d52d8aceb950f7e1ae95457a85ba3d1aa8c3452e040cc1ec2f451",
    "answer56/static.py": "70a4cb81e42e2413e7282c88050cca1900033636222f6fd50bb20890ec45a917",
    "answer56/live.py": "55042d52cdc0dda610ba8ca728f03831ded07db1669255da8b4dd305ea70a58a",
    "relay53/engine53.py": "3b2149e56a186bf2022b49fcb94bbd8460f4920fad52421f1cf598c007a448d4",
    "relay53/fixed.py": "cd4a3094c569ab2773aa8bf7c16df3045a6e67b6ba1ccfae3067a1738a618042",
    "relay52/branches.py": "73279f77b94ab9f6f2c61ee934f4b2300e9ae657ac4c9962970c0fe8d1487093",
}


def need(value, reason):
    if not value:
        raise ValueError(reason)


def pin(name, expected):
    path = ROOT / name
    need(path.resolve() == path and sha256(path.read_bytes()).hexdigest() == expected, "source changed")
    return path


if not __debug__:
    raise RuntimeError("protocol checks require assertions")
for filename, checksum in PINS.items():
    pin(filename, checksum)
original = sys.path[:]
try:
    sys.path[:0] = [str(ROOT / "audit74"), str(ROOT / "answer56")]
    import blind74 as blind
    import paired
finally:
    sys.path[:] = original
for name, mod in zip(PINS, (blind, paired, paired.static, paired.live, sys.modules["engine53"],
                            paired.live._fixed, paired.live._fixed.branches), strict=True):
    need(Path(mod.__file__).resolve() == ROOT/name, "wrong protocol import")
need(paired.live.WIDTH == WIDTH, "reader width changed")
digest = blind.digest


def _seed(*args):
    material = json.dumps(args, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(blake2s(material, digest_size=8).digest(), "big") >> 1


def _deal(view):
    # Independent of the policy implementation. No reshuffle conditional on support.
    slots = list(range(len(view["evidence"])))
    random.Random(_seed(SEED, view["id"], WIDTH, "evidence")).shuffle(slots)
    return [slots[i::WIDTH] for i in range(WIDTH)]


def _title(doc):
    t, sep, body = doc.partition("\n")
    need(sep and t.strip() and body.strip(), "missing document title or body")
    words = t.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", words).split())


def _project(views, visible_pin):
    rows = []
    for i, v in views.items():
        hands = _deal(v)
        owners = [None] * len(v["evidence"])
        for slot, docs in enumerate(hands):
            for j in docs:
                _title(v["evidence"][j])
                need(owners[j] is None, "duplicate owner")
                owners[j] = slot
        need(None not in owners, "missing owner")
        # Even equal text or equal deals must not erase document or view identity.
        rows.append(dict(row=i, view=digest(v), hands=hands, owners=owners))
    return dict(schema=76, visible=visible_pin, width=WIDTH, seed=SEED, rows=rows)


def projection(visible, *, visible_pin):
    """Custodian ledger. Ordered hands and one reader per original document position."""
    views, _ = blind.bind(visible, visible_pin=visible_pin)
    return _project(views, visible_pin)


def review(visible, ledger, *, visible_pin, projection_pin):
    """Custodian only. Report placement opportunities. No support/answer fields."""
    views, _ = blind.bind(visible, visible_pin=visible_pin)
    ref = _project(views, visible_pin)
    need(digest(ledger) == projection_pin == digest(ref), "unapproved or stale deal")
    counts = Counter()
    for row in ref["rows"]:
        holders = defaultdict(set)
        docs = views[row["row"]]["evidence"]
        for j, owner in enumerate(row["owners"]):
            holders[_title(docs[j])].add(owner)
        counts.update(documents=len(docs), empty_readers=row["hands"].count([]),
                      multi_document_readers=sum(len(h)>1 for h in row["hands"]),
                      repeated_title_rows=int(len(holders)<len(docs)),
                      cross_reader_title_rows=int(any(len(s)>1 for s in holders.values())))
    return dict(questions=len(views), **counts)


class _Intercept(Exception):
    pass


class _StopBeforeResponse:
    mode = "reader"

    def generate(self, requests):
        raise _Intercept(tuple(requests))


def _first(api, item, ordinal, protocol):
    try:
        paired.live.factual(api, _StopBeforeResponse(), item, ordinal, protocol)
    except _Intercept as stop:
        return stop.args[0]
    raise ValueError("no reader batch")


def _batch(api, view, row, ordinal):
    need(digest([api.VALUE_PROMPTS[k] for k in ("reader","system")]) == PROMPTS, "prompt template drift")
    item = paired.bind(api, view)
    task = item.policy_input()
    need(item.id == view["id"] == task.id and task.task == "T1" and task.supporting == ()
         and task.question == view["question"] and task.evidence == tuple(view["evidence"]),
         "visible input changed")
    hands = task.policy_evidence_indices(WIDTH)
    need(type(hands) is tuple and all(type(h) is tuple and all(type(x) is int for x in h) for h in hands)
         and [list(h) for h in hands] == row["hands"], "native hand differs")
    shares = tuple("\n\n".join(view["evidence"][i] for i in h) for h in hands)
    need(task.policy_evidence(WIDTH) == shares, "native evidence text differs")
    episode = f"I8:A1:{WIDTH}:{view['id']}:{ordinal}"
    batches = []
    for protocol in ("natural", "fixed"):
        batch = _first(api, item, ordinal, protocol)
        need(len(batch) == WIDTH, "missing reader")
        for j, (req, share) in enumerate(zip(batch, shares, strict=True)):
            action = f"wave:1:reader:{j}"
            text = ("Problem:\n"+view["question"]+"\n\n\nBoard:\n\nYour evidence:\n"+share+
                    "\n\n"+api.VALUE_PROMPTS["reader"])
            need(req.text == text and req.system == api.VALUE_PROMPTS["system"]
                 and req.problem == task.id and req.episode == episode and req.action == action
                 and req.seed == _seed(SEED, episode, action) and req.input_ids is None
                 and type(req.cap) is int and req.cap == api.READER_CAP and req.cap in (32,64)
                 and req.adapter is True and req.thinking is False, "unmatched private prompt")
        batches.append(digest([asdict(r) for r in batch]))
    need(batches[0] == batches[1], "schedules disagree")
    return batches[0]


def bind(api, visible, *, visible_pin, projection_pin, ordinals):
    """Only the approved visible list, digests and public rollout ordinals enter."""
    need(type(ordinals) is list and ordinals and all(type(o) is int and o>=0 for o in ordinals)
         and len(set(ordinals)) == len(ordinals), "invalid rollout list")
    views, frame = blind.bind(visible, visible_pin=visible_pin)
    ref = _project(views, visible_pin)
    need(digest(ref) == projection_pin, "wrong assignment commitment")
    batches = [_batch(api, views[row["row"]], row, ordinal)
               for row in ref["rows"] for ordinal in ordinals]
    need(digest(list(views.values())) == visible_pin, "input mutated during audit")
    summary = dict(visible=visible_pin, projection=projection_pin, questions=len(views),
                   first_wave_checks_per_schedule=WIDTH*len(batches),
                   first_wave_sha256=digest([ordinals, batches]), reader_cap=api.READER_CAP, model_calls=0)
    return views, frame, summary


def _fixture():
    """Test dependencies only. Extract original A13 symbols without importing model code."""
    for name, expected in (
        ("relay51/test_fixture.py","9d7df32af0d23b43f9571fe3098e5fdc8962fcb9507e9ab5f865ac0c4ea89869"),
        ("relay51/fixture.py","caa9516c9989f0fccf283ba473909605993145fa3a9e3d00ef63b69a4eea0ac9"),
        ("audit74/test_blind74.py","58e35032e96b07394875773d450cf7c25843a3c8fa6db6e2082209d309ba83e8")):
        pin(name, expected)
    saved = sys.path[:]
    try:
        sys.path[:0] = [str(ROOT/"relay51"), str(ROOT/"audit74")]
        import test_fixture as t
        import test_blind74 as example
    finally:
        sys.path[:] = saved
    need(Path(t.__file__).resolve() == ROOT/"relay51/test_fixture.py"
         and Path(example.__file__).resolve() == ROOT/"audit74/test_blind74.py", "wrong fixture")
    runtime = (t.ROOT/"runtime.py").read_bytes()
    need(sha256(runtime).hexdigest() == "0e61f1c7b8b46de070c5109988cf783c9dfd29e3eed4a0d24453ab35d309f6a7"
         and b"\nSEED = 20261126\n" in runtime, "frozen runtime seed changed")
    return t.frozen(t.ROOT), example


def demo():
    api, example = _fixture()
    views, hidden = example.fixture()
    for v, count in zip(views["new"], (10, 33), strict=True):
        v["evidence"] = [f"Ledger {i%9}\nSynthetic line {i}." for i in range(count)]
    args = example.pins(views, hidden)
    result = blind.review(views, hidden, **args)
    visible = blind.release(views, hidden, **args, review_pin=digest(result))
    vp = result["visible"]
    ledger = projection(visible, visible_pin=vp)
    pp = digest(ledger)
    custody = review(visible, ledger, visible_pin=vp, projection_pin=pp)
    _, _, checked = bind(api, visible, visible_pin=vp, projection_pin=pp, ordinals=[0,3])
    return dict(synthetic_only=True, custody=custody, checks=checked)


if __name__ == "__main__":
    need(len(sys.argv) == 1, "synthetic demo takes no arguments")
    print(json.dumps(demo(), sort_keys=True))
