"""Bind guard78's effective-input audit to the packet70 -> stream71 handoff.

Only review_live, release_live and preflight_live are entry points for real data.
No engine, raw collection, label loader, scoring call, retries or trust discovery.
Keep all inputs, side records and digests private. Require an independent
approval of the evidence and, separately, of the transfer. Never treat either
digest returned locally as its own authorization.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("normal Python checks required")
HERE = Path(__file__).resolve()
J = HERE.parents[1]
G = J / "audit78/guard78.py"
S = J / "audit71/stream71.py"
GUARD = "7eaba2ae950abd50e11cb947896d4d2d4ee8adecacb00b3500f8875dab0df777"
STREAM = "a34ef2a4adaacd8a6962d643c6950f6363f8e76e01fc8daaf211130fe784e552"
P = J / "audit70/packet70.py"
PACKET = "4bcf9df5c5a60129eb42d5d91bd750014b7a68ae34b272ca31eb98ad1a5dc616"
G_FILE = "5a3801148627d89c6cffdd4d63219d81f66a54f3925d63844f3ecc107bf99dee"
S_FILE = "d8a83f7e199b814b1c93565f6f9192bd2e4bbf89e612e30c17009862a64be5c4"


def _pin(path, expected):
    if path != path.resolve() or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("changed dependency")


_pin(P, PACKET)
sys.path.insert(0, str(P.parent))
import packet70 as packet

custody = packet.c
digest, check = packet.digest, packet.need
KEYS = "source design split plans plan manifest tickets review"
EXTRA = "native_calls independent_probes static_calls static_reused supplement_calls"
BILL = ("assigned blocks base_calls new calls completion_tokens posted unposted uncalled reused "
        "extra_completion prompt_tokens cached_prompt_tokens uncached_prompt_tokens total_tokens uncached_tokens cut")


def _shape(obj, keys):
    check(type(obj) is dict and set(obj) == set(keys.split()), "unexpected fields")


def source():
    # Require only the shared storage modules on both hosts. The pinned
    # adapters are imported and checked solely on their own side.
    for mod, file, expected in (
        (packet, P, PACKET),
        (custody, J/"audit69/custody69.py", "aabdaed83bcca968ef4c45475d76cb57f08f4f4761ec2e26b29f4b38978869c5"),
        (packet.a, J/"audit68/archive68.py", "b202a720dc795e2d5fee892ea49f5741120af732e1e53151b0d83cc1af9ba476"),
    ):
        check(Path(mod.__file__).resolve() == file, "unexpected handoff software")
        _pin(file, expected)
    return digest(dict(bridge=sha256(HERE.read_bytes()).hexdigest(), guard=GUARD, stream=STREAM))


def _guard():
    _pin(G, G_FILE)
    sys.path.insert(0, str(G.parent))
    import guard78
    check(Path(guard78.__file__).resolve() == G and guard78.source() == GUARD, "wrong replay software")
    return guard78


def _stream():
    _pin(S, S_FILE)
    sys.path.insert(0, str(S.parent))
    import stream71
    check(Path(stream71.__file__).resolve() == S and stream71.source() == STREAM
          and stream71.old.BILL == BILL, "wrong projection software")
    return stream71


def _bind(sim, plans, plan, seals, review, arms, pins):
    _shape(pins, KEYS)
    check(all(custody._pin(v) for v in pins.values()) and pins["source"] == source(),
          "missing external digests or wrong software")
    check(type(sim) is bool and plan["simulation"] is review["simulation"] is sim
          and review["schema"] == ("scripted66" if sim else "replay66"), "simulation boundary")
    check(pins["plans"] == digest(plans) and pins["plan"] == digest(plan) == review["plan"]
          and pins["manifest"] == digest(seals) == review["manifest"]
          and pins["review"] == digest(review) and pins["design"] == plan["design"]
          and pins["split"] == plan["split"], "review inventory differs")
    check(type(arms) is list and arms and arms == list(dict.fromkeys(x["arm"] for x in plan["policies"]))
          and len(plan["keys"]) == len(seals) == review["totals"]["blocks"] > 0, "wrong roster or blocks")
    return dict(plan_pin=pins["plan"], seals_pin=pins["manifest"], review_pin=pins["review"])


def _tally(counts, bill):
    _shape(bill, BILL)
    shared = set(bill) - {"new", "reused", "extra_completion", "cut"}
    check(set(counts) == shared | set(EXTRA.split())
          and all(type(v) is int and v >= 0 for v in (*counts.values(), *bill.values()))
          and all(counts[k] == bill[k] for k in shared), "effective counts differ from review")
    c = counts
    check(c["assigned"] == c["posted"] + c["unposted"] + c["uncalled"]
          and c["base_calls"] + c["supplement_calls"] == c["calls"]
          and c["supplement_calls"] == bill["new"] <= c["static_calls"]
          and bill["new"] + bill["reused"] == 2 * c["posted"]
          and c["static_reused"] + c["static_calls"] == 7 * c["posted"]
          and c["independent_probes"] == 2 * (c["blocks"] + c["posted"])
          and c["native_calls"] + c["independent_probes"] + c["static_calls"] == c["calls"],
          "inconsistent physical calls")


def _evidence(sim, proof, pins, arms, review):
    _shape(proof, "schema simulation source effective_ledger canonical counts protocols")
    r = proof["canonical"]
    _shape(r, "header count packet source")
    header = dict(schema="scripted67" if sim else "replay67", source=packet.EXPORT,
                  plan=pins["plan"], manifest=pins["manifest"], review=pins["review"])
    check(proof["simulation"] is sim and proof["schema"] == ("scripted78" if sim else "replay78")
          and proof["source"] == GUARD and custody._pin(proof["effective_ledger"])
          and r["source"] == packet.STREAM and r["header"] == header and custody._pin(r["packet"])
          and type(r["count"]) is int and r["count"] == review["totals"]["blocks"],
          "unbound guard receipt")
    total = Counter()
    _shape(proof["protocols"], "natural fixed")
    for name, counts in proof["protocols"].items():
        _tally(counts, review["protocols"][name])
        total.update(counts)
    _tally(proof["counts"], review["totals"])
    check(dict(total) == proof["counts"], "effective counts differ across schedules")
    record = dict(schema="scripted80" if sim else "replay80", pins=pins, arms=arms, proof=proof)
    return packet.a._obj(packet.wire(record))


def _transfer(sim, evidence, commit):
    check(custody._pin(commit), "missing packet commitment")
    return dict(schema="scripted-transfer80" if sim else "transfer80", evidence=digest(evidence),
                packet=evidence["proof"]["canonical"]["packet"], commit=commit, stream_source=STREAM)


def _raw(sim, releasing, *, bundle, views, roster, plan, seals, tickets, review, arms, pins,
         raw, context, evidence=None, approved_evidence=None, out=None):
    pins = dict(pins)
    opts = _bind(sim, bundle["plans"], plan, seals, review, arms, pins)
    expected = writer = None
    if releasing:
        approved = custody._snapshot(evidence, approved_evidence)
        _shape(approved, "schema pins arms proof")
        check(approved == _evidence(sim, approved["proof"], pins, arms, review), "evidence mismatch")
        expected = digest(approved["proof"])
        check(out is not None, "missing private output")
    else:
        check(evidence is approved_evidence is out is None, "review must not write")
    g = _guard()
    tape = custody.reader(raw, plan, seals, tickets, plan_pin=pins["plan"],
                          manifest_pin=pins["manifest"], tickets_pin=pins["tickets"], simulation=sim)
    if releasing:
        writer = packet.Writer(out, plan, seals, **opts, simulation=sim)
    job = dict(arms=arms, design_pin=pins["design"], split_pin=pins["split"])
    gate = dict(**opts, source_pin=GUARD, expected=expected, emit=writer.emit if releasing else None)
    if sim:
        proof = g.scripted(dict(args=(bundle, views, roster), kwargs=job, plan=plan, seals=seals,
                                data=tape), **gate)
    else:
        proof = g.live(bundle, views, roster, seals, **job, **gate, load=tape, context=context)
    check(tape.verify_all() == len(seals), "raw handoff failed")
    _bind(sim, bundle["plans"], plan, seals, review, arms, pins)
    record = _evidence(sim, proof, pins, arms, review)
    if not releasing:
        return record
    check(digest(record) == approved_evidence, "release differs from approval")
    return _transfer(sim, record, writer.finish(proof["canonical"]))


def _preflight(sim, *, plans, plan, seals, review, arms, pins, root, evidence,
               approved_evidence, transfer, approved_transfer, score_pins, approved_score_pins):
    pins = dict(pins)
    _bind(sim, plans, plan, seals, review, arms, pins)
    record = custody._snapshot(evidence, approved_evidence)
    receipt = custody._snapshot(transfer, approved_transfer)
    _shape(record, "schema pins arms proof")
    _shape(receipt, "schema evidence packet commit stream_source")
    check(record == _evidence(sim, record["proof"], pins, arms, review)
          and receipt == _transfer(sim, record, receipt["commit"]), "wrong evidence or transfer")
    stage_pins = {k:pins[k] for k in ("plans", "plan", "manifest", "review")}
    stage_pins.update({k:receipt[k] for k in ("commit", "packet", "stream_source")})
    adapter = _stream()
    # Check only digests from the independent custodian. No hidden table callbacks.
    scoring = custody._snapshot(score_pins, approved_score_pins)
    _shape(scoring, adapter.LEGACY + " commit stream_source")
    check(all(custody._pin(v) for v in scoring.values())
          and scoring["scoring_source"] == adapter.SCORER_PIN and scoring["export_source"] == packet.EXPORT
          and all(scoring[k] == v for k, v in stage_pins.items()), "incompatible scoring inputs")
    pending, qs = adapter._stage(plans, plan, seals, review, root, arms, scoring, sim)
    n = sum(len(rows) for pairs in pending.values() for rows in pairs.values())
    check(n == record["proof"]["counts"]["assigned"] and source() == pins["source"],
          "incomplete final projection")
    # No answers, question ids, scoring inputs or labels cross this boundary.
    return dict(simulation=sim, questions=len(qs), counts=record["proof"]["counts"],
                evidence=approved_evidence, transfer=approved_transfer, score_pins=approved_score_pins)


def review_live(**kwargs):
    """Read sealed tapes. Return evidence for independent review and pinning."""
    return _raw(False, False, **kwargs)


def release_live(*, evidence, approved_evidence, out, **kwargs):
    """Require prior approval. Write once. Return a private transfer record for separate approval."""
    return _raw(False, True, evidence=evidence, approved_evidence=approved_evidence, out=out, **kwargs)


def preflight_live(**kwargs):
    """Verify both records and packet on isolated CPU. Stop before scoring."""
    return _preflight(False, **kwargs)
