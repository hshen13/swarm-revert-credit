"""Two-pass private export of the canonical export67 packet, one verified block at a time.

The caller supplies independent trust pins, a repeatable load(i) and a synchronous
emit(i, block). The emitter owns its JSON copy and must raise on write failure.
Any exception stops the pass. Keep existing blocks, withhold the final receipt
and do not retry here. Independently check the stored bytes against the receipt
before releasing them. No raw archives, prompts or labels go to the emitter.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
PREVIOUS = HERE.parents[1]/"audit67"
EXPORTER = "91a1b74cb85688ee4b6561f189be5331b37280ade4aa72d0426038d2a1c07d3d"
SOURCE67 = "436aa305ebe1ba578bdc9a56b74e1eef586835c4961a44e66e861ab641b78e70"
if sha256((PREVIOUS/"export67.py").read_bytes()).hexdigest() != EXPORTER:
    raise ValueError("changed export67 implementation")
sys.path.insert(0, str(PREVIOUS))
import export67 as old
from export67 import b, w, m, check, digest


def source():
    check(Path(old.__file__).resolve() == PREVIOUS/"export67.py" and old.source() == SOURCE67,
          "unexpected export dependency")
    return digest(dict(version=70, export67=SOURCE67, exporter=sha256(HERE.read_bytes()).hexdigest()))


def _wire(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def _block(n, key, positions, sheet, profile, view, ref, load, tok, settings, simulation):
    """Only the current block's archives are live in this frame. Return canonical bytes."""
    protocol, i, pin = key["protocol"], key["index"], key["policy"]
    base, extra = load(n)
    check(m.receipt(key, base, extra) == ref, "archive substitution")
    blob = base["block"]
    if simulation:
        check(set(base) == {"fixture","block"} and base["fixture"] == pin and
              profile.get("simulation") is True, "wrong rehearsal policy")
        api = settings
        rows, _, bill = b._block(api, tok, sheet, pin, profile, view, positions, protocol, i,
                                 old=blob, seal=ref["blob"])
    else:
        rows, bill = b.replay(tok, settings, sheet, pin, view, positions, protocol, i,
                              saved=base, seal=ref["archive"])
        check(base["identity"]["scripted"] is False and
              digest(b._base(base["identity"])) == sheet["profile"], "unbound real identity")
        api = b.api_for(settings["root"])
    verified = w._block(api, tok, view, positions, protocol, rows, blob, saved=extra, seal=ref["extra"])
    inc = m.cost.audit(positions, rows, blob, verified, base_seal=ref["blob"], extra_seal=ref["extra"])
    row_pin = digest(rows)
    check(row_pin == blob["records_sha256"] and m.receipt(key, base, extra) == ref,
          "replay changed a sealed input")
    one = old._answers(rows, verified)
    check(len(rows) == len(positions) == len(one) and
          all(row["protocol"] == protocol and all(row[k] == pos[k] for k in b.paired.KEYS)
              for pos,row in zip(positions, rows, strict=True)), "wrong replayed positions")
    counts = Counter(r["status"] for r in rows)
    obs = bill["observed"]
    totals = {k:obs[k]+inc[k] for k in m.FIELDS}
    totals.update(blocks=1, assigned=len(rows), posted=counts["posted"], unposted=counts["unposted"],
                  uncalled=counts["uncalled"], base_calls=obs["calls"], new=inc["new"], reused=inc["reused"],
                  calls=obs["calls"]+inc["new"], extra_completion=inc["completion_tokens"])
    seal = digest(ref)
    block = dict(key=key, seal=seal, rows=rows, one=one)
    record = dict(seal=seal, rows=row_pin, base_bill=digest(bill), extra_bill=digest(inc), counts=totals)
    return _wire(block), _wire(record)


def _stream(plan, work, views, seals, review, *, plan_pin, seals_pin, review_pin, load, context, emit, version):
    simulation = plan["simulation"]
    check(type(simulation) is bool and review["simulation"] is simulation and
          review["schema"] == ("scripted66" if simulation else "replay66") and
          plan["source"] == old.DEPENDENCIES == review["source"], "wrong archive class")
    check(digest(plan) == plan_pin == review["plan"] and digest(seals) == seals_pin == review["manifest"]
          and digest(review) == review_pin and source() == version, "unbound review")
    count = len(plan["keys"])
    check(count == len(seals) == review["totals"]["blocks"] > 0, "wrong inventory size")
    header = dict(schema="scripted67" if simulation else "replay67", plan=plan_pin, manifest=seals_pin,
                  review=review_pin, source=SOURCE67)
    # In canonical export67 JSON, blocks sorts first. Splice its entries into
    # exactly the byte stream used by digest(packet). The ledger is a JSON list.
    prefix = b'{"blocks":['
    empty = _wire(dict(header, blocks=[]))
    check(empty.startswith(prefix+b"]"), "unexpected packet framing")
    packet, ledger = sha256(prefix), sha256(b"[")
    n = 0
    for (sheet, profile, items), policy in zip(work, plan["policies"], strict=True):
        pin = policy["policy"]
        check(digest(sheet) == pin and digest(profile) == sheet["profile"] and
              policy["activation"] == sheet["activation"] and policy["seed"] == sheet["seed"],
              "changed policy sheet")
        tok, settings = context(pin)
        for key, positions in items:
            check(n < count and digest(key) == digest(plan["keys"][n]) == digest(seals[n]["key"])
                  and key["policy"] == pin and key["plan"] == digest(positions), "out-of-order block")
            view = views[positions[0]["question"]]
            block, record = _block(n, key, positions, sheet, profile, view, seals[n], load, tok,
                                   settings, simulation)
            if n:
                packet.update(b",")
                ledger.update(b",")
            packet.update(block)
            ledger.update(record)
            # The callback may freely change or retain its copy. It receives no
            # references to the plan, review, source archives or running hashes.
            emit(n, json.loads(block))
            del block, record
            n += 1
    ledger.update(b"]")
    packet.update(empty[len(prefix):])
    check(n == count and ledger.hexdigest() == review["ledger"], "missing blocks or changed accounting")
    check(digest(plan) == plan_pin and digest(seals) == seals_pin and digest(review) == review_pin
          and source() == version, "changed input or source during export")
    return dict(header=header, count=n, packet=packet.hexdigest(), source=version)


def export(bundle, views, roster, seals, *, arms, design_pin, split_pin, plan_pin, seals_pin,
           review_pin, load, context, emit):
    """Production CPU replay. Authenticate the entire live inventory before the first emission."""
    check(callable(emit) and all(b._pin(p) for p in (plan_pin,seals_pin,review_pin)), "missing pins or emitter")
    version = source()
    bundle, views, roster, arms, seals = deepcopy((bundle, views, roster, arms, seals))
    options = dict(arms=arms, design_pin=design_pin, split_pin=split_pin)
    plan, work = m.compile_plan(bundle, views, roster, **options, simulation=False)
    check(digest(plan) == plan_pin and digest(seals) == seals_pin, "wrong plan or manifest")
    inputs = dict(plan_pin=plan_pin, seals_pin=seals_pin, load=load, context=context)
    review = m.review(bundle, views, roster, seals, **options, **inputs)
    check(review["schema"] == "replay66" and review["simulation"] is False, "expected real review")
    return _stream(plan, work, views, seals, review, **inputs, review_pin=review_pin, emit=emit, version=version)


def scripted(u, *, plan_pin, seals_pin, review_pin, emit):
    """Run only the existing CPU fixture. Accepts a repeatable custody69 reader as u['data']."""
    check(callable(emit) and all(b._pin(p) for p in (plan_pin,seals_pin,review_pin)), "missing pins or emitter")
    version = source()
    from test_inventory66 import f
    check(Path(f.__file__).resolve() == HERE.parents[1]/"answer57/test_bound.py", "wrong scripted API")
    bundle, views, roster = deepcopy(u["args"])
    check(all(z["profile"].get("simulation") is True and z["profile"]["model"] == "fixture"
              and z["profile"]["dataset"] == "synthetic" for z in roster), "fixture profiles only")
    plan, work = m.compile_plan(bundle, views, roster, **u["kwargs"], simulation=True)
    seals, data = deepcopy(u["seals"]), u["data"]
    check(digest(u["plan"]) == digest(plan) == plan_pin and digest(seals) == seals_pin and
          len(data) == len(seals), "unbound fixture")
    tok, api = f.Tokenizer(), f.frozen(f.ROOT)
    inputs = dict(plan_pin=plan_pin, seals_pin=seals_pin, load=data.__getitem__, context=lambda pin:(tok,api))
    review = m._review(plan, work, views, seals, **inputs, simulation=True)
    check(review["schema"] == "scripted66" and review["simulation"] is True, "expected rehearsal")
    return _stream(plan, work, views, seals, review, **inputs, review_pin=review_pin, emit=emit, version=version)
