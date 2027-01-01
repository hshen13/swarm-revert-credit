"""Private CPU export after full inventory66 replay. No labels, scoring or generation.

The real entry takes the same arguments as inventory66.review plus an external
review_pin. Its callbacks must allow two ordered passes. The first revalidates
the complete manifest. The second binds the exported rows to the same archives.
Activation, design and release pins must come from an independent reviewer.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
FROZEN = D.parent / "audit66"
INVENTORY = "e6c98aed028e9f7e78bf19b2026c9720a033b8f208d2dfdc50d2f1dab0fffa60"
DEPENDENCIES = "70372fa4b4e9c945eb1a507fcd48ec294431f9a36b21d1cc0376c40155b9225a"
if sha256((FROZEN/"inventory66.py").read_bytes()).hexdigest() != INVENTORY:
    raise ValueError("inventory reviewer changed")
sys.path.insert(0, str(FROZEN))
import inventory66 as m
from inventory66 import b, w, check, digest


def source():
    check(Path(m.__file__).resolve() == FROZEN/"inventory66.py" and m.source() == DEPENDENCIES,
          "unexpected inventory or dependency")
    return digest(dict(version=67, inventory=DEPENDENCIES,
                       exporter=sha256(Path(__file__).read_bytes()).hexdigest()))


def _snapshot(data):
    return json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def _answers(rows, extra):
    out = []
    for i, (row, record) in enumerate(zip(rows, extra["records"], strict=True)):
        status = row["status"]
        check(record["index"] == i and record["status"] == status and
              status in ("posted", "unposted", "uncalled"), "supplement position changed")
        controls = record["controls"]
        check(set(controls) == ({"H1","R1"} if status == "posted" else set()), "missing or extra control")
        answers = {k:controls[k]["probe"]["answer"] for k in controls}
        check(all(x is None or (type(x) is str and x == x.strip() and x and "\n" not in x and "\r" not in x)
                  for x in answers.values()), "not a parsed readout")
        out.append(answers)
    return out


def _packet(plan, work, views, seals, review, *, plan_pin, seals_pin, review_pin, load, context):
    scripted = plan["simulation"]
    version = source()
    check(type(scripted) is bool and plan["source"] == DEPENDENCIES and
          review["simulation"] is scripted and review["schema"] == ("scripted66" if scripted else "replay66")
          and review["source"] == plan["source"], "wrong review kind")
    check(digest(plan) == plan_pin == review["plan"] and digest(seals) == seals_pin == review["manifest"]
          and digest(review) == review_pin, "external pins disagree")
    blocks, ledger = [], []
    for (sheet, profile, items), policy in zip(work, plan["policies"], strict=True):
        pin = policy["policy"]
        check(digest(sheet) == pin and sheet["profile"] == digest(profile), "sheet changed")
        tok, settings = context(pin)
        for key, positions in items:
            n = len(blocks)
            ref = seals[n]
            p, i = key["protocol"], key["index"]
            check(digest(key) == digest(plan["keys"][n]) == digest(ref["key"]) and
                  key["policy"] == pin and digest(positions) == key["plan"], "out-of-order block")
            view = views[positions[0]["question"]]
            base, extra = load(n)
            check(m.receipt(key, base, extra) == ref, "substituted archive")
            blob = base["block"]
            if scripted:
                check(set(base) == {"fixture","block"} and base["fixture"] == pin and
                      profile["simulation"] is True, "incorrect fixture")
                api = settings
                rows, _, bill = b._block(api, tok, sheet, pin, profile, view, positions, p, i,
                                         old=blob, seal=ref["blob"])
            else:
                rows, bill = b.replay(tok, settings, sheet, pin, view, positions, p, i,
                                      saved=base, seal=ref["archive"])
                check(base["identity"]["scripted"] is False and
                      digest(b._base(base["identity"])) == sheet["profile"], "identity changed")
                api = b.api_for(settings["root"])
            verified = w._block(api, tok, view, positions, p, rows, blob, saved=extra, seal=ref["extra"])
            inc = m.cost.audit(positions, rows, blob, verified, base_seal=ref["blob"], extra_seal=ref["extra"])
            check(digest(rows) == blob["records_sha256"] and m.receipt(key, base, extra) == ref,
                  "archive mutation during replay")
            counts = Counter(r["status"] for r in rows)
            obs = bill["observed"]
            total = {k:obs[k]+inc[k] for k in m.FIELDS}
            total.update(blocks=1, assigned=len(rows), posted=counts["posted"], unposted=counts["unposted"],
                         uncalled=counts["uncalled"], base_calls=obs["calls"], new=inc["new"],
                         reused=inc["reused"], calls=obs["calls"]+inc["new"],
                         extra_completion=inc["completion_tokens"])
            block = _snapshot(dict(key=key, seal=digest(ref), rows=rows, one=_answers(rows, verified)))
            check(len(block["rows"]) == len(positions) == len(block["one"]) and
                  digest(block["rows"]) == blob["records_sha256"], "lossy export")
            ledger.append(dict(seal=block["seal"], rows=digest(block["rows"]), base_bill=digest(bill),
                               extra_bill=digest(inc), counts=total))
            blocks.append(block)
    check(len(blocks) == len(seals) == len(plan["keys"]) == review["totals"]["blocks"]
          and digest(ledger) == review["ledger"], "incomplete export or changed accounting")
    check(digest(plan) == plan_pin and digest(seals) == seals_pin and digest(review) == review_pin and
          source() == version, "source or inventory changed")
    return dict(schema="scripted67" if scripted else "replay67", plan=plan_pin, manifest=seals_pin,
                review=review_pin, source=version, blocks=blocks)


def export(bundle, views, roster, seals, *, arms, design_pin, split_pin, plan_pin, seals_pin,
           review_pin, load, context):
    """Real archives only. Return nothing until both complete ordered passes agree."""
    check(all(b._pin(x) for x in (plan_pin,seals_pin,review_pin)), "missing required external pin")
    source()
    bundle, views, roster, arms, seals = deepcopy((bundle, views, roster, arms, seals))
    options = dict(arms=arms, design_pin=design_pin, split_pin=split_pin)
    plan, work = m.compile_plan(bundle, views, roster, **options, simulation=False)
    check(digest(plan) == plan_pin and digest(seals) == seals_pin, "wrong plan or manifest")
    review = m.review(bundle, views, roster, seals, **options, plan_pin=plan_pin, seals_pin=seals_pin,
                      load=load, context=context)
    check(digest(review) == review_pin and review["schema"] == "replay66", "review pin or schema mismatch")
    return _packet(plan, work, views, seals, review, plan_pin=plan_pin, seals_pin=seals_pin,
                   review_pin=review_pin, load=load, context=context)


def scripted(u, *, plan_pin, seals_pin, review_pin):
    """Only the existing synthetic CPU fixture. Never use the caller's engine or context."""
    check(all(b._pin(x) for x in (plan_pin,seals_pin,review_pin)), "missing fixture pin")
    source()
    from test_inventory66 import f
    check(Path(f.__file__).resolve() == D.parent/"answer57/test_bound.py", "wrong fixture module")
    bundle, views, roster = u["args"]
    check(all(z["profile"].get("simulation") is True and z["profile"]["model"] == "fixture"
              and z["profile"]["dataset"] == "synthetic" for z in roster), "fixture profiles only")
    plan, work = m.compile_plan(bundle, views, roster, **u["kwargs"], simulation=True)
    seals, data = u["seals"], u["data"]
    check(digest(u["plan"]) == digest(plan) == plan_pin and digest(seals) == seals_pin and
          len(data) == len(seals), "unbound fixture")
    tok, api = f.Tokenizer(), f.frozen(f.ROOT)
    options = dict(plan_pin=plan_pin, seals_pin=seals_pin, load=data.__getitem__, context=lambda pin:(tok,api))
    review = m._review(plan, work, views, seals, **options, simulation=True)
    return _packet(plan, work, views, seals, review, **options, review_pin=review_pin)
