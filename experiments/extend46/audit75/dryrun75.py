"""Synthetic A13 capture, immediately sealed in block order, then replayed from disk.

No model, dataset loader, scoring table, external input or production mode.
Use the same pinned case as audit67/test_export67.py, without constructing its
pre-existing archive or holding every tape in memory. The scripted paths use
the shared answer57 and one_wave cores. Their public live wrappers deliberately
require measured activation and a real engine identity. Never bypass those
checks to present scripted tapes as live. Stop before any hidden table loader.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

if not __debug__:
    raise RuntimeError("fixture requires normal Python checks")

J = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(J/"audit71"), str(J/"audit70")]
import stream71 as stream
import export70 as exporter
import test_bound as fixture
from export70 import m, b, w, check, digest

packet = stream.packet70
archive = packet.a

# Independent expectations for the old in-memory SCRIPTED fixture only.
INPUTS = "b48af0100bf9e4e21731f6c3444406685b9d60aa0f8794053a43d3f317f6829d"
PLAN = "b4313eee0e51a2c626a0b1fdec451ceda17a24a46aeae3db6f01e956e4766642"
MANIFEST = "02f663740feac76bdf21021627597b087e7b0ae38cc3683de4745edb63f1f12b"
REVIEW = "54bd0bc26481eba55384038363b519ba261edb359e06c2d8c12add70b2a1929a"
PACKET = "36047025d3b7190e870ede4f53bca0b604555727b3d414141bcf2b0c7a1e2e5b"
STREAM = "a34ef2a4adaacd8a6962d643c6950f6363f8e76e01fc8daaf211130fe784e552"


def _schedule():
    check(stream.source() == STREAM and exporter.source() == packet.STREAM and
          Path(fixture.__file__).resolve() == J/"answer57/test_bound.py", "unexpected stack")
    case = fixture.Bound()
    case.setUp()
    bundle = b.design.design(case.frame[:1], salt="d"*64, seeds=[1, 2], ordinals=[0],
                             readers_per_wave=8)
    arms = ["S", "RD"]
    roster = []
    for arm in arms:
        for seed in (1, 2):
            profile = dict(case.profile, run=f"{arm}-s{seed}", simulation=True,
                           adapter_sha256=digest([arm, seed, "adapter"]),
                           adapter=dict(receipt_sha256=digest([arm, seed, "receipt"])))
            roster.append(dict(arm=arm, seed=seed, profile=profile,
                               activation=digest(["fake", arm, seed])))
    args = bundle, {0: case.views[0]}, roster
    kwargs = dict(arms=arms, design_pin=bundle["commitment_sha256"], split_pin="e"*64)
    check(digest(args) == INPUTS, "not the historical synthetic inputs")
    plan, work = m.compile_plan(*args, **kwargs, simulation=True)
    check(plan["simulation"] is True and digest(plan) == PLAN, "unapproved rehearsal plan")
    return case.api, dict(args=args, kwargs=kwargs, plan=plan, work=work)


def _engine():
    return fixture.Live("reader", predict=fixture.Scripted().predict)


def _capture(folder):
    """Exclusive start before any scripted call. A failed attempt cannot be resumed."""
    folder.mkdir(mode=0o700)
    raw = folder/"raw"
    raw.mkdir(mode=0o700)
    api, job = _schedule()
    tok = fixture.Tokenizer()
    seals, tickets = [], []
    for sheet, profile, items in job["work"]:
        pin = digest(sheet)
        for key, positions in items:
            n = len(seals)
            check(key == job["plan"]["keys"][n] and key["policy"] == pin, "schedule changed")
            view = job["args"][1][positions[0]["question"]]
            p = key["protocol"]
            inputs = api, tok, sheet, pin, profile, view, positions, p, key["index"]
            rows, blob, bill = b._block(*inputs, engine=_engine())
            # Mirror the base replay performed before a live one-wave supplement.
            seal = digest(blob)
            replay = b._block(*inputs, old=blob, seal=seal)
            check(replay == (rows, blob, bill), "base replay differs")
            extra = w._block(api, tok, view, positions, p, rows, blob, engine=_engine())
            check(digest(blob) == seal, "supplement changed base")
            outer = dict(fixture=pin, block=blob)
            ref = m.receipt(key, outer, extra)
            ticket = archive.save(raw, n, key, outer, extra, simulation=True)
            check(ticket["receipt"] == ref, "saved receipt differs")
            seals.append(ref)
            tickets.append(digest(ticket))
    check(len(seals) == len(job["plan"]["keys"]) and digest(seals) == MANIFEST,
          "incomplete or changed rehearsal")
    job.update(seals=seals, tickets=tickets, tickets_pin=digest(tickets))
    return job


def _handoff(folder, job):
    """Reopen both synthetic tapes from disk for replay, export and a final inventory check."""
    check(digest(job["args"]) == INPUTS and digest(job["plan"]) == PLAN and
          digest(job["seals"]) == MANIFEST, "changed rehearsal")
    read = packet.c.reader(folder/"raw", job["plan"], job["seals"], job["tickets"],
                           plan_pin=PLAN, manifest_pin=MANIFEST, tickets_pin=job["tickets_pin"],
                           simulation=True)
    api = fixture.frozen(fixture.ROOT)
    review = m._review(job["plan"], job["work"], job["args"][1], job["seals"],
                       plan_pin=PLAN, seals_pin=MANIFEST, load=read,
                       context=lambda pin: (fixture.Tokenizer(), api), simulation=True)
    check(review["simulation"] is True and digest(review) == REVIEW, "changed accounting")
    out = folder/"out"
    out.mkdir(mode=0o700)
    opts = dict(plan_pin=PLAN, seals_pin=MANIFEST, review_pin=REVIEW)
    writer = packet.Writer(out, job["plan"], job["seals"], **opts, simulation=True)
    report = exporter.scripted(dict(job, data=read), **opts, emit=writer.emit)
    check(report["packet"] == PACKET and read.verify_all() == report["count"], "changed export")
    commit = writer.finish(report)
    plans = job["args"][0]["plans"]
    pins = dict(plans=digest(plans), plan=PLAN, manifest=MANIFEST, review=REVIEW,
                packet=PACKET, stream_source=STREAM, commit=commit)
    return dict(plans=plans, plan=job["plan"], seals=job["seals"], review=review,
                root=out, arms=job["kwargs"]["arms"], pins=pins)


def _project(meta):
    """Stop at stream71's last pre-scoring check, without requesting any hidden tables."""
    pins = meta["pins"]
    check(pins["packet"] == PACKET and pins["stream_source"] == STREAM and
          pins["plan"] == PLAN and pins["manifest"] == MANIFEST and pins["review"] == REVIEW,
          "foreign packet")
    pending, questions = stream._stage(**meta, simulation=True)
    n = sum(len(rows) for pairs in pending.values() for rows in pairs.values())
    totals = meta["review"]["totals"]
    check(n == totals["assigned"] and len(questions) == 1, "lost assignment")
    return dict(scope="Synthetic fixture only. No generation by a model, activation check or scoring.",
                simulation=True, packet=PACKET, review=REVIEW, questions=len(questions),
                arms=meta["arms"], counts={k: totals[k] for k in (
                    "blocks", "assigned", "posted", "unposted", "uncalled", "calls",
                    "base_calls", "new", "reused")})


def run():
    with TemporaryDirectory(prefix="sim75-") as tmp:
        folder = Path(tmp).resolve()/"attempt"
        return _project(_handoff(folder, _capture(folder)))


if __name__ == "__main__":
    check(len(sys.argv) == 1, "no external input")
    print(json.dumps(run(), allow_nan=False, sort_keys=True))
