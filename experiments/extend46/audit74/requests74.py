"""CPU-only plan for synthetic receiver diagnostics. Never invokes generation.

    manifest, requests = build()
    raw = wire(manifest)
    # Retain sha256(raw).hexdigest() independently of the archived bytes.
    checked, rebuilt = verify(raw, sha256_hex=trusted_digest)
    pairs = submission_groups(checked, rebuilt)

For one policy/tokenizer run, only pairs of native Request objects may go to
Grouped.generate, in plan order on one Grouped instance. Keep log_id OUTSIDE
the engine, namespaced by the run receipt. Match Grouped by (group, position,
request). Never join by seed, action, request hash or user text alone.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("upstream source checks require assertions")
J = Path(__file__).resolve().parents[1]
PINS = {
    "audit73/render73.py": "7fb6821bee5044b200d561f8a7b7f57b1c5054e85e1ead37574048344c043c46",
    "audit73/recipient73.py": "0a296d07bf3451aa1c0a5b073a111d6eec62faddee6498bd25f4220664368467",
    "audit72/balanced72.py": "d0508030ff463667194ef3fbc57578ce5dba643f316488a5fe101fcee98b2f85",
    "audit72/relay72.py": "6a369bbc184ec406a142873f014c488e66291a33f4ee71238fb8c6caa7017a92",
    "audit71/relaycheck71.py": "01c3450e958c0863813b42cdf3431095687d60005d95af7d76366a7a7f510c11",
    "relay51/fixture.py": "caa9516c9989f0fccf283ba473909605993145fa3a9e3d00ef63b69a4eea0ac9",
    "relay51/test_fixture.py": "9d7df32af0d23b43f9571fe3098e5fdc8962fcb9507e9ab5f865ac0c4ea89869",
    "relay53/engine53.py": "3b2149e56a186bf2022b49fcb94bbd8460f4920fad52421f1cf598c007a448d4",
    "evidence/relay51/token_profile.json": "38e5416c7d59c75d99e39d7f0cabc0540fe37151dbade3dd378ca4860a68461a",
    "evidence/audit73/chat_lengths.json": "2d618d4558678ceb95c6e9772f72ce8ae739ff00452a021be4037f77f72783c3",
}
REPORT = "evidence/audit73/chat_lengths.json"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name):
    raw = (J/name).read_bytes()
    check(sha256(raw).hexdigest() == PINS[name], "changed source or evidence: " + name)
    return raw


for name in PINS:
    pinned(name)
sys.path[:0] = [str(J / "audit73"), str(J / "relay53")]
import recipient73 as r
import render73
import engine53

BLOCKS = tuple(product(("natural", "fixed_readout_w4"), ("exclusive", "same_title"),
                       range(3), range(3), (False, True)))
CELLS = [f"native-{i}" for i in range(3)] + [f"cross-{i}-{j}" for i,j in product(range(3), repeat=2)]


def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def _accepted():
    stats = json.loads(pinned(REPORT))
    data = render73.data()
    check(stats["payload"] == sha256(wire(data)).hexdigest() and stats["pins"] == render73.PINS
          and stats["source"] == PINS["audit73/render73.py"], "template evidence mismatch")
    counts = []
    for s, rev, tok in zip(stats["snapshots"], render73.REV, render73.TOK, strict=True):
        check(s["revision"] == rev and s["tokenizer"] == tok, "wrong tokenizer")
        counts.append(dict(zip(data["texts"], s["lengths"], strict=True)))
        check(len(counts[-1]) == s["unique"] == 264, "incomplete tokenizer evidence")
    return stats, data["system"], counts


def _reconstruct():
    # Independent crossing from the older blinded audit72 control and the
    # printed table. Never trust the submitted hashes, grid order or roster.
    recode = r._recode()
    for block in BLOCKS:
        receivers = r._receivers(block[1], block[2], block[3], block[4], block[0], recode)
        by_wave = []
        for w in (2,3):
            natives = receivers[w]
            blind = r.r.controls(natives[0])["neither"]
            lead, board, doc, _, _, table = r.r.split(blind.text)
            prefix, tail = board.rsplit(r.ARROW,1)
            context = lead + r.BOARD + prefix + r.ARROW
            rest = tail.removeprefix(r.r.MASK) + r.LOCAL + doc + r.START
            cross = [replace(blind, text=(context + x + rest + y + r.END).replace(r.r.MASK,r.DECOY))
                     for x,y in product(table,repeat=2)]
            by_wave.append(natives + cross)
        for pair in zip(*by_wave, strict=True):
            yield from pair


def _generate(system, counts):
    panels = r.development(length=lambda q: counts[0][q.text])
    check(len(panels) == len(BLOCKS)*2, "unexpected recipient roster")
    for block in BLOCKS:
        pair = [panels[block+(w,)] for w in (2,3)]
        for i in range(12):
            for p in pair:
                if i < 3:
                    yield p["native"][i]
                else:
                    row, col = divmod(i-3,3)
                    yield p["cells"][row][col]


def _row(n, q, system, counts):
    group, position = divmod(n,2)
    check(q.system == system and q.action.startswith(f"wave:{position+2}:reader:")
          and q.problem == "opaque" and q.episode == "I8:A1:16:opaque:0"
          and q.temperature is None and q.text in counts[0], "noncanonical request")
    engine53.check_request(q, "reader", {"reader":32})
    identity = engine53.digest([q.problem,q.episode,q.action,q.seed])
    return dict(log_id=f"r74-{n:04d}", group=group, position=position,
                request=engine53.digest(asdict(q)), identity=identity, cap=q.cap,
                chat_tokens=[c[q.text] for c in counts])


def _plan(requests, evidence):
    stats, system, counts = evidence
    check(len(requests) == 1728, "missing or extra assignments")
    rows = [_row(i,q,system,counts) for i,q in enumerate(requests)]
    # The legacy action key and even the full request digest are not unique.
    seen = defaultdict(Counter)
    for row in rows:
        seen[row["identity"]][row["request"]] += 1
    check(sorted((sum(c.values()),len(c)) for c in seen.values()) == [(864,72),(864,108)],
          "unexpected random stream or input roster")
    collisions = {k:dict(positions=sum(c.values()), unique_requests=len(c),
                         repeat_histogram={str(n):v for n,v in Counter(c.values()).items()})
                  for k,c in seen.items()}
    for start in range(0,len(rows),24):
        for offset in range(2):
            same = rows[start+offset:start+24:2]
            check(len({tuple(x["chat_tokens"]) for x in same}) == 1
                  and len({x["request"] for x in same}) == 12, "unmatched group or alias")
    cap = sum(row["cap"] for row in rows)
    snapshots = []
    for i, s in enumerate(stats["snapshots"]):
        prompt = sum(row["chat_tokens"][i] for row in rows)
        snapshots.append(dict(**{k:s[k] for k in ("revision","tokenizer","config","chat")},
                              calls=len(rows), prompt_tokens=prompt, max_completion_tokens=cap,
                              max_total_tokens=prompt+cap))
    return dict(schema="synthetic-recipient-74", sources=dict(PINS), runtime=stats["pins"],
                blocks=[list(k) for k in BLOCKS], order=CELLS.copy(), waves=[2,3],
                submissions=864, logical_positions=len(rows), identity_collisions=collisions,
                snapshots=snapshots, both_snapshots_once={k:sum(s[k] for s in snapshots)
                    for k in ("calls","prompt_tokens","max_completion_tokens","max_total_tokens")},
                entries=rows)


def build():
    evidence = _accepted()
    requests = tuple(_generate(*evidence[1:]))
    return _plan(requests, evidence), requests


def verify(raw, *, sha256_hex):
    """Require a detached pin and exact canonical bytes, then replay independently."""
    check(type(raw) is bytes and sha256(raw).hexdigest() == sha256_hex, "wrong detached seal")
    evidence = _accepted()
    requests = tuple(_reconstruct())
    expected = _plan(requests, evidence)
    check(wire(expected) == raw, "manifest differs from independent reconstruction")
    return expected, requests


def verify_requests(manifest, requests):
    """Bind a candidate ordered stream to an already verified, trusted manifest."""
    check(len(requests) == len(manifest["entries"]) == 1728, "missing or extra requests")
    for n,(q,row) in enumerate(zip(requests,manifest["entries"],strict=True)):
        check(row["log_id"] == f"r74-{n:04d}" and (row["group"],row["position"]) == divmod(n,2)
              and engine53.digest(asdict(q)) == row["request"], "wrong request or log position")
        engine53.check_request(q, "reader", {"reader":32})
    return True


def submission_groups(manifest, requests):
    """Keep both actions distinct per batch. No ID changes, shuffles or deduplication."""
    requests = tuple(requests)
    verify_requests(manifest, requests)
    return tuple(requests[i:i+2] for i in range(0,len(requests),2))


if __name__ == "__main__":
    plan, _ = build()
    raw = wire(plan)
    seal = sha256(raw).hexdigest()
    checked, stream = verify(raw, sha256_hex=seal)
    check(len(submission_groups(checked, stream)) == 864, "bad batch count")
    print(json.dumps(dict(sha256=seal, **{k:plan[k] for k in
        ("identity_collisions","snapshots","both_snapshots_once")}),sort_keys=True))
