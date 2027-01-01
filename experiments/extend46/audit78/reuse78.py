"""Block-local input sharing check for replayed answer57 + one_wave tapes.

Call audit(...) AFTER authenticated base and supplement replay and cost.audit,
before projecting any answers. Pin source() independently. This is an extra
condition on those exact schemas. It cannot authenticate an engine, re-tokenize
requests, or certify execution by itself. No labels or scoring are required.

For a given posted root, the factual readout and seven static rules must use
one physical forced answer per effective input. Even equal outputs from two
physical calls fail this requirement. Native requests and repeat, sham and
actual probes must remain separate. The physical key includes the tape.
No sharing requirement crosses blocks, roots, policies or random streams.
The CLI only exercises an invented CPU fixture and never accepts data paths.
"""
from collections import Counter
from hashlib import blake2s, sha256
import json
from pathlib import Path
import re
import sys

STATIC = ("Card", "EWR", "Repair", "R0", "RD")
EXTRA = ("H1", "R1")
KEYS = ("question", "seed", "rollout", "draw", "wave", "reader")
TOKENS = ("prompt_tokens", "cached_prompt_tokens", "uncached_prompt_tokens",
          "completion_tokens", "total_tokens", "uncached_tokens")


def source():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def _digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _pin(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _archive(arc, meta, episode):
    """Recount physical requests, including all repeats and native decoding."""
    header = ("schema", "caps", "mode", "stops")
    _check(all(_digest(meta[k]) == _digest(arc[k]) for k in header) and
           _digest({k:v for k,v in arc.items() if k != "sha256"}) == arc["sha256"],
           "tape header or digest")
    groups = arc["groups"]
    empty = dict.fromkeys((*TOKENS, "calls", "cut", "adapted_calls"), 0)
    role_counts = {r:Counter(empty) for r in ("reader","answerer")}
    total = Counter(empty)
    for g, group in enumerate(groups):
        _check(type(group) is list and 1 <= len(group) <= 16, "invalid physical group")
        for j, c in enumerate(group):
            match = re.fullmatch(r"wave:([1-5]):(reader:(?:[0-9]|1[0-5])|answerer)", c["action"])
            _check(match and c["episode"] == episode, "incorrect episode or action")
            answer = match[2] == "answerer"
            raw = json.dumps([20261126, episode, c["action"]], separators=(",",":"), ensure_ascii=False)
            seed = int.from_bytes(blake2s(raw.encode(), digest_size=8).digest(), "big") >> 1
            cap = meta["caps"][int(answer)]
            _check(all(type(c[k]) is int for k in (*TOKENS, "group","position","seed","cap"))
                   and (c["group"],c["position"],c["seed"],c["cap"]) == (g,j,seed,cap)
                   and c["temperature"] == .7 and c["thinking"] is False
                   and c["adapter"] is (not answer and meta["mode"] == "reader")
                   and _pin(c["input_hash"]) and _pin(c["request"])
                   and c["request_id"] == _digest([meta["mode"],g,j,c["request"]]),
                   "invalid call identity or decoding")
            p, h, _, n, _, _ = (c[k] for k in TOKENS)
            ids = c["completion_ids"]
            cut = c["finish"] == "length"
            _check(0 <= h <= p and 0 < p <= 40960-cap and 0 < n == len(ids) <= cap
                   and c["completion_hash"] == _digest(ids)
                   and ((cut and n == cap) or (c["finish"] == "stop" and ids[-1] in meta["stops"])),
                   "invalid token budget or finish")
            bill = dict(zip(TOKENS, (p,h,p-h,n,p+n,p+n-h), strict=True))
            _check(all(c[k] == v for k,v in bill.items()), "wrong per-call budget")
            bill.update(calls=1, cut=int(cut), adapted_calls=int(c["adapter"]))
            total.update(bill)
            role_counts["answerer" if answer else "reader"].update(bill)
    stats = dict(total, roles=role_counts, submissions=list(map(len, groups)))
    _check(_digest(arc["stats"]) == _digest(stats), "wrong aggregate budget")
    return total


def _answer(text):
    text = text.strip()
    if not re.fullmatch(r"ANSWER:[ \t]*\S[^\r\n]*", text, re.I):
        return None
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text.rsplit("</think>", 1)[-1])
    match = re.fullmatch(r"[ \t]*(?:\*\*)?(?:final )?answer[ \t]*:(?:\*\*)?[ \t]*(.+)", text, re.I)
    return (match[1].strip().strip("*").strip() or None) if match else None


def _audit(plan, rows, blob, extra, base_seal, extra_seal):
    meta, proof = blob["meta"], blob["proof"]
    _check(_digest(blob) == extra["base"] == base_seal and _digest(extra) == extra_seal
           and _digest(rows) == blob["records_sha256"] and _digest(plan) == meta["plan"]
           and _pin(meta["policy_pin"]) and meta["mode"] in ("reader","base")
           and meta["protocol"] in ("natural","fixed") and meta["read_wave"] == 5
           and meta["caps"] in ([32,16],[64,32]) and len(plan) > 0, "unbound block")
    end = 5 if meta["protocol"] == "natural" else 4
    base = blob["calls"]["groups"]
    supplement = extra["calls"]["groups"]
    qid = base[0][0]["problem"]
    episode = f"I8:A1:16:{qid}:{plan[0]['rollout']}"
    bill = _archive(blob["calls"], meta, episode)
    inc = _archive(extra["calls"], meta, episode)
    spans, cursor = {}, 0
    for off in proof["offsets"]:
        name, a, z = (off[k] for k in ("branch","start","end"))
        _check(name not in spans and type(a) is type(z) is type(off["calls"]) is int
               and cursor == a < z <= len(base)
               and off["calls"] == sum(map(len,base[a:z])), "overlap or gap in physical branches")
        spans[name] = (a,z)
        cursor = z
    _check(cursor == len(base), "unassigned physical calls")
    native = 0
    extra_i = 0
    probes_used = set()

    def trajectory(name, after, ref):
        nonlocal native
        start, stop = spans.pop(name)
        for group in base[start:stop]:
            for call in group:
                _check(after < int(call["action"].split(":")[1]) <= end, "charged historical prefix")
                native += 1
        last, = base[stop-1]
        _check(last["action"] == f"wave:{ref['wave']}:answerer"
               and ref["cut"] is (last["finish"] == "length")
               and ref["answer"] == _answer(last["text"]), "native readout differs")

    def consume(name, probe):
        nonlocal extra_i
        if name is None:
            key = ("supplement",extra_i,0)
            c, = supplement[extra_i]
            extra_i += 1
        else:
            start, stop = spans.pop(name)
            _check(start+1 == stop, "probe needs a single submission")
            key = ("base",start,0)
            c, = base[start]
        ref = dict(request=c["request"], input=c["input_hash"], request_id=c["request_id"],
                   answer=_answer(c["text"]), cut=c["finish"] == "length")
        _check(key not in probes_used and c["action"] == "wave:5:answerer"
               and _digest(ref) == _digest(probe), "borrowed or unbound forced answer")
        probes_used.add(key)
        effective = (c["input_hash"], c["seed"], c["cap"], c["temperature"],
                     tuple(meta["stops"]), c["adapter"], c["thinking"])
        return key, effective

    first = proof["rows"][0]
    intact = {}
    for k in ("factual","repeat"):
        trajectory(k, 0, first["native"][k])
        intact[k] = consume("read:"+k, first["probes"][k])
    seen = set()
    counts = Counter(posted=0, unposted=0, uncalled=0)
    for i,(pos,row,z,ctrl) in enumerate(zip(plan,rows,proof["rows"],extra["records"],strict=True)):
        w, j = pos["wave"], pos["reader"]
        state = row["status"]
        _check(all(type(pos[k]) is int and pos[k] == row[k] for k in KEYS)
               and all(pos[k] == plan[0][k] for k in KEYS[:4]) and pos["draw"] == 0
               and 1 <= w < end and 0 <= j < 16 and (w,j) not in seen
               and row["protocol"] == meta["protocol"] and state in counts
               and type(ctrl["index"]) is int and ctrl["index"] == i and ctrl["status"] == state, "misaligned root")
        seen.add((w,j))
        counts[state] += 1
        posted = state == "posted"
        probes, controls = z["probes"], ctrl["controls"]
        live = {"factual","repeat"} | ({"sham","actual"} if posted else set())
        _check(set(z["native"]) == live and set(probes) == live.union(STATIC if posted else ())
               and set(controls) == (set(EXTRA) if posted else set())
               and row["answers"] == {k:x["answer"] for k,x in probes.items()}, "branch inventory differs")
        for k in intact:
            _check(probes[k] == first["probes"][k] and z["native"][k] == first["native"][k],
                   "intact result changed across positions")
        if not posted:
            continue
        prefix = f"{w}/{j}/"
        for k in ("actual","sham"):
            trajectory(prefix+k, w, z["native"][k])
            consume(prefix+"read:"+k, probes[k])

        # A raw request signature locates a call on the old tapes. A second
        # index, by effective model input, tests a stricter sharing condition.
        f = probes["factual"]
        raw = {f["request"]: ("base","factual",f)}
        effective = {intact["factual"][1]: intact["factual"][0]}
        for k in (*STATIC,*EXTRA):
            is_extra = k in EXTRA
            probe = controls[k]["probe"] if is_extra else probes[k]
            sig = probe["request"]
            if sig not in raw:
                loc, model_key = consume(None if is_extra else prefix+"read:"+k, probe)
                _check(effective.setdefault(model_key, loc) == loc,
                       "same effective static input sampled twice at one root")
                raw[sig] = (loc[0],k,probe)
            tape, owner, original = raw[sig]
            _check(probe == original, "different result for shared static request")
            if is_extra:
                _check((controls[k]["tape"],controls[k]["key"]) == (tape,owner),
                       "supplement references another branch")
    _check(not spans and len(supplement) == extra_i == inc["calls"] and
           native+len(probes_used) == bill["calls"]+inc["calls"], "unaccounted physical branch")
    posted = counts["posted"]
    independent = 2+2*posted
    fresh = len(probes_used)-independent
    supplement_limit = 2*sum(pos["wave"]+2 < end for pos in plan)
    # A native trajectory has up to sixteen calls per remaining reader
    # wave, then at most three answers under natural (one under fixed).
    limits = [end-1] + [end-r["wave"]-1 for r in rows if r["status"] == "posted"]
    readers = 32*sum(limits)
    answers = 2*sum(min(3,n+1) if end == 5 else 1 for n in limits)
    _check(native <= readers+answers and bill["calls"] <= readers+answers+independent+5*posted
           and bill["completion_tokens"] <= readers*meta["caps"][0] +
           (answers+independent+5*posted)*meta["caps"][1], "native budget exceeded")
    _check(0 <= fresh-extra_i <= len(STATIC)*posted and extra_i <= supplement_limit
           and extra["counts"]["new"] == extra_i and extra["counts"]["reused"] == 2*posted-extra_i
           and extra["upper"] == dict(calls=supplement_limit,
                                       completion_tokens=supplement_limit*meta["caps"][1]),
           "incorrect static readout budget")
    return dict(blocks=1, assigned=len(plan), **counts, native_calls=native,
                independent_probes=independent, static_calls=fresh, static_reused=7*posted-fresh,
                base_calls=bill["calls"], supplement_calls=extra_i,
                calls=bill["calls"]+inc["calls"],
                **{k:bill[k]+inc[k] for k in TOKENS})


def audit(positions, rows, blob, extra, *, base_seal, extra_seal):
    """Return additive integer counts or reject. Inputs must come from full replay."""
    try:
        return _audit(positions, rows, blob, extra, base_seal, extra_seal)
    except (IndexError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed replay inputs") from exc


def _fixture(protocol, *, alias=None, noisy=None, empty=False, m=16, block=0):
    """Test-only. Invoke the original base and supplement cores on invented data."""
    _check(__debug__, "fixture requires assertions")
    root = Path(__file__).resolve().parents[1]
    saved_path = sys.path[:]
    try:
        sys.path.insert(0,str(root/"audit66"))
        import inventory66 as inv
        import test_bound as f
    finally:
        sys.path[:] = saved_path
    _check(Path(inv.__file__).resolve() == root/"audit66/inventory66.py"
           and Path(f.__file__).resolve() == root/"answer57/test_bound.py", "unexpected fixture")
    case = f.Bound()
    case.setUp()
    case.build(m)
    plan = case.plans[protocol][block]
    view = case.views[plan[0]["question"]]
    scripted = f.Scripted(omit=range(16) if empty else ())
    serial = iter(range(1000))

    class Toy(f.Tokenizer):
        def apply_chat_template(self, messages, **opts):
            ids = super().apply_chat_template(messages, **opts)
            if alias == "all":
                return [0,3,5]
            if alias and _digest(ids) in alias:
                return [0,3,6]
            return ids

    tok = Toy()

    class Mock(f.Live):
        def generate(self, requests, temperature):
            calls = super().generate(requests, temperature)
            for q,c in zip(requests,calls,strict=True):
                ids = inv.b.paired.render(tok, q)
                c.update(prompt_ids=ids,prompt_tokens=len(ids))
            return calls

    def predict(q):
        if noisy is not None and q.action == "wave:5:answerer":
            return "ANSWER: "+str(next(serial) if noisy else 0)
        return scripted.predict(q)

    engine = Mock("reader", predict=predict)
    args = case.api,tok,case.sheet,case.pin,case.profile,view,plan,protocol,block
    rows,blob,bill = inv.b._block(*args, engine=engine)
    pin = _digest(blob)
    _check(inv.b._block(*args,old=blob,seal=pin) == (rows,blob,bill), "base replay failed")
    args = case.api,tok,view,plan,protocol,rows,blob
    extra = inv.w._block(*args, engine=engine)
    epin = _digest(extra)
    _check(inv.w._block(*args,saved=extra,seal=epin) == extra, "supplement replay failed")
    inc = inv.cost.audit(plan,rows,blob,extra,base_seal=pin,extra_seal=epin)
    _check(bill["observed"]["calls"]+inc["new"] == sum(map(len,engine.calls)),
           "legacy budget mismatch")
    return dict(positions=plan, rows=rows, blob=blob, extra=extra, base_seal=pin, extra_seal=epin)


def demo():
    result = {}
    for protocol in ("natural", "fixed"):
        normal = audit(**_fixture(protocol))
        bad = _fixture(protocol,alias="all",noisy=True)
        sizes = []
        for z,x in zip(bad["blob"]["proof"]["rows"],bad["extra"]["records"],strict=True):
            if x["controls"]:
                refs = [("base",z["probes"][k]) for k in STATIC]
                refs += [(c["tape"],c["probe"]) for c in x["controls"].values()]
                sizes.append([len({p["input"] for _,p in refs}),
                              len({(t,p["request_id"]) for t,p in refs}),
                              len({p["answer"] for _,p in refs})])
        try:
            audit(**bad)
        except ValueError as exc:
            _check(str(exc) == "same effective static input sampled twice at one root", "wrong rejection")
        else:
            raise ValueError("duplicate input accepted")
        result[protocol] = dict(standard=normal, synthetic_alias_rejected=True,
                                alias_unique_inputs_calls_answers=sizes)
    return dict(synthetic_only=True, model_calls=0, protocols=result)


if __name__ == "__main__":
    _check(len(sys.argv) == 1, "synthetic checks take no arguments")
    print(json.dumps(demo(), sort_keys=True))
