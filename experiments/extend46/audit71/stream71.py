"""Score an externally approved, immutable packet70 directory on an isolated CPU.

Use score for real releases and scripted only for CPU fixtures. Pass postseal67
pins plus commit (SHA256 of commit.json) and stream_source (this module's
source()). Obtain these from the independent reviewer, never the directory.
Keep digest(pins) separately. The returned report and its nine-pin commitment
are exactly the legacy format, independent of storage and transfer.

Three passes before hidden tables: Reader authentication, semantic projection
with a separate ordered hash, then Reader handoff verification. Only one raw
block at a time. Metadata and projections still scale with assignment size.
EM uses SHA256 of normalized UTF-8 under the same collision-resistance assumption
as the archive. These temporary digests are private, not anonymized outputs.
No verification of model execution, split selection or external authorization.
"""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

J = Path(__file__).resolve().parents[1]
PACKET = J / "audit70/packet70.py"
SCORING = J / "audit67/postseal67.py"
READER_PIN = "4bcf9df5c5a60129eb42d5d91bd750014b7a68ae34b272ca31eb98ad1a5dc616"
SCORER_PIN = "b0215eecd25e0b61842d3933152fdad01651f7ac42ee2ab901804d5ad6b8ea55"


def _load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if sha256(PACKET.read_bytes()).hexdigest() != READER_PIN:
    raise ValueError("unexpected packet reader")
packet70 = _load("_packet70_score", PACKET)
old = _load("_postseal67_score", SCORING)
check, digest, qa, metrics = old.check, old.digest, old.qa, old.metrics
check(old.source() == SCORER_PIN, "unexpected scoring implementation")
LEGACY = "plans plan manifest review packet export_source scoring_source clusters labels"


def source():
    """Bind the scorer and storage stack, including both fixed exporter identities."""
    files = [Path(__file__).resolve(), PACKET, J/"audit69/custody69.py", J/"audit68/archive68.py"]
    return digest(dict(files={p.relative_to(J).as_posix(): sha256(p.read_bytes()).hexdigest()
                              for p in files}, scoring=old.source(),
                       export=packet70.EXPORT, stream=packet70.STREAM))


def _token(normalized):
    return sha256(normalized.encode("utf-8")).digest()


def _branches(status):
    return metrics.BRANCHES if status == "posted" else metrics.INTACT


def _project(block, key, seal, positions, counts, waves, packet_hash):
    """Discard boards and parsed answers on return, retaining only scoring inputs."""
    old._shape(block, "key seal rows one")
    check(digest(block["key"]) == digest(key) == digest(seal["key"])
          and block["seal"] == digest(seal), "reassigned block")
    packet_hash.update(packet70.wire(block))
    rows, one = block["rows"], block["one"]
    check(type(one) is list and len(one) == len(positions), "incomplete one-hop assignment")
    qa._validate_records(positions, rows, key["protocol"])
    projected = []
    cache = {None: None}
    for pos, row, short in zip(positions, rows, one, strict=True):
        status = row["status"]
        old._shape(short, "H1 R1" if status == "posted" else "")
        check(all(t is None or type(t) is str and t and t == t.strip()
                  and "\n" not in t and "\r" not in t for t in short.values()), "malformed answer")
        if status == "posted":
            for one_step, full in (("H1","EWR"), ("R1","RD")):
                deep = any(c["wave"] > pos["wave"]+1 and c not in row["boards"][full]
                           for c in row["boards"]["factual"])
                check(deep or short[one_step] == row["answers"][full], "identical input disagrees")
        answers = {**row["answers"], **short}
        for value in answers.values():
            if value not in cache:
                cache[value] = _token(qa._norm(value))
        projected.append((pos, status, tuple(cache[answers[k]] for k in _branches(status))))
        counts.update(("assigned", status))
        waves.setdefault(str(pos["wave"]), Counter()).update(("assigned", status))
    counts["blocks"] += 1
    ref = dict(archive=seal["archive"], plan=key["plan"], policy=key["policy"], rows=digest(rows))
    return ref, projected


def _budget(plan, review, counts, waves):
    old._shape(review["protocols"], "natural fixed")
    old._shape(review["totals"], old.BILL)
    check(digest(waves) == digest(review["waves"]), "inconsistent assignment by wave")
    total = Counter()
    for p, n in counts.items():
        obj = review["protocols"][p]
        old._shape(obj, old.BILL)
        check(all(type(v) is int and v >= 0 for v in obj.values()), "invalid count")
        check(obj["prompt_tokens"] == obj["cached_prompt_tokens"] + obj["uncached_prompt_tokens"]
              and obj["total_tokens"] == obj["prompt_tokens"] + obj["completion_tokens"]
              and obj["uncached_tokens"] == obj["uncached_prompt_tokens"] + obj["completion_tokens"]
              and obj["extra_completion"] <= obj["completion_tokens"]
              and obj["cut"] <= obj["calls"], "token budget mismatch")
        check(all(obj[k] == n[k] for k in ("assigned","posted","unposted","uncalled","blocks"))
              and obj["new"] + obj["reused"] == 2*n["posted"]
              and obj["new"] + obj["base_calls"] == obj["calls"], "protocol budget mismatch")
        total.update(obj)
    check(digest(total) == digest(review["totals"]) and total["assigned"] == plan["upper"]["assigned"]
          and all(total[k] <= limit for k, limit in plan["upper"].items()), "wrong release totals")


def _stage(plans, plan, seals, review, root, arms, pins, simulation):
    plans = qa._snapshot(plans, pins["plans"])
    plan = qa._snapshot(plan, pins["plan"])
    seals = qa._snapshot(seals, pins["manifest"])
    review = qa._snapshot(review, pins["review"])
    old._shape(plan, "version simulation design split source policies keys upper")
    old._shape(review, "schema simulation plan manifest source policies ledger totals protocols waves")
    check(plan["simulation"] is review["simulation"] is simulation and
          review["schema"] == ("scripted66" if simulation else "replay66"), "simulation boundary")
    check(review["source"] == plan["source"] and old._pin(review["ledger"])
          and review["plan"] == pins["plan"] and review["manifest"] == pins["manifest"],
          "release mismatch")
    check(type(arms) is list and arms and all(type(a) is str and a for a in arms)
          and len(set(arms)) == len(arms), "wrong roster")
    arms = tuple(arms)
    qs, seeds, reps, ix = old._positions(plans)
    # Reader authenticates the complete commit, header, roster, plan.upper,
    # manifest, keys and every ordered member before yielding any one of them.
    read = packet70.Reader(root, plan, seals, plan_pin=pins["plan"], seals_pin=pins["manifest"],
                           review_pin=pins["review"], simulation=simulation, commit_pin=pins["commit"],
                           packet_pin=pins["packet"])
    check(type(review["policies"]) is list and
          len(plan["policies"]) == len(review["policies"]) == len(arms)*len(seeds)
          and len(read) == 2*len(arms)*len(seeds)*len(qs)*len(reps), "incomplete inventory")
    seen = {policy["policy"] for policy in plan["policies"]}
    check(all(seal[k] not in seen for seal in seals for k in packet70.c.MEMBERS), "duplicate archive")
    counts = {p: Counter() for p in old.SCHEDULES}
    waves = {p: {} for p in old.SCHEDULES}
    pending = {arm: {p: [] for p in old.SCHEDULES} for arm in arms}
    h = sha256(b'{"blocks":[')
    at = 0
    for (arm, seed), policy, receipt in zip(product(arms, seeds), plan["policies"],
                                           review["policies"], strict=True):
        old._shape(receipt, "policy base paired")
        identity = policy["policy"]
        check((policy["arm"], policy["seed"]) == (arm, seed)
              and receipt["policy"] == identity and old._pin(receipt["paired"]), "policy mismatch")
        refs = {p: [] for p in old.SCHEDULES}
        for p in old.SCHEDULES:
            for i, (q, r) in enumerate(product(qs, reps)):
                pos = ix[p][q,seed,r]
                key = dict(policy=identity, plan=digest(pos), index=i, protocol=p)
                if at:
                    h.update(b",")
                ref, projected = _project(read(at), key, seals[at], pos, counts[p], waves[p], h)
                pending[arm][p].extend(projected)
                refs[p].append(ref)
                at += 1
        check(receipt["base"] == digest(refs), "base rows differ from reviewed inventory")
    h.update(b"]," + read.header[1:])
    check(at == len(read) and h.hexdigest() == pins["packet"], "projection differs from packet")
    _budget(plan, review, counts, waves)
    check(read.verify_all() == at and source() == pins["stream_source"], "handoff mismatch")
    return pending, qs


def _summarize(assigned, p, name, hidden, targets):
    positions, rows = [], []
    parsed = Counter()
    for pos, status, tokens in assigned:
        if name != "all" and (pos["wave"] == 4) != (name == "wave4"):
            continue
        q = pos["question"]
        scores = {}
        for k, value in zip(_branches(status), tokens, strict=True):
            scores[k] = int(value is not None and value in targets[q])
            parsed[k] += int(value is not None)
        positions.append(dict(pos, cluster=hidden[q]))
        rows.append(dict(status=status, scores=scores))
    report = metrics.summarize(positions, rows, protocol=p)
    posted = report["all"]["statuses"]["posted"]
    report["readouts"] = {}
    for k in metrics.BRANCHES:
        n = len(rows) if k in metrics.INTACT else posted
        report["readouts"][k] = dict(assigned=n, parsed=parsed[k], unparsed=n-parsed[k])
    return report


def _compute(plans, plan, seals, review, root, *, arms, pins, load_clusters, load_labels, simulation):
    check(callable(load_labels) and callable(load_clusters), "use delayed loaders")
    pins = dict(pins)
    old._shape(pins, LEGACY + " commit stream_source")
    check(all(old._pin(v) for v in pins.values()) and pins["stream_source"] == source()
          and pins["scoring_source"] == SCORER_PIN == old.source()
          and pins["export_source"] == packet70.EXPORT, "invalid commitments")
    legacy = {k: pins[k] for k in LEGACY.split()}
    pending, qs = _stage(plans, plan, seals, review, root, arms, pins, simulation)
    # No more blind directory reads or access to caller-owned inputs.
    hidden = old._load_table(load_clusters, pins["clusters"], qs, "clusters")
    targets = {q: frozenset(map(_token, aliases)) for q, aliases in
               old._load_table(load_labels, pins["labels"], qs, "labels").items()}
    out = {}
    for arm, pairs in pending.items():
        out[arm] = {}
        for p, assigned in pairs.items():
            for name in old.RANGES[p]:
                out[arm][p+"_"+name] = _summarize(assigned, p, name, hidden, targets)
            assigned.clear()
    return dict(schema="simulation67" if simulation else "postseal67", commitment=digest(legacy),
                scope="Post-seal EM errors of static edits against regenerated continuations. No training effect.",
                results=out)


def score(plans, plan, seals, review, root, *, arms, pins, load_clusters, load_labels):
    """Production only. root is an absolute packet70 directory in place of packet."""
    return _compute(plans, plan, seals, review, root, arms=arms, pins=pins, simulation=False,
                    load_clusters=load_clusters, load_labels=load_labels)


def scripted(plans, plan, seals, review, root, *, arms, pins, load_clusters, load_labels):
    """Synthetic rehearsal only. Never promotes a scripted result."""
    return _compute(plans, plan, seals, review, root, arms=arms, pins=pins, simulation=True,
                    load_clusters=load_clusters, load_labels=load_labels)
