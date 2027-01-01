"""Byte accounting for the existing audit67 scripted CPU rehearsal, without scoring.

Run python -B audit68/capacity68.py for the deterministic fixture report. Optional
--questions, --arms, --seeds, --ordinals give an illustrative scaling scenario.
No example text, answers, policies or archives are written or printed.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import sys

HERE = Path(__file__).resolve()
PREV = HERE.parents[1] / "audit67"
sys.path.insert(0, str(PREV))
import test_export67 as fixture

FIELDS = ("json_bytes", "gzip_bytes")
SCALE = ("questions", "arms", "seeds", "ordinals")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def size(obj):
    raw = canonical(obj)
    return dict(json_bytes=len(raw), gzip_bytes=len(gzip.compress(raw, compresslevel=9, mtime=0)))


def add(*items):
    return {k:sum(x[k] for x in items) for k in FIELDS}


def _totals(base, supplement, metadata, export_blocks, header):
    archives = add(base, supplement)
    retained = add(archives, metadata)
    temporary = add(export_blocks, header)
    return dict(archives=archives, metadata=metadata, retained=retained,
                temporary_export=temporary, retained_plus_temporary=add(retained, temporary))


def _shape(bundle, roster, plan, review):
    m = bundle["metadata"]
    arms = {r["arm"] for r in roster}
    seeds, ordinals = m["seeds"], m["ordinals"]
    n = m["questions"] * len(arms) * len(seeds) * len(ordinals)
    width = m["readers_per_wave"]
    totals = review["totals"]
    require(len(roster) == len(arms)*len(seeds) and n*2 == totals["blocks"] == len(plan["keys"])
            and n*7*width == totals["assigned"] == sum(m["assigned_positions"].values())*len(arms),
            "incomplete design")
    return dict(questions=m["questions"], arms=len(arms), seeds=len(seeds), ordinals=len(ordinals),
                readers_per_wave=width, paired_units=n,
                **{k:totals[k] for k in ("blocks","assigned","posted","unposted","uncalled",
                                         "base_calls","new","reused","calls")})


def measure():
    """Measure canonical in-memory bytes. One gzip stream per independently stored object."""
    require(Path(fixture.__file__).resolve() == PREV/"test_export67.py", "wrong CPU fixture")
    u, review, packet = fixture._example()
    bundle, _, roster = u["args"]
    plan, seals = u["plan"], u["seals"]
    require(plan["simulation"] is True and review["schema"] == "scripted66"
            and packet["schema"] == "scripted67" and packet["source"] == fixture.x.source()
            and review["plan"] == packet["plan"] == digest(plan)
            and review["manifest"] == packet["manifest"] == digest(seals)
            and packet["review"] == digest(review), "expected the authenticated CPU rehearsal")
    shape = _shape(bundle, roster, plan, review)
    blocks = []
    observed = Counter()
    for index, (key, seal, pair, block) in enumerate(zip(plan["keys"], seals, u["data"],
                                                       packet["blocks"], strict=True)):
        base, extra = pair
        require(set(base) == {"fixture","block"} and base["fixture"] == key["policy"]
                and block["key"] == seal["key"] == key and block["seal"] == digest(seal)
                and digest(base) == seal["archive"] and digest(extra) == seal["extra"]
                and digest(base["block"]) == extra["base"] == seal["blob"]
                and digest(block["rows"]) == base["block"]["records_sha256"],
                "mismatched block or archive")
        protocol = key["protocol"]
        n = len(block["rows"])
        posted = sum(r["status"] == "posted" for r in block["rows"])
        before = base["block"]["calls"]["stats"]["calls"]
        new = extra["calls"]["stats"]["calls"]
        require(n == len(block["one"]) == extra["counts"]["assigned"]
                and n == shape["readers_per_wave"] * bundle["metadata"]["wave_counts"][protocol]
                and posted == extra["counts"]["posted"] and new == extra["counts"]["new"],
                "incomplete block")
        observed.update(assigned=n, posted=posted, base_calls=before, new=new, calls=before+new)
        blocks.append(dict(index=index, protocol=protocol, assigned=n, posted=posted,
                           base_calls=before, new=new, outer=size(base), supplement=size(extra), export=size(block)))
    require(all(shape[k] == n for k,n in observed.items()), "inconsistent rehearsal totals")
    # The bundle already contains both protocol plans. No second plans file, nested blob,
    # work tables, bare rows list, or individual request files are charged.
    meta = dict(design=size(bundle), roster=size(roster), plan=size(plan),
                manifest=size(seals), review=size(review))
    components = {k:add(*(b[k] for b in blocks)) for k in ("outer","supplement","export")}
    components["export_header"] = size(dict(packet, blocks=[]))
    totals = _totals(components["outer"], components["supplement"], add(*meta.values()),
                     components["export"], components["export_header"])
    whole = size(packet)
    require(whole["json_bytes"] == totals["temporary_export"]["json_bytes"]+len(blocks)-1,
            "canonical export framing mismatch")
    return dict(schema="scripted68", source_sha256=sha256(HERE.read_bytes()).hexdigest(),
                fixture_sha256=sha256(Path(fixture.__file__).read_bytes()).hexdigest(),
                export_source=packet["source"], packet_sha256=digest(packet),
                scope="Synthetic CPU fixture only. Serialized payloads, not disk allocation, GPU memory or real run sizes.",
                serialization="Canonical compact sorted UTF-8 JSON without newline. Independent gzip level 9, mtime 0.",
                unit="One question x arm x seed x rollout ordinal with both natural and fixed protocols.",
                layout="Retain each outer archive and supplement once plus the five metadata objects. "
                       "The temporary sharded packet uses an empty-block header and one file per block in plan order. "
                       "The whole-packet alternative is excluded from sharded totals. Its raw JSON adds one comma between blocks.",
                exclusions="Original inputs, weights, external receipts, labels, filesystem overhead, failed attempts and working memory. "
                           "The simulation stores a fixture pin instead of a live identity. Real outputs and compression will differ.",
                shape=shape, blocks=blocks, components=components, metadata=meta, totals=totals,
                alternative_whole_packet=dict(temporary_export=whole,
                                             retained_plus_temporary=add(totals["retained"], whole)))


def estimate(report, *, questions, arms, seeds, ordinals):
    """Scale the measured fixture densities only, leaving the draw width and protocols fixed."""
    target = dict(questions=questions, arms=arms, seeds=seeds, ordinals=ordinals)
    require(report["schema"] == "scripted68" and all(type(n) is int and n > 0 for n in target.values()),
            "expected positive integer counts and a scripted report")
    actual = report["shape"]
    def scaled(record, dimensions):
        numerator = denominator = 1
        for k in dimensions:
            numerator *= target[k]
            denominator *= actual[k]
        return {k:(record[k]*numerator + denominator-1)//denominator for k in FIELDS}
    # Distinguish a design shared across arms from per-policy and per-block material.
    factors = dict(design=("questions","seeds","ordinals"), roster=("arms","seeds"),
                   review=("arms","seeds"), plan=SCALE, manifest=SCALE)
    meta = {k:scaled(report["metadata"][k], d) for k,d in factors.items()}
    components = {k:scaled(report["components"][k], SCALE) for k in ("outer","supplement","export")}
    components["export_header"] = dict(report["components"]["export_header"])
    units = questions*arms*seeds*ordinals
    return dict(scope="Illustrative linear scaling of synthetic bytes, rounded up per component. "
                      "Neither a measured deployment size nor an upper bound. No new samples.",
                shape=dict(**target, readers_per_wave=actual["readers_per_wave"], paired_units=units,
                           blocks=2*units, assigned=7*actual["readers_per_wave"]*units),
                assumption="Scale outer, supplement, export blocks, plan and manifest by paired units. "
                           "Design is shared across arms. Roster and review scale by arm-seed pairs. "
                           "Use one packet header. Metadata scaling is approximate.",
                components=components, metadata=meta,
                totals=_totals(components["outer"], components["supplement"], add(*meta.values()),
                               components["export"], components["export_header"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in SCALE:
        parser.add_argument("--"+k, type=int, help="positive count, defaults to the rehearsal count")
    options = vars(parser.parse_args())
    if any(n is not None and n <= 0 for n in options.values()):
        parser.error("counts must be positive")
    report = measure()
    if any(n is not None for n in options.values()):
        args = {k:report["shape"][k] if value is None else value for k,value in options.items()}
        report["estimate"] = estimate(report, **args)
    print(json.dumps(report, sort_keys=True, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
