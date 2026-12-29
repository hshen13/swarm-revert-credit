"""Build a deterministic cooperative allocation diagnostic from public self-play contexts.

Python 3.10+, standard library only. Never pass sealed files, join IDs, or the
other role's values to a reporting agent. The receiver sees counts and messages.
"""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "selfplay.txt"
SOURCE_SHA = "05b7d66c309617f0f1a5562ab8c1d2de933e712a4c8419fd924f4a2c899ab3aa"
REVISION = "bbb93bbf00f69fced75d5c0d22e855bda07c9b78"
REPO = "https://github.com/facebookresearch/end-to-end-negotiator"
URL = f"https://raw.githubusercontent.com/facebookresearch/end-to-end-negotiator/{REVISION}/src/data/negotiate/selfplay.txt"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(buf):
    return sha256(buf).hexdigest()


def json_line(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def source_pairs(raw):
    require(digest(raw) == SOURCE_SHA, "Wrong selfplay.txt digest. Do not normalize line endings.")
    lines = [tuple(map(int, line.split())) for line in raw.splitlines()]
    require(len(lines) == 8172, "Unexpected source length")
    edges = defaultdict(dict)
    for i in range(0, len(lines), 2):
        x, y = lines[i:i+2]
        c, a, b = x[::2], x[1::2], y[1::2]
        require(len(x) == len(y) == 6 and c == y[::2], "Malformed pair")
        require(min(c) > 0 and 5 <= sum(c) <= 7 and min(a+b) >= 0, "Bad amounts")
        require(all(u+v > 0 for u,v in zip(a,b)) and any(u*v > 0 for u,v in zip(a,b)),
                "Missing value or no competing interest")
        for side in (a, b):
            require(sum(n*v for n,v in zip(c, side)) == 10, "Invalid utility scale")
        require((a, b) not in edges[c], "Duplicate ordered source pair")
        edges[c][a, b] = i+1  # A is on this one-based line, B on the next.
    return edges


def optimum(c, a, b):
    """Integer welfare product, zero disagreement utility. Reject ties."""
    best, result = -1, None
    for x in product(*(range(n+1) for n in c)):
        ua = sum(q*v for q,v in zip(x,a))
        ub = sum((n-q)*v for n,q,v in zip(c,x,b))
        score = ua*ub
        if score > best:
            best, result = score, (x, ua, ub, score)
        elif score == best:
            result = None
    return result


def rectangles(unique):
    """Four observed directed pairs, distinct private types and distinct actions."""
    partners = defaultdict(set)
    for a,b in unique:
        partners[a].add(b)
    for a0,a1 in combinations(sorted(partners), 2):
        for b0,b1 in combinations(sorted(partners[a0] & partners[a1]), 2):
            quad = a0,a1,b0,b1
            if len(set(quad)) == 4 and len({unique[e][0] for e in product(quad[:2], quad[2:])}) == 4:
                yield quad


def pack(c, candidates):
    """Maximum number of disjoint four-type rectangles, within one inventory.

    Each rectangle occupies its four (inventory, valuation) observations across
    both roles. Orientations using the same four vertices cannot affect packing
    size. Greedy tie-breaking applies only to equal vertex sets or equal optima.
    """
    def priority(quad):
        return sha256(repr((c, quad)).encode("ascii")).digest()

    vertices = sorted({v for q in candidates for v in q})
    bit = {v: 1 << i for i,v in enumerate(vertices)}
    chosen = {}
    for quad in sorted(candidates, key=priority):
        chosen.setdefault(sum(bit[v] for v in quad), quad)
    choices = {v: [e for e in chosen if e & v] for v in bit.values()}

    @lru_cache(maxsize=None)
    def best(left):
        # Every feasible packing either skips the pivot or uses exactly one
        # edge touching it. The cardinality bound only prunes non-improvements.
        bound = left.bit_count() // 4
        if not bound:
            return ()
        pivot, allowed = None, None
        for v, edges in choices.items():
            if left & v:
                avail = [e for e in edges if e & left == e]
                if not avail:
                    return best(left ^ v)
                if allowed is None or len(avail) < len(allowed):
                    pivot, allowed = v, avail
        winner = ()
        for e in allowed:
            option = (chosen[e],) + best(left ^ e)
            if len(option) > len(winner):
                winner = option
            if len(winner) == bound:
                return winner
        if (left.bit_count() - 1) // 4 > len(winner):
            skipped = best(left ^ pivot)
            if len(skipped) > len(winner):
                winner = skipped
        return winner

    return best(sum(bit.values())), len(chosen)


def build(raw):
    edges = source_pairs(raw)
    stats, cases = [], []
    block = 0
    for c, source in sorted(edges.items()):
        unique = {k: value for k in source if (value := optimum(c,*k)) is not None}
        candidates = list(rectangles(unique))
        allocation, distinct = pack(c, candidates)
        stats.append(dict(counts=c, source_pairs=len(source), unique_maximum=len(unique),
                          candidate_blocks=len(candidates), vertex_sets=distinct, packed=len(allocation)))
        for quad in allocation:
            for cell, (a, b) in enumerate(product(quad[:2], quad[2:])):
                x, ua, ub, score = unique[a, b]
                cases.append(dict(block=block, cell=cell, counts=c, a=a, b=b, optimal=x,
                                  u_a=ua, u_b=ub, product=score, source_line=source[a,b]))
            block += 1
    require(block == 64 and len(cases) == 256, "Unexpected packing size")
    require(len({(r["counts"],v) for r in cases for v in (r["a"],r["b"])}) == 256,
            "Private observation repeated across blocks")
    require(len({r["source_line"] for r in cases}) == 256, "Repeated scenario")
    # Remove block, cell and source order from transport IDs. No model sees IDs.
    cases.sort(key=lambda r: digest(f"team/transport/v1/{r['block']}/{r['cell']}".encode("ascii")))
    records = {"data/public.jsonl": [], "data/A.jsonl": [], "data/B.jsonl": [], "sealed/labels.jsonl": []}
    for i, row in enumerate(cases):
        common = dict(id=i, counts=row["counts"])
        records["data/public.jsonl"].append(common)
        for role in ("A", "B"):
            records[f"data/{role}.jsonl"].append(dict(**common, values=row[role.lower()]))
        records["sealed/labels.jsonl"].append(dict(id=i, **row))
    files = {name: b"".join(map(json_line, rows)) for name,rows in records.items()}
    meta = dict(
        source=URL, revision=REVISION, source_sha256=SOURCE_SHA,
        reference="Lewis et al. (2017), https://aclanthology.org/D17-1259/",
        license=REPO + "/blob/" + REVISION + "/LICENSE",
        modification="Select complete observed context rectangles and replace bargaining with cooperative allocation.",
        objective="Maximize the product of the two integer utilities. optimal is A's quantity vector.",
        order=["books", "hats", "balls"], source_line="A: one-based. B: next line.",
        cells=["A0 B0", "A0 B1", "A1 B0", "A1 B1"], blocks=block, cases=len(cases),
        source_ordered=len(raw.splitlines())//2,
        source_unordered=sum(len({frozenset(pair) for pair in d}) for d in edges.values()),
        recombined_pairs=0, inventory_summary=stats,
        file_sha256={path: digest(buf) for path,buf in files.items()})
    files["sealed/manifest.json"] = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode("ascii")
    return files


def materialize(files):
    # No overwriting of source material or conflicting existing outputs.
    for name, buf in files.items():
        dst = ROOT / name
        require(not dst.is_symlink() and not dst.parent.is_symlink(), "Symlink in output path")
        if dst.exists():
            require(dst.read_bytes() == buf, "Unexpected existing file: " + name)
    for name, buf in files.items():
        dst = ROOT / name
        dst.parent.mkdir(exist_ok=True)
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(buf)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Usage: python -B build.py")
    payload = build(SOURCE.read_bytes())
    materialize(payload)
    print("Built or matched 64 disjoint blocks from 256 original context pairs.")
    for name, content in payload.items():
        print(digest(content), name)
