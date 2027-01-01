"""Independent CPU checks for the public contexts, selected blocks and role views.

No imports from the builder, no model calls and no data writes. Python 3.10+.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent
SOURCE_DIGEST = "05b7d66c309617f0f1a5562ab8c1d2de933e712a4c8419fd924f4a2c899ab3aa"
LABEL_DIGEST = "cb9c38a7c3e040802b1b2294226fc1574b031a089179c47eb6fc844b6916d779"


def require(cond, why):
    if not cond:
        raise ValueError(why)


def read_source():
    raw = (ROOT / "selfplay.txt").read_bytes()
    require(sha256(raw).hexdigest() == SOURCE_DIGEST, "Source digest")
    lines = raw.decode("ascii").splitlines()
    require(len(lines) == 8172, "Source line count")
    grouped = defaultdict(dict)
    for i in range(0, len(lines), 2):
        q1,p1,q2,p2,q3,p3 = map(int, lines[i].split())
        t1,w1,t2,w2,t3,w3 = map(int, lines[i+1].split())
        c, a, b = (q1,q2,q3), (p1,p2,p3), (w1,w2,w3)
        require(c == (t1,t2,t3) and min(c) > 0 and sum(c) in (5,6,7), "Inventory")
        require(p1*q1+p2*q2+p3*q3 == w1*t1+w2*t2+w3*t3 == 10, "Utility scale")
        require(min(a+b) >= 0 and min(u+v for u,v in zip(a,b)) > 0 and
                max(u*v for u,v in zip(a,b)) > 0, "Missing value or competition")
        require((a,b) not in grouped[c], "Repeated original scenario")
        grouped[c][a,b] = i+1
    return grouped


@lru_cache(None)
def inventory(c):
    # Assign each physical unit to A or B, then collapse equivalent outcomes.
    items = tuple(j for j, n in enumerate(c) for _ in range(n))
    possible = set()
    for owners in product((0,1), repeat=len(items)):
        x = [0,0,0]
        for item, owner in zip(items,owners):
            x[item] += owner
        possible.add(tuple(x))
    return sorted(possible)


@lru_cache(None)
def oracle(c,a,b):
    scores = []
    for x in inventory(c):
        u = x[0]*a[0] + x[1]*a[1] + x[2]*a[2]
        v = (c[0]-x[0])*b[0] + (c[1]-x[1])*b[1] + (c[2]-x[2])*b[2]
        scores.append((u*v, u, v, x))
    best = max(row[0] for row in scores)
    maximizers = [row for row in scores if row[0] == best]
    return maximizers[0] if len(maximizers) == 1 else None


def independent_candidates(c, source):
    # Diagonal pairs determine a rectangle. Keep exactly one diagonal orientation.
    winners = {edge: row[3] for edge in source if (row := oracle(c, *edge))}
    candidates = []
    for (a,b), (p,q) in combinations(sorted(winners), 2):
        if a >= p or b >= q or (a,q) not in winners or (p,b) not in winners:
            continue
        if len({a,b,p,q}) == 4 and len({winners[a,b],winners[p,q],winners[a,q],winners[p,b]}) == 4:
            candidates.append(frozenset((a,b,p,q)))
    return len(winners), len(candidates), set(candidates)


def exceeds_witness(edges, size):
    # Independent feasibility search for a larger packing using a static vertex
    # order. Every packing either omits the first remaining vertex or assigns
    # it one of its still available incident edges.
    frequency = Counter(v for edge in edges for v in edge)
    positions = sorted(frequency, key=lambda v: (frequency[v], v))
    bit = {v: 1 << i for i,v in enumerate(positions)}
    incident = defaultdict(list)
    for edge in edges:
        code = sum(bit[v] for v in edge)
        for v in edge:
            incident[bit[v]].append(code)

    @lru_cache(None)
    def can_fit(mask, need):
        if not need:
            return True
        if mask.bit_count() < 4*need:
            return False
        first = mask & -mask
        if can_fit(mask ^ first, need):
            return True
        for code in incident[first]:
            if code & mask == code and can_fit(mask ^ code, need-1):
                return True
        return False

    return can_fit(sum(bit.values()), size + 1)


def read_records(name):
    raw = (ROOT / name).read_bytes()
    records = [json.loads(x) for x in raw.splitlines()]
    canonical = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                        for r in records).encode("ascii")
    require(raw == canonical, "Unexpected bytes or duplicate JSON fields")
    return records


def is_vec(v):
    return type(v) is list and len(v) == 3 and all(type(i) is int for i in v)


def audit(public, left, right, labels, source):
    blocks, repeated, undirected = defaultdict(dict), defaultdict(list), set()
    required = set("id block cell counts a b optimal u_a u_b product source_line".split())
    visible = {"counts", "id"}
    for rows, fields in ((public,visible), (left,visible|{"values"}),
                         (right,visible|{"values"}), (labels,required)):
        require(len(rows) == 256, "Wrong number of cases")
        for i,row in enumerate(rows):
            require(set(row) == fields, "Unexpected field")
            require(type(row["id"]) is int and row["id"] == i, "Bad or repeated join ID")
            require(is_vec(row["counts"]), "Counts payload")
            if "values" in row:
                require(is_vec(row["values"]), "Values payload")
    for pub, va, vb, gold in zip(public,left,right,labels,strict=True):
        require(pub["counts"] == va["counts"] == vb["counts"] == gold["counts"], "Inventory mismatch")
        require(va["values"] == gold["a"] and vb["values"] == gold["b"], "Private values mismatch")
        require(all(is_vec(gold[k]) for k in ("a","b","optimal")), "Malformed label vector")
        require(all(type(gold[k]) is int for k in required-{"a","b","optimal","counts"}), "Noninteger label")
        c,a,b = tuple(pub["counts"]),tuple(va["values"]),tuple(vb["values"])
        require(source.get(c,{}).get((a,b)) == gold["source_line"], "Unobserved pair or bad source line")
        marker = (c, frozenset((a,b)))
        require(marker not in undirected, "Repeated or reversed context")
        undirected.add(marker)
        winner = oracle(c,a,b)
        require(winner == (gold["product"],gold["u_a"],gold["u_b"],tuple(gold["optimal"])),
                "Bad or nonunique maximizing allocation")
        block, cell = gold["block"],gold["cell"]
        require(cell not in blocks[block], "Duplicate cell")
        blocks[block][cell] = (c,a,b,winner[3])
        repeated[c,a].append((block,"A"))
        repeated[c,b].append((block,"B"))
    require(set(blocks) == set(range(64)), "Block identifiers")
    for block in blocks.values():
        require(set(block) == set(range(4)), "Incomplete block")
        counts, a, b, y = zip(*(block[i] for i in range(4)))
        require(len(set(counts)) == 1 and len(set(y)) == 4, "Inventory or target not matched")
        require(a[0] == a[1] < a[2] == a[3] and b[0] == b[2] < b[1] == b[3],
                "Not a complete two-by-two private-information design")
        require(len(set(a+b)) == 4, "Same role view reused")
    require(len(repeated) == 256 and all(len(uses) == 2 and uses[0] == uses[1]
                                        for uses in repeated.values()), "Private view crosses block or role")
    return blocks


def optimal_hits(blocks, known):
    by_view = defaultdict(Counter)
    for block in blocks.values():
        for row in block.values():
            by_view[tuple(row[i] for i in known)][row[3]] += 1
    return sum(max(freq.values()) for freq in by_view.values())


class TeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = read_source()
        cls.paths = ("data/public.jsonl","data/A.jsonl","data/B.jsonl","sealed/labels.jsonl")
        cls.bundle = [read_records(path) for path in cls.paths]
        cls.blocks = audit(*cls.bundle, cls.source)
        cls.manifest = json.loads((ROOT / "sealed/manifest.json").read_bytes())

    def test_source_and_receipts(self):
        m = self.manifest
        self.assertEqual(sha256((ROOT / self.paths[-1]).read_bytes()).hexdigest(), LABEL_DIGEST)
        self.assertEqual(m["file_sha256"], {p:sha256((ROOT / p).read_bytes()).hexdigest() for p in self.paths})
        self.assertEqual(m["source_sha256"], SOURCE_DIGEST)
        self.assertEqual(len(self.source), 20)
        self.assertEqual(sum(len(d) for d in self.source.values()), m["source_ordered"])
        self.assertEqual(sum(len({tuple(sorted(k)) for k in d}) for d in self.source.values()), 2215)
        self.assertEqual((m["source_ordered"], m["source_unordered"], m["recombined_pairs"]), (4086,2215,0))

    def test_maximum_by_inventory(self):
        ledger = {tuple(row["counts"]):row for row in self.manifest["inventory_summary"]}
        used = Counter(block[0][0] for block in self.blocks.values())
        self.assertEqual(set(ledger), set(self.source))
        totals = Counter()
        for c, source in self.source.items():
            winners, raw, sets = independent_candidates(c, source)
            self.assertFalse(exceeds_witness(sets, used[c]), c)
            rec = ledger[c]
            self.assertEqual((len(source),winners,raw,len(sets),used[c]),
                             tuple(rec[k] for k in ("source_pairs","unique_maximum","candidate_blocks",
                                                    "vertex_sets","packed")))
            totals.update(winners=winners,candidates=raw,sets=len(sets),blocks=used[c])
        self.assertEqual(totals, dict(winners=3625,candidates=12375,sets=6210,blocks=64))

    def test_information_bounds(self):
        # Count exact solutions possible with optimal deterministic choices per
        # indistinguishable view. Seeds independent of hidden types cannot improve these ceilings.
        for i, block in self.blocks.items():
            for known, hits in (((0,),1), ((0,1),2), ((0,2),2), ((0,1,2),4)):
                self.assertEqual(optimal_hits({i:block}, known), hits)
        self.assertEqual([optimal_hits(self.blocks, keys) for keys in
                          [(0,), (0,1), (0,2), (0,1,2)]], [55,128,128,256])

    def test_negative_controls(self):
        bad = ((0,"optimal",[1,2,3]),(1,"b",[1,1,1]),(2,"source_line",13),
               (1,"values",[1,2,False]),(0,"id",1),(1,"counts",[88,88,88]),
               (2,"values",[99,99,99]),(3,"source_line",0),(3,"optimal",[0,0,0]),
               (3,"block",-1),(3,"cell",7),(3,"product",-1))
        for stream, key, value in bad:
            with self.subTest(stream=stream, key=key):
                bundle = deepcopy(self.bundle)
                bundle[stream][0][key] = value
                with self.assertRaises(ValueError):
                    audit(*bundle, self.source)
        bundle = deepcopy(self.bundle)
        for records in bundle:
            records[1] = dict(records[0], id=1)
        with self.assertRaisesRegex(ValueError, "Repeated or reversed"):
            audit(*bundle, self.source)

    def test_tie_and_incomplete_rectangle(self):
        self.assertIsNone(oracle((1,1,1), (1,1,1), (1,1,1)))
        c = (1,1,3)
        edges = [((0,4,2),(1,0,3)), ((0,4,2),(4,6,0)),
                 ((0,7,1),(1,0,3)), ((0,7,1),(4,6,0))]
        self.assertEqual(independent_candidates(c, edges)[1], 1)
        for missing in range(4):
            self.assertEqual(independent_candidates(c, edges[:missing]+edges[missing+1:])[1], 0)


if __name__ == "__main__":
    unittest.main()
