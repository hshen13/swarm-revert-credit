"""Post hoc finite-sample communication bound. Python 3.10+, standard library.

Run python -B one_field.py DIRECTORY after the allocation builder has produced
DIRECTORY/data/{A,B,public}.jsonl and DIRECTORY/sealed/labels.jsonl.
This program only reads files. It prints aggregate checks, never private views.

Assume a codebook agreed in advance for the observed marginal support of each
sender at each inventory. No pairings, block IDs or target allocations enter
the matching. The allocator can distinguish the A and B report slots. This
construction gives a ceiling on this diagnostic, not a learned policy or a
guarantee on unseen valuations.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


PINS = {
    "data/A.jsonl": "da8ad3819830f3d5ccfe0b2cf6d2c51e66085fdea40908901e293a69b1dfd44c",
    "data/B.jsonl": "9aac28762b9309ee301aacbdbbee02b8d5858dfd0cd03cb85e49920e0c61a2dd",
    "data/public.jsonl": "e57ad3ca40d12487c4f460d6c2b814a6aa17cd98a0310bc57d26df607495cc4a",
    "sealed/labels.jsonl": "cb9c38a7c3e040802b1b2294226fc1574b031a089179c47eb6fc844b6916d779",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_rows(root, name):
    raw = (root / name).read_bytes()
    require(sha256(raw).hexdigest() == PINS[name], "Unexpected file digest for " + name)
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == 256 and {x["id"] for x in rows} == set(range(256)), "Case inventory")
    return rows


def private_view(row):
    return tuple(row["counts"]), tuple(row["values"])


def match(vectors, fields):
    """Inject the unordered set of vectors into truthful (field, value) pairs."""
    inverse = {}

    def augment(v, seen):
        for j in fields:
            msg = (j, v[j])
            if msg in seen:
                continue
            seen.add(msg)
            if msg not in inverse or augment(inverse[msg], seen):
                inverse[msg] = v
                return True
        return False

    for v in sorted(vectors):
        require(augment(v, set()), "No matching covers this marginal support")
    require(len(inverse) == len(vectors) and set(inverse.values()) == vectors, "Incomplete code")
    require(all(j in fields and v[j] == y for (j, y), v in inverse.items()), "Untruthful message")
    return inverse


def codebooks(marginals, fields):
    # Both senders can use the same function of (stock, own values), since
    # the selected supports of their complete private observations are disjoint.
    encode = {}
    decode = {"A": {}, "B": {}}
    for role in ("A", "B"):
        by_stock = defaultdict(set)
        for stock, v in marginals[role]:
            by_stock[stock].add(v)
        require(len(by_stock) == 20, "Unexpected stock count")
        for stock, vectors in by_stock.items():
            inverse = match(vectors, fields)
            for (j, y), v in inverse.items():
                require((stock, v) not in encode, "Private view shared between sender roles")
                encode[stock, v] = j
                decode[role][stock, (j, y)] = v
    require(len(encode) == 256 and all(len(d) == 128 for d in decode.values()), "Codebook size")
    return encode, decode


def report(stock, own, encode):
    j = encode[stock, own]
    return j, own[j]


def allocate(stock, msg_a, msg_b, decode):
    a = decode["A"][stock, msg_a]
    b = decode["B"][stock, msg_b]
    best = -1
    for x in product(*(range(n + 1) for n in stock)):
        score = (sum(q * u for q, u in zip(x, a, strict=True)) *
                 sum((n - q) * u for n, q, u in zip(stock, x, b, strict=True)))
        if score > best:
            best, winner, ties = score, x, 1
        elif score == best:
            ties += 1
    require(ties == 1, "Ambiguous optimum")
    return winner, best


def replay(root, alphabet):
    observations = {role: read_rows(root, "data/" + role + ".jsonl") for role in ("A", "B")}
    marginals = {}
    for role, rows in observations.items():
        counts = Counter(map(private_view, rows))
        require(len(counts) == 128 and set(counts.values()) == {2}, "Unexpected private reuse")
        marginals[role] = set(counts)
    encode, decode = codebooks(marginals, tuple("XYZ".index(s) for s in alphabet))

    # Transport IDs join the reports after encoding. They never enter either policy.
    inbox = {"A": {}, "B": {}}
    for role, rows in observations.items():
        for row in rows:
            stock, v = private_view(row)
            msg = report(stock, v, encode)
            require(decode[role][stock, msg] == v, "Lossy decoding")
            inbox[role][row["id"]] = msg
    decisions = {}
    transcripts = set()
    for row in read_rows(root, "data/public.jsonl"):
        i = row["id"]
        visible = tuple(row["counts"]), inbox["A"][i], inbox["B"][i]
        transcripts.add(visible)
        decisions[i] = allocate(*visible, decode)
    require(len(transcripts) == len(decisions) == 256, "Report collision")

    # Compare to the sealed optima only after the decisions are complete.
    correct = Counter()
    for row in read_rows(root, "sealed/labels.jsonl"):
        x, score = decisions[row["id"]]
        require(x == tuple(row["optimal"]) and score == row["product"], "Incorrect decision")
        correct[row["block"]] += 1
    require(len(correct) == 64 and set(correct.values()) == {4}, "Block verification failed")
    return dict(allowed_fields=alphabet, graphs=40, covered_views_by_sender=[128, 128],
                distinct_transcripts=len(transcripts), exact=sum(correct.values()),
                cases=len(decisions), perfect_blocks=len(correct))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for alphabet in ("XYZ", "XZ"):
        print(json.dumps(replay(args.directory, alphabet), sort_keys=True))
