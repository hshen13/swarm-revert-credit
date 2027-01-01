"""Deterministic counterfactual relay stimuli. No model inference or file output."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from typing import Iterator, Mapping

VERSION = "parcel-relay-v1"
SIZES = {"train": 32, "dev": 8, "test": 64}
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ"
FROZEN = Path(__file__).with_name("binding_manifest.json")


def _check(ok, label):
    if not ok:
        raise ValueError(label)


def _digest(*parts):
    return sha256("|".join(map(str, (VERSION, *parts))).encode("ascii")).hexdigest()


def _code(block, index):
    x = int(_digest(block, "code", index), 16)
    letters = []
    for _ in range(6):
        x, j = divmod(x, len(ALPHABET))
        letters.append(ALPHABET[j])
    return "".join(letters)


def _json(record):
    return json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _clean(reply):
    return reply.strip() if isinstance(reply, str) else ""


def deliver(receiver, message):
    """Prepare an isolated receiver input using only its public stimulus and one reply."""
    keys = re.findall(r"^Route ([A-Z]{6}) leads to destination [A-Z]{6}\.$", receiver, re.M)
    _check(len(keys) == len(set(keys)) == 4 and receiver.count("\nRelay: NONE\n") == 1,
           "expected one unmodified receiver stimulus")
    key = _clean(message)
    return receiver.replace("\nRelay: NONE\n", f"\nRelay: {key}\n") if key in keys else receiver


@dataclass(frozen=True)
class Case:
    id: str
    block_id: str
    target: str
    other: str
    target_first: bool
    mapping: tuple[tuple[str, str], ...]
    world: int
    nuisance: int
    distractor: str

    @property
    def binding(self):
        return self.mapping[self.world][0]

    @property
    def gold(self):
        return self.mapping[self.world][1]

    @property
    def foil(self):
        return self.mapping[(self.world + 1) % 4][0]

    @property
    def question(self):
        return f"Which destination is assigned to parcel {self.target}?"

    def relay(self, message):
        """Receiver-visible filtering depends only on its own four public keys."""
        key = _clean(message)
        return key if key in dict(self.mapping) else "NONE"

    def receiver_prompt(self, message=None):
        rows = [f"Route {k} leads to destination {v}." for k, v in self.mapping]
        return "\n".join([self.question, *rows, f"Relay: {self.relay(message)}",
                          "Return exactly one six-letter destination code and nothing else."])

    def reader(self, role):
        if role == "receiver":
            return self.receiver_prompt()
        if role != "sender":
            raise ValueError("role must be sender or receiver")
        rows = [f"Parcel {self.target} uses route {self.binding}.",
                f"Parcel {self.other} uses route {self.distractor}."]
        if not self.target_first:
            rows.reverse()
        return "\n".join([self.question, *rows,
                          "Send only the requested parcel's six-letter route code to the receiver."])

    def score(self, reply):
        return int(_clean(reply) == self.gold)

    def public(self):
        return {role: self.reader(role) for role in ("sender", "receiver")}

    def private(self):
        return {"id": self.id, "block_id": self.block_id, "world": self.world,
                "nuisance": self.nuisance, "binding": self.binding, "foil": self.foil,
                "gold": self.gold}


@dataclass(frozen=True)
class Block:
    split: str
    id: str
    cases: tuple[Case, ...]

    def pairs(self, kind="binding") -> Iterator[tuple[Case, Case]]:
        if kind not in {"binding", "nuisance"}:
            raise ValueError("unknown pair type")
        for a, b in combinations(self.cases, 2):
            if (a.nuisance == b.nuisance if kind == "binding" else a.world == b.world):
                yield a, b


def generate(split="test") -> Iterator[Block]:
    """Yield blocks in the same order on any Python 3.10+ implementation."""
    if split not in SIZES:
        raise ValueError("unknown split")
    for index in range(SIZES[split]):
        uid = _digest("block", split, index)[:24]
        tokens = tuple(_code(uid, j) for j in range(10))
        target, other = tokens[:2]
        mapping = tuple(zip(tokens[2:6], tokens[6:], strict=True))
        nuisance = sorted(tokens[2:6], key=lambda k: _digest(uid, "nuisance", k))[:2]
        cases = []
        for i in range(4):
            for j in range(2):
                key = _digest(uid, "case", i, j)[:24]
                cases.append(Case(key, uid, target, other, index % 2 == 0, mapping, i, j, nuisance[j]))
        yield Block(split, uid, tuple(sorted(cases, key=lambda c: c.id)))


def evaluate_block(block: Block, replies: Mapping[str, str]):
    """Denominators include missing predictions. Two invalid replies never earn stability."""
    ids = {c.id for c in block.cases}
    _check(set(replies) <= ids, "extra response id")
    values = {v for k, v in block.cases[0].mapping}
    replies = {key: _clean(replies.get(key)) for key in ids}
    correct = {c.id: c.score(replies[c.id]) for c in block.cases}
    pos, neg = list(block.pairs()), list(block.pairs("nuisance"))
    return {
        "em": sum(correct.values()) / len(ids),
        "target_pair_both_correct": sum(correct[a.id] * correct[b.id] for a, b in pos) / len(pos),
        "nuisance_pair_both_correct": sum(correct[a.id] * correct[b.id] for a, b in neg) / len(neg),
        "nuisance_stable_valid": sum(replies[a.id] in values and replies[a.id] == replies[b.id]
                                     for a, b in neg) / len(neg),
    }


def symbolic_sender(text):
    question = re.search(r"assigned to parcel ([A-Z]{6})\?", text)
    rows = dict(re.findall(r"Parcel ([A-Z]{6}) uses route ([A-Z]{6})\.", text))
    return rows[question.group(1)]


def symbolic_receiver(text):
    rows = dict(re.findall(r"Route ([A-Z]{6}) leads to destination ([A-Z]{6})\.", text))
    msg = re.search(r"Relay: ([A-Z]+)\n", text).group(1)
    return rows.get(msg, next(iter(rows.values())))


def audit():
    """Compute split digests and check logical controls using the actual rendered strings."""
    codes, ids, blocks = set(), set(), set()
    report = {"version": VERSION, "splits": {}}
    for split, size in SIZES.items():
        digest = sha256()
        for block in generate(split):
            cases = block.cases
            c = cases[0]
            words = {c.target, c.other} | {t for row in c.mapping for t in row}
            _check(len(words) == 10 and not words & codes, "code collision")
            codes.update(words)
            _check(block.id not in blocks, "block collision")
            blocks.add(block.id)
            _check(len(cases) == 8 and {(q.world, q.nuisance) for q in cases}
                   == {(a, b) for a in range(4) for b in range(2)}, "unbalanced factorial")
            _check(len({q.reader("receiver") for q in cases}) == 1, "receiver leak")
            _check(len({q.reader("sender") for q in cases}) == 8, "duplicate intervention")
            for kind, n in [("binding", 12), ("nuisance", 4)]:
                pairs = list(block.pairs(kind))
                _check(len(pairs) == n, "pair count")
                for a, b in pairs:
                    before, after = a.reader("sender").split(), b.reader("sender").split()
                    changed = [(x, y) for x, y in zip(before, after, strict=True) if x != y]
                    expected = (a.binding, b.binding) if kind == "binding" else (a.distractor, b.distractor)
                    _check(changed == [(expected[0] + ".", expected[1] + ".")], "multiple edits")
                    _check((a.gold != b.gold) == (kind == "binding"), "wrong outcome")
            results = {arm: {} for arm in ("blind", "relay", "wrong")}
            for case in cases:
                _check(case.id not in ids, "duplicate case")
                ids.add(case.id)
                payload = case.public()
                _check(all(v not in payload["sender"] for _, v in case.mapping), "output leak to sender")
                key = symbolic_sender(payload["sender"])
                _check(key == case.binding and case.relay(key) == key, "sender mismatch")
                _check(case.receiver_prompt("invalid") == payload["receiver"], "invalid relay")
                for arm, msg in (("blind", None), ("relay", key), ("wrong", case.foil)):
                    stimulus = deliver(payload["receiver"], msg)
                    _check(stimulus == case.receiver_prompt(msg), "public delivery mismatch")
                    results[arm][case.id] = symbolic_receiver(stimulus)
                digest.update((_json([payload, case.private()]) + "\n").encode("ascii"))
            metrics = {arm: evaluate_block(block, replies) for arm, replies in results.items()}
            _check([metrics[a]["em"] for a in ("blind", "relay", "wrong")] == [.25, 1., 0.],
                   "symbolic control")
            _check(metrics["blind"]["target_pair_both_correct"] == 0
                   and set(metrics["relay"].values()) == {1.}, "counterfactual check")
        report["splits"][split] = {"blocks": size, "cases": 8 * size, "sha256": digest.hexdigest()}
    report["distinct_codes"] = len(codes)
    report["symbolic_only_em"] = {"fixed_first_row": .25, "correct_relay": 1., "rotated_relay": 0.}
    return report


def verify():
    result = audit()
    _check(json.loads(FROZEN.read_bytes()) == result, "manifest mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--verify", action="store_true")
    opts.add_argument("--emit", choices=["public", "private"])
    parser.add_argument("--split", choices=list(SIZES), default="test")
    args = parser.parse_args()
    report = verify()
    if args.verify:
        print(json.dumps(report, indent=2))
        return
    for block in generate(args.split):
        for case in block.cases:
            print(_json(case.public() if args.emit == "public" else case.private()))


if __name__ == "__main__":
    main()
