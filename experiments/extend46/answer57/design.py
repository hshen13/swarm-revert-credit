"""Blind source assignment for A13. No files, task text, labels, calls or outcomes.

Make ONE design before generation. Archive the canonical frame, random salt and
parameters independently. Pin commitment_sha256 before using the same plans for
every arm. Recompute design() with the archived inputs to audit the selection.
Pass blocks() one block at a time to answer56.paired. Concatenate records in
block order for answer56.score. Never replace a position after seeing activity.

Sampling unit is a potential (wave, reader) slot. Wave membership is determined
by the protocol, including slots after a potential stop. Inclusion probabilities
are design probabilities for a precommitted uniform salt and pseudorandom byte
stream. They do not describe the probability that an agent actually posts.
"""
from hashlib import sha256
from itertools import product
import json
import re


WIDTH = 16
WAVES = {"natural": 4, "fixed": 3}
ALGORITHM = "answer57/fisher-yates-sha256-v1"


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def digest(value):
    """Same canonical JSON convention as answer55 and answer56."""
    return sha256(_canonical(value)).hexdigest()


def _indices(values):
    _require(type(values) is list and values and
             all(type(i) is int and i >= 0 for i in values) and
             len(set(values)) == len(values), "expected distinct nonnegative indices")
    return sorted(values)


def _frame(frame):
    _require(type(frame) is list and frame, "empty or invalid question frame")
    _require(all(type(row) is dict and set(row) == {"question", "cluster"}
                 and all(type(i) is int and i >= 0 for i in row.values())
                 for row in frame), "only anonymous question and cluster indices allowed")
    _require(len({r["question"] for r in frame}) == len(frame), "repeated question")
    return sorted(frame, key=lambda r: r["question"])


def _bytes(salt, question, seed, ordinal, wave):
    # No cluster, protocol, arm or ordering term. Common waves share a draw.
    counter = 0
    while True:
        yield from sha256(_canonical(
            [ALGORITHM, salt, question, seed, ordinal, wave, counter])).digest()
        counter += 1


def _permutation(stream):
    readers = list(range(WIDTH))
    for n in range(WIDTH, 1, -1):
        # Reject an incomplete block to avoid bias for n not dividing 256.
        limit = 256 - 256 % n
        byte = next(stream)
        while byte >= limit:
            byte = next(stream)
        j = byte % n
        readers[n-1], readers[j] = readers[j], readers[n-1]
    return readers


def design(frame, *, salt, seeds, ordinals, readers_per_wave):
    """Generate plans, metadata and one binding commitment, without choosing a budget.

    frame: list of {question: int, cluster: int}, one row per anonymous question.
    seeds, ordinals: nonempty lists of distinct nonnegative indices. All questions
    use the entire Cartesian product. salt: externally fixed 32 random bytes as
    64 lowercase hex digits. readers_per_wave: integer 1..16; 16 is a census.
    """
    frame = _frame(frame)
    seeds, ordinals = _indices(seeds), _indices(ordinals)
    m = readers_per_wave
    _require(type(m) is int and 1 <= m <= WIDTH, "invalid reader budget")
    _require(type(salt) is str and re.fullmatch("[0-9a-f]{64}", salt),
             "supply a precommitted 32-byte random salt in lowercase hexadecimal")

    natural = []
    for row, seed, ordinal in product(frame, seeds, ordinals):
        for wave in range(1, WAVES["natural"] + 1):
            if m == WIDTH:
                selected = range(WIDTH)
            else:
                stream = _bytes(salt, row["question"], seed, ordinal, wave)
                selected = sorted(_permutation(stream)[:m])
            for reader in selected:
                natural.append(dict(question=row["question"], cluster=row["cluster"],
                                    seed=seed, rollout=ordinal, wave=wave, reader=reader, draw=0))
    plans = dict(natural=natural, fixed=[r.copy() for r in natural if r["wave"] <= WAVES["fixed"]])
    boards = len(frame) * len(seeds) * len(ordinals)
    metadata = dict(
        algorithm=ALGORITHM, salt_sha256=digest(salt), frame_sha256=digest(frame),
        seeds=seeds, ordinals=ordinals, questions=len(frame),
        support_clusters=len({r["cluster"] for r in frame}), boards=boards,
        width=WIDTH, readers_per_wave=m, census=(m == WIDTH),
        wave_counts=WAVES.copy(),
        possible_positions={k: boards*w*WIDTH for k, w in WAVES.items()},
        assigned_positions={k: len(v) for k, v in plans.items()},
        plan_sha256={k: digest(v) for k, v in plans.items()},
        inclusion=dict(
            units="Exact numerator and denominator for potential slots under uniform sampling.",
            single=[m, WIDTH],
            distinct_pair_same_board_wave=[m*(m-1), WIDTH*(WIDTH-1)],
            same_slot_across_arms_or_common_waves=[m, WIDTH],
            wave_four_fixed=[0, 1]),
        scope="All positions retained, including uncalled and unposted. "
              "Conditioning on a post changes the estimand.")
    return dict(plans=plans, metadata=metadata, commitment_sha256=digest(metadata))


def blocks(bundle, protocol, *, commitment_sha256):
    """Authenticate BOTH plans against an external pin before returning any board.

    The pin must come from a separately approved design, never the bundle under
    review. This checks integrity, not how the frame, budget or salt was chosen.
    Returned blocks are independent copies and preserve the whole-plan order.
    """
    _require(type(protocol) is str and protocol in WAVES, "unknown protocol")
    _require(type(bundle) is dict and set(bundle) == {"plans", "metadata", "commitment_sha256"}
             and type(commitment_sha256) is str and
             bundle["commitment_sha256"] == commitment_sha256, "wrong design commitment")
    meta, plans = bundle["metadata"], bundle["plans"]
    _require(type(meta) is dict and digest(meta) == commitment_sha256 and
             meta.get("algorithm") == ALGORITHM and meta.get("wave_counts") == WAVES,
             "changed design metadata")
    _require(type(plans) is dict and set(plans) == set(WAVES) and
             all(type(plan) is list and digest(plan) == meta["plan_sha256"][name]
                 for name, plan in plans.items()), "incomplete or altered plans")
    size = WAVES[protocol] * meta["readers_per_wave"]
    rows = plans[protocol]
    _require(len(rows) == size * meta["boards"], "incomplete board")
    return [[r.copy() for r in rows[i:i+size]] for i in range(0, len(rows), size)]
