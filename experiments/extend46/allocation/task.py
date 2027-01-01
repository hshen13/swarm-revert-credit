"""Synthetic two-stage private allocation. Standard library only. No model calls."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, product
from random import Random
import argparse
import json
from pathlib import Path

SIDES = ("A", "B")
MODES = ("sole", "alternate", "duplicate", "adaptive")
SPLITS = ("train", "dev", "held")
N_BLOCKS = (32, 16, 16)
VERSION = "two-stage-allocation-v1"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def stable(obj):
    return sha256(json.dumps([VERSION, obj], separators=(",", ":")).encode()).hexdigest()


def feasible(c):
    return product(*(range(n+1) for n in c))


def value(c, a, b, x):
    # Product of utilities for x delivered to A and c-x to B.
    left = x[0]*a[0] + x[1]*a[1] + x[2]*a[2]
    right = (c[0]-x[0])*b[0] + (c[1]-x[1])*b[1] + (c[2]-x[2])*b[2]
    return left*right


@lru_cache(maxsize=None)
def solve(c, a, b):
    """Lexicographically first optimum and number of maximizers."""
    best, count, action = -1, 0, None
    for x in feasible(c):
        y = value(c, a, b, x)
        if y > best:
            best, count, action = y, 1, x
        elif y == best:
            count += 1
    return action, count


@dataclass(frozen=True)
class World:
    stock: tuple
    route: tuple   # Two private local routing observations, one per side.
    ledgers: tuple # Two private local lookup tables, one per side.


def truth(w):
    return tuple(ledger[slot] for ledger,slot in zip(w.ledgers,w.route,strict=True))


def gold(w):
    action, count = solve(w.stock,*truth(w))
    check(count == 1, "ambiguous optimum")
    return action


def create_block(c):
    # Uniform proposal from four distinct tuples followed by structural selection.
    # No rollout, policy action or observed model prediction enters selection.
    rng = Random(int(stable(["ledger", c]),16))
    pool = list(product(range(1,8), repeat=3))
    for _ in range(2000):
        a0,a1,b0,b1 = rng.sample(pool,4)
        options = [solve(c,a,b) for a,b in product((a0,a1),(b0,b1))]
        if len({x for x,n in options if n==1}) == 4:
            break
    else:
        raise RuntimeError("Could not form a complete block")
    # Balance all combinations of the two private ledgers and both routing choices.
    # An observed slot alone gives no information about its hidden value.
    return tuple(World(c,(i,j),(A,B)) for A,B,i,j in product(
        ((a0,a1),(a1,a0)),((b0,b1),(b1,b0)),range(2),range(2)))


def generate():
    # One stock per block. No stock, even under relabelling of goods, crosses splits.
    allowed = [c for c in combinations_with_replacement(range(1,9),3) if 9<=sum(c)<=16]
    stocks = sorted(allowed, key=lambda c:stable(["stock",c]))[:sum(N_BLOCKS)]
    check(len(stocks) == sum(N_BLOCKS), "too few distinct stocks")
    cursor, out = 0, {}
    for name,n in zip(SPLITS,N_BLOCKS,strict=True):
        out[name] = [create_block(c) for c in stocks[cursor:cursor+n]]
        cursor += n
    return out


@dataclass(frozen=True)
class Post:
    author: str
    side: int
    token: str
    origin: str


@dataclass(frozen=True)
class Report:
    side: int
    valuation: tuple
    triggers: tuple


def routes(side, selected, mode):
    """Each sender reports a ticket for one slot. No access to private values."""
    check(side in (0,1) and selected in (0,1) and mode in MODES, "bad routing action")
    key = SIDES[side]
    primary = Post(key+"-main",side,key+"."+str(selected),"front")
    if mode == "sole":
        return (primary,)
    if mode == "alternate":
        # Same record identified by a distinct accepted alias.
        backup = Post(key+"-other",side,key+".alias."+str(selected),"second")
    elif mode == "duplicate":
        # Same origin and value, so the later write is rejected.
        backup = Post(key+"-other",side,primary.token,primary.origin)
    else:
        # Triggers the same clerk, who will read the default row if the main ticket is gone.
        backup = Post(key+"-other",side,key+".default","second")
    return primary,backup


def accept(attempts):
    seen, kept = set(), []
    for post in attempts:
        key = (post.origin,post.token)
        if key not in seen:
            kept.append(post)
            seen.add(key)
    return tuple(kept)


def clerk(side, ledger, board):
    """Both slots can be read by this clerk. It sees no routing observation."""
    key = SIDES[side]
    lookup = {key+"."+str(i):i for i in range(2)}
    lookup.update({key+".alias."+str(i):i for i in range(2)})
    lookup[key+".default"] = 0
    eligible = tuple(p for p in board if p.token in lookup)
    if not eligible:
        return None
    slot = lookup[eligible[0].token]
    return Report(side,ledger[slot],tuple(p.author for p in eligible))


def rerun(attempts, ledgers, removed=None):
    """Behavioral deletion oracle. Remove a single raw attempt, then recompute both stages."""
    posts = accept(p for p in attempts if p.author != removed)
    reports = tuple(r for i in range(2) if (r := clerk(i,ledgers[i],posts)) is not None)
    return posts,reports


def edit(board, removed, method):
    """Retain surviving reports verbatim. The graph contains one edge layer."""
    posts,reports = board
    check(any(p.author==removed for p in posts), "deleted post not accepted")
    keep = tuple(p for p in posts if p.author != removed)
    if method == "card":
        return keep,reports
    if method == "ewr":
        live = {p.author for p in keep}
        return keep,tuple(r for r in reports if not r.triggers or live.intersection(r.triggers))
    if method == "any":
        return keep,tuple(r for r in reports if removed not in r.triggers)
    raise ValueError("unknown edit")


def decision(stock, board):
    # A fixed exact optimizer reads valuation reports. For an absent report it
    # substitutes neutral unit utilities and still has to choose a feasible split.
    # A reporting error incurs no penalty except through the resulting split.
    _,reports = board
    observed = {r.side:r.valuation for r in reports}
    return solve(stock,observed.get(0,(1,1,1)),observed.get(1,(1,1,1)))[0]


def attempts_for(w, mode, correct=(True,True)):
    # The two alternative channels in alternate/duplicate repeat a *routing*
    # observation. This proxy intervention is about source redundancy, not
    # independent learned backup choices.
    return tuple(p for side, slot in enumerate(w.route)
                 for p in routes(side,slot if correct[side] else 1-slot,mode))


def private_inputs(w, side):
    key = SIDES[side]
    return dict(router=dict(side=key,requested="current",
                  records=[dict(order="current" if w.route[side]==i else "other",slot=i)
                           for i in range(2)]),
                ledger=dict(side=key,values=w.ledgers[side]))


def materialize(directory):
    """Create optional synthetic views. Row offsets are transport only."""
    directory.mkdir(parents=True,exist_ok=False)
    seals = {}
    for split, blocks in generate().items():
        folder = directory/split
        folder.mkdir()
        rows = {k:[] for k in ("stock","A_router","B_router","A_ledger","B_ledger","sealed")}
        items = sorted(((i,w) for i,b in enumerate(blocks) for w in b),
                       key=lambda p:stable(["shuffle",split,p[1].stock,p[1].route,p[1].ledgers]))
        for i,w in items:
            rows["stock"].append(dict(stock=w.stock))
            for side,key in enumerate(SIDES):
                for role,data in private_inputs(w,side).items():
                    rows[key+"_"+role].append(data)
            rows["sealed"].append(dict(block=i,answer=gold(w),values=truth(w)))
        for key, records in rows.items():
            data = "".join(json.dumps(r,separators=(",",":"),sort_keys=True)+"\n" for r in records).encode()
            (folder/(key+".jsonl")).write_bytes(data)
            seals[split+"/"+key] = sha256(data).hexdigest()
    (directory/"manifest.json").write_text(json.dumps(seals,indent=2,sort_keys=True)+"\n",encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh_directory",type=Path)
    materialize(p.parse_args().fresh_directory)
