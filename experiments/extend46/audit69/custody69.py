"""Read a sealed private archive68 directory without staging the payloads in RAM.

Pass the original inventory66 plan and ordered seals as plan and manifest.
ticket_pins[i] is digest(ticket_i) from the writer, in the same order.
An independent reviewer must pin all three objects outside the directory.
Use the returned callable as export67.export(..., load=load, ...). After
export, call load.verify_all() before authorizing any external handoff.

This is an integrity check on an immutable, exclusively controlled directory.
It neither authenticates the external pins nor substitutes for identity,
activation or replay verification. No writes, repairs or retries.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys

D = Path(__file__).resolve().parent
PREVIOUS = D.parent / "audit68"
ARCHIVE = "b202a720dc795e2d5fee892ea49f5741120af732e1e53151b0d83cc1af9ba476"
INVENTORY_SOURCE = "70372fa4b4e9c945eb1a507fcd48ec294431f9a36b21d1cc0376c40155b9225a"

if sha256((PREVIOUS/"archive68.py").read_bytes()).hexdigest() != ARCHIVE:
    raise ValueError("archive implementation changed")
sys.path.insert(0, str(PREVIOUS))
import archive68 as archive
from archive68 import digest, need, wire

need(Path(archive.__file__).resolve() == PREVIOUS/"archive68.py", "wrong archive module")
PROTOCOLS = ("natural", "fixed")
MEMBERS = ("archive", "blob", "extra")


def _pin(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}", x) is not None


def _snapshot(obj, pin):
    raw = wire(obj)
    need(_pin(pin) and sha256(raw).hexdigest() == pin, "external digest mismatch")
    return json.loads(raw)


def _order(plan, manifest, tickets, simulation):
    need(type(plan) is dict and set(plan) == {"version", "simulation", "design", "split",
         "source", "policies", "keys", "upper"} and type(plan["version"]) is int and
         plan["version"] == 66 and plan["simulation"] is simulation and
         plan["source"] == INVENTORY_SOURCE and _pin(plan["design"]) and _pin(plan["split"]),
         "unexpected plan or archive kind")
    keys, policies, upper = plan["keys"], plan["policies"], plan["upper"]
    need(type(keys) is list and type(policies) is list and policies and
         len(keys) == len(manifest) == len(tickets) > 0 and
         all(_pin(t) for t in tickets) and len(set(tickets)) == len(tickets),
         "incomplete or repeated tickets")
    arms, seeds, roster, ids = {}, set(), [], set()
    for entry in policies:
        need(type(entry) is dict and set(entry) == {"arm","seed","policy","activation"}
             and type(entry["arm"]) is str and entry["arm"] and type(entry["seed"]) is int
             and entry["seed"] >= 0 and _pin(entry["activation"]) and _pin(entry["policy"])
             and entry["policy"] not in ids, "invalid or duplicate policy")
        arms[entry["arm"]] = None
        seeds.add(entry["seed"])
        roster.append((entry["arm"],entry["seed"]))
        ids.add(entry["policy"])
    need(roster == [(arm,seed) for arm in arms for seed in sorted(seeds)], "incomplete policy roster")
    n, remainder = divmod(len(keys), 2*len(policies))
    need(n and not remainder and type(upper) is dict and
         set(upper) == {"assigned","blocks","base_calls","new","calls","completion_tokens"} and
         all(type(x) is int and x > 0 for x in upper.values()) and upper["blocks"] == len(keys)
         and upper["base_calls"] + upper["new"] == upper["calls"], "wrong block count or budget")
    width, remainder = divmod(upper["assigned"], 7*n*len(policies))
    need(not remainder and 1 <= width <= 16 and upper["new"] == 6*width*n*len(policies),
         "inconsistent assignment count")
    # Every policy must have natural then fixed, each with zero-based contiguous
    # indices. Different arms share the exact same draws for one training seed.
    schedule, used, payloads = {}, {}, set()
    for ordinal, (key, ref) in enumerate(zip(keys,manifest,strict=True)):
        policy = policies[ordinal//(2*n)]
        index = ordinal % n
        protocol = PROTOCOLS[(ordinal//n)%2]
        need(type(key) is dict and set(key) == {"policy","protocol","index","plan"} and
             type(key["index"]) is int and key["index"] == index and key["protocol"] == protocol and
             key["policy"] == policy["policy"] and _pin(key["plan"]), "misordered block key")
        position = (policy["seed"], protocol, index)
        need(schedule.setdefault(position, key["plan"]) == key["plan"] and
             used.setdefault(key["plan"], position) == position, "changed or repeated draw")
        need(type(ref) is dict and set(ref) == {"key", *MEMBERS} and
             digest(ref["key"]) == digest(key), "wrong manifest order")
        for field in MEMBERS:
            need(_pin(ref[field]) and ref[field] not in payloads, "invalid or repeated archive")
            payloads.add(ref[field])


def _private(path, *, directory):
    st = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    need(kind(st.st_mode) and path.resolve(strict=True) == path and
         (directory or st.st_nlink == 1), "unexpected file kind or alias")
    if os.name == "posix":
        need(st.st_uid == os.geteuid() and st.st_mode & 0o077 == 0, "insecure ownership or permissions")
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns


class _Reader:
    """Immutable metadata snapshots only. Each payload read rereads the ticket and both members."""
    __slots__ = ("_root", "_stamp", "_refs", "_pins", "_simulation", "_invalid")

    def __init__(self, root, manifest, tickets, simulation):
        self._root = archive._path(root, 0).parent
        self._stamp = _private(self._root, directory=True)
        self._refs = tuple(map(wire,manifest))
        self._pins = tuple(tickets)
        self._simulation = simulation
        self._invalid = False
        self.verify_all()

    def __len__(self):
        return len(self._pins)

    def _stable(self):
        need(not self._invalid, "previous archive verification failed")
        need(_private(self._root, directory=True) == self._stamp, "archive directory changed")

    def _directory(self):
        self._stable()
        expected = {f"block-{i:010d}" for i in range(len(self))}
        need({p.name for p in self._root.iterdir()} == expected, "incomplete or unexpected directory entries")

    def __call__(self, i):
        need(type(i) is int and 0 <= i < len(self), "invalid archive index")
        try:
            self._stable()
            folder = archive._path(self._root, i)
            stamp = _private(folder, directory=True)
            for member in ("commit.json","outer.json.gz","supplement.json.gz"):
                _private(folder/member, directory=False)
            pair = archive.read(self._root, i, json.loads(self._refs[i]),
                                ticket_pin=self._pins[i], simulation=self._simulation)
            need(_private(folder, directory=True) == stamp, "block directory changed during read")
            self._stable()
            return pair
        except Exception:
            self._invalid = True
            raise

    def __getitem__(self, i):
        if type(i) is int and i >= len(self):
            raise IndexError("archive index out of range")
        return self(i)

    def verify_all(self):
        """Check the complete frozen directory. Discard each pair before opening the next."""
        try:
            self._directory()
            for i in range(len(self)):
                self(i)
            self._directory()
        except Exception:
            self._invalid = True
            raise
        return len(self)


def reader(root, plan, manifest, ticket_pins, *, plan_pin, manifest_pin, tickets_pin, simulation):
    """Return a validated repeatable load(i). All three pins are mandatory SHA-256 hex strings.

    plan_pin = digest(plan), manifest_pin = digest(manifest), tickets_pin = digest(ticket_pins).
    Obtain them from an external trusted record, never by inspecting the directory under review.
    """
    need(type(simulation) is bool and type(manifest) is list and type(ticket_pins) is list,
         "explicit archive mode and ordered lists required")
    frozen = _snapshot(plan, plan_pin)
    refs = _snapshot(manifest, manifest_pin)
    tickets = _snapshot(ticket_pins, tickets_pin)
    _order(frozen, refs, tickets, simulation)
    return _Reader(root, refs, tickets, simulation)
