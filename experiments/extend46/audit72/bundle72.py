"""Lossless sequential packing of a complete, externally pinned custody69 archive.

pack() copies each issued commit.json, outer.json.gz and supplement.json.gz in
that order, byte for byte. It creates exactly one new private file and returns
a private index only after reading the whole file back and rechecking the
source. On failure retain both source and partial output. Never resume in place.

Have an independent custodian retain and approve the index and its digest
outside this file. Call reader(..., index=index, index_pin=approved_digest)
with the original three trust inputs. Use the result as export70's load(i)
and call load.verify_all() at handoff before releasing an export.

Assumes immutable, exclusively controlled inputs and a trusted private output
parent, with ACLs separately enforced on Windows. No deletion, encryption,
authorization, generation, scoring or release. Peak storage includes BOTH
copies. Compaction does not verify identity, activation or experimental design.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import os
import stat
import sys
import zlib

HERE = Path(__file__).resolve()
PREVIOUS = HERE.parents[1]/"audit69"
CUSTODY = "aabdaed83bcca968ef4c45475d76cb57f08f4f4761ec2e26b29f4b38978869c5"
if sha256((PREVIOUS/"custody69.py").read_bytes()).hexdigest() != CUSTODY:
    raise ValueError("changed custody implementation")
sys.path.insert(0, str(PREVIOUS))
import custody69 as c
from custody69 import archive as a, digest, need, wire

need(Path(c.__file__).resolve() == PREVIOUS/"custody69.py", "unexpected custody module")
MEMBERS = (("outer","archive"), ("supplement","extra"))
FLAGS = getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)


def source():
    need(sha256((PREVIOUS/"custody69.py").read_bytes()).hexdigest() == CUSTODY and
         sha256((c.PREVIOUS/"archive68.py").read_bytes()).hexdigest() == c.ARCHIVE,
         "changed storage stack")
    return digest(dict(bundle=sha256(HERE.read_bytes()).hexdigest(), custody=CUSTODY, archive=c.ARCHIVE))


def _path(path):
    p = Path(path)
    need(p.is_absolute() and p.name not in ("", ".", "..") and ":" not in p.name
         and p.name.rstrip(" .") == p.name, "absolute private file required")
    c._private(p.parent, directory=True)
    return p


def _ticket(raw, i, ref, pin, simulation):
    need(0 < len(raw) < 16384 and a.sha(raw) == pin, "unreviewed block ticket")
    t = a._obj(raw)
    need(type(t) is dict and set(t) == {"schema","ordinal","simulation","receipt","files"}
         and type(t["schema"]) is int and t["schema"] == 68 and type(t["ordinal"]) is int
         and t["ordinal"] == i and t["simulation"] is simulation and wire(t["receipt"]) == ref
         and type(t["files"]) is dict and set(t["files"]) == {"outer","supplement"},
         "ticket does not match position or manifest")
    for item in t["files"].values():
        need(type(item) is dict and set(item) == {"size","raw","sha256"} and c._pin(item["sha256"])
             and all(type(item[k]) is int and item[k] > 0 for k in ("size","raw")), "invalid member")
    return t


def _member(data, item, pin):
    need(len(data) == item["size"] and a.sha(data) == item["sha256"], "changed compressed bytes")
    decoder = zlib.decompressobj(31)
    raw = decoder.decompress(data, item["raw"]+1)
    need(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
         and len(raw) == item["raw"] and a.sha(raw) == pin, "changed or incomplete gzip member")
    return a._obj(raw)


def _source_bytes(p, size, pin):
    stamp = c._private(p, directory=False)
    data = a._get(p, size)
    need(a.sha(data) == pin and c._private(p, directory=False) == stamp, "source changed during copy")
    return data


def _append(out, h, raw):
    need(out.write(raw) == len(raw), "short bundle write")
    h.update(raw)
    return len(raw)


def _copy(root, i, ref, pin, simulation, out, h):
    folder = a._path(root, i)
    stamp = c._private(folder, directory=True)
    path = folder/"commit.json"
    n = path.lstat().st_size
    need(0 < n < 16384, "invalid ticket size")
    raw = _source_bytes(path, n, pin)
    t = _ticket(raw, i, wire(ref), pin, simulation)
    lengths = [_append(out, h, raw)]
    for name, _ in MEMBERS:
        entry = t["files"][name]
        data = _source_bytes(folder/(name+".json.gz"), entry["size"], entry["sha256"])
        lengths.append(_append(out, h, data))
    need(c._private(folder, directory=True) == stamp, "source block changed")
    return lengths


def pack(root, path, plan, manifest, ticket_pins, *, plan_pin, manifest_pin, tickets_pin, simulation):
    """Return the canonicalizable private index. No output before full custody69 validation."""
    version = source()
    root, path = Path(root), _path(path)
    need(root.is_absolute() and root not in path.parents, "keep output outside the archive")
    kwargs = dict(plan_pin=plan_pin, manifest_pin=manifest_pin, tickets_pin=tickets_pin,
                  simulation=simulation)
    need(type(manifest) is list and type(ticket_pins) is list, "ordered trust inputs required")
    plan = c._snapshot(plan, plan_pin)
    refs = c._snapshot(manifest, manifest_pin)
    pins = c._snapshot(ticket_pins, tickets_pin)
    original = c.reader(root, plan, refs, pins, **kwargs)
    h = sha256()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | FLAGS, 0o600)
    with os.fdopen(fd, "wb") as out:
        c._private(path, directory=False)
        sizes = [_copy(root, i, refs[i], pins[i], simulation, out, h) for i in range(len(original))]
        out.flush()
        os.fsync(out.fileno())
        size = out.tell()
    a._sync_dir(path.parent)
    index = dict(schema=72, source=version, simulation=simulation, plan=plan_pin,
                 manifest=manifest_pin, tickets=tickets_pin, sizes=sizes, size=size, sha256=h.hexdigest())
    # Internal write verification only. The returned index still requires external approval.
    check = reader(path, plan, refs, pins, index=index, index_pin=digest(index), **kwargs)
    need(original.verify_all() == len(check) and source() == version, "failed source handoff")
    check._stable()
    return index


class _Reader:
    """Read only the addressed triple per call. All metadata snapshots are private."""
    def __init__(self, path, refs, pins, index):
        self._path = _path(path)
        self._stamp = c._private(self._path, directory=False)
        self._simulation = index["simulation"]
        self._refs = tuple(map(wire, refs))
        self._pins = tuple(pins)
        self._sha = index["sha256"]
        offsets = []
        at = 0
        for triple in index["sizes"]:
            need(type(triple) is list and len(triple) == 3 and
                 all(type(n) is int and n > 0 for n in triple) and triple[0] < 16384,
                 "bad block lengths")
            offsets.append((at, *triple))
            at += sum(triple)
        need(type(index["size"]) is int and at == index["size"], "gaps or trailing bytes")
        self._offsets = tuple(offsets)
        self._size = at
        self._failed = False
        self.verify_all()

    def __len__(self):
        return len(self._pins)

    def _stable(self):
        c._private(self._path.parent, directory=True)
        need(c._private(self._path, directory=False) == self._stamp, "changed private bundle")

    def _file(self, stream):
        st = os.fstat(stream.fileno())
        # On Windows lstat's ctime may be birth time while fstat reports change
        # time. _stable separately checks the full path stamp on both sides.
        need(stat.S_ISREG(st.st_mode) and st.st_size == self._size and st.st_nlink == 1
             and (st.st_dev, st.st_ino, st.st_mtime_ns) == self._stamp[:3],
             "invalid file identity, size or stamp")

    @contextmanager
    def _open(self):
        need(not self._failed, "previous bundle verification failed")
        self._failed = True
        self._stable()
        fd = os.open(self._path, os.O_RDONLY | FLAGS)
        with os.fdopen(fd, "rb") as stream:
            self._file(stream)
            yield stream
            self._file(stream)
        self._stable()
        self._failed = False

    def _read(self, stream, i, h=None):
        def take(n):
            data = stream.read(n)
            need(len(data) == n, "truncated bundle")
            if h is not None:
                h.update(data)
            return data
        offset, n, first, second = self._offsets[i]
        need(stream.tell() == offset, "wrong bundle position")
        t = _ticket(take(n), i, self._refs[i], self._pins[i], self._simulation)
        ref = t["receipt"]
        pair = []
        for (name, key), length in zip(MEMBERS, (first, second), strict=True):
            item = t["files"][name]
            need(item["size"] == length, "index differs from ticket")
            pair.append(_member(take(length), item, ref[key]))
        need(wire(a._seal(ref["key"], *pair, self._simulation)) == self._refs[i],
             "changed archive binding")
        return tuple(pair)

    def verify_all(self):
        """Validate every byte and binding in order. Recheck before any handoff."""
        h = sha256()
        with self._open() as stream:
            for i in range(len(self)):
                self._read(stream, i, h)
            need(stream.tell() == self._size and not stream.read(1) and h.hexdigest() == self._sha,
                 "bundle checksum or length mismatch")
        return len(self)

    def __call__(self, i):
        need(type(i) is int and 0 <= i < len(self), "invalid bundle index")
        with self._open() as stream:
            stream.seek(self._offsets[i][0])
            return self._read(stream, i)

    def __getitem__(self, i):
        if type(i) is int and i >= len(self):
            raise IndexError("bundle index out of range")
        return self(i)


def reader(path, plan, manifest, ticket_pins, *, index, index_pin, plan_pin, manifest_pin,
           tickets_pin, simulation):
    """Authenticate the full file before returning a repeatable export70 load(i).

    Pin the index, inventory66 plan, ordered seals and ordered archive68 ticket
    hashes independently. Never construct trust inputs by inspecting this file.
    """
    need(type(simulation) is bool and type(manifest) is list and type(ticket_pins) is list,
         "explicit mode and ordered lists required")
    frozen = c._snapshot(plan, plan_pin)
    refs = c._snapshot(manifest, manifest_pin)
    pins = c._snapshot(ticket_pins, tickets_pin)
    c._order(frozen, refs, pins, simulation)
    doc = c._snapshot(index, index_pin)
    need(type(doc) is dict and set(doc) == {"schema","source","simulation","plan","manifest",
          "tickets","sizes","size","sha256"} and type(doc["schema"]) is int and doc["schema"] == 72
          and doc["source"] == source() and doc["simulation"] is simulation
          and doc["plan"] == plan_pin and doc["manifest"] == manifest_pin and doc["tickets"] == tickets_pin
          and c._pin(doc["sha256"]) and type(doc["sizes"]) is list and len(doc["sizes"]) == len(pins),
          "unexpected bundle index")
    return _Reader(path, refs, pins, doc)
