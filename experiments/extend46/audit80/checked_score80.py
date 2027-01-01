"""Frozen CPU scoring entrance for a single independently approved immutable packet.

Only score_live is public. Supply the same metadata as readiness80.preflight_live,
separate approvals of this source() and digest(preflight_result), and two delayed
zero-argument loaders. This module never writes files, generates text, retries,
or approves itself. Run it isolated from generation on a private read-only
snapshot. Stat checks supplement authenticated replay and cannot enforce ACLs.
"""
from hashlib import sha256
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
BRIDGE = HERE.with_name("readiness80.py")
FILE_PIN = "555124a9b422f32f50c6d5c6240eccc2a318f06f8d16ab3bf606286f8cc237ff"
BRIDGE_PIN = "b42f8afba0c17f7c21e278b84ade479b73aea048eef704e5d0eae43e5422e709"
if BRIDGE.resolve() != BRIDGE or sha256(BRIDGE.read_bytes()).hexdigest() != FILE_PIN:
    raise ValueError("changed approval implementation")
sys.path.insert(0, str(HERE.parent))
import readiness80 as r
from readiness80 import check, digest


def source():
    check(Path(r.__file__).resolve() == BRIDGE and r.source() == BRIDGE_PIN, "wrong approval software")
    return digest(dict(entry=sha256(HERE.read_bytes()).hexdigest(), bridge=BRIDGE_PIN, stream=r.STREAM))


def _stamp(root, blocks, sim):
    """Detect identity changes without retaining member metadata. Never open for writing."""
    check(root.is_absolute() and type(blocks) is int and blocks > 0, "invalid packet location")
    identity = r.custody._private(root, directory=True)
    ro_mount = os.name == "posix" and bool(os.statvfs(root).f_flag & getattr(os, "ST_RDONLY", 0))
    if not sim and os.name == "posix" and not ro_mount:
        check(not root.stat().st_mode & 0o222, "read-only packet directory required")
    h = sha256(r.packet.wire(identity))
    for i in range(-1, blocks):
        path = root / (r.packet.COMMIT if i < 0 else r.packet.name(i))
        stamp = r.custody._private(path, directory=False)
        if not sim and not ro_mount:
            check(not path.stat().st_mode & 0o222, "read-only packet members required")
        h.update(bytes.fromhex(digest([i, stamp])))
    check(identity == r.custody._private(root, directory=True), "packet directory changed")
    return h.digest()


def _score(sim, *, approved_source, approved_preflight, root, load_clusters, load_labels, **metadata):
    check(type(sim) is bool and callable(load_clusters) and callable(load_labels)
          and approved_source == source() and r.custody._pin(approved_preflight),
          "missing approval or delayed loader")
    # Detach from the caller once. Both passes receive these exact objects.
    p = Path(root)
    args = r.packet.a._obj(r.packet.wire(metadata))
    frozen = digest(args)
    blocks = len(args["seals"])
    check(args["plan"]["simulation"] is sim, "simulation boundary")
    identity = _stamp(p, blocks, sim)
    receipt = r._preflight(True, root=p, **args) if sim else r.preflight_live(root=p, **args)
    check(digest(receipt) == approved_preflight and receipt["simulation"] is sim
          and receipt["evidence"] == args["approved_evidence"]
          and receipt["transfer"] == args["approved_transfer"]
          and receipt["score_pins"] == args["approved_score_pins"]
          and digest(args) == frozen and _stamp(p, blocks, sim) == identity,
          "unapproved preflight or changed packet")
    adapter = r._stream()
    execute = adapter.scripted if sim else adapter.score
    step = 0

    def clusters():
        nonlocal step
        # stream71 has now independently checked the entire commitment,
        # projected every block and verified all members a second time.
        check(step == 0 and digest(args) == frozen and source() == approved_source
              and _stamp(p, blocks, sim) == identity, "changed handoff")
        step = 1
        return load_clusters()

    def labels():
        nonlocal step
        # No blind directory access after the first hidden loader.
        check(step == 1, "hidden table order")
        step = 2
        return load_labels()

    pins = args["score_pins"]
    legacy = digest({k:pins[k] for k in adapter.LEGACY.split()})
    result = execute(plans=args["plans"], plan=args["plan"], seals=args["seals"], review=args["review"],
                     arms=args["arms"], root=p, pins=pins, load_clusters=clusters, load_labels=labels)
    check(step == 2 and result["schema"] == ("simulation67" if sim else "postseal67")
          and result["commitment"] == legacy, "incomplete or foreign score")
    return result


def score_live(**kwargs):
    """CPU-only production entry. Keep approvals and the scored report together, privately."""
    return _score(False, **kwargs)
