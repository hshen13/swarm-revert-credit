"""Atomic, digest-bound, single-writer prediction files and independent readers."""
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json
import os
import tempfile


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        for s in f:
            if s.strip():
                yield json.loads(s)


def check(value, reason):
    if not value:
        raise ValueError(reason)


def commit(path, value):
    """Fully write and flush before publishing. A valid result is immutable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        check(digest(read(path)) == digest(value), f"conflicting existing output {path}")
        return
    data = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def checkpoint_digest(folder):
    if folder is None:
        return None
    return {n: sha(folder / n) for n in ("adapter_config.json", "adapter_model.safetensors")}


def batch_path(base, index):
    return base / "batches" / f"{index:04}.json"


def verify_batch(blob, plan_id, ids):
    check(blob["plan_id"] == plan_id, "batch plan mismatch")
    check([r["problem"] for r in blob["rows"]] == ids, "batch item order mismatch")
    check(blob["sha256"] == digest(blob["rows"]), "corrupted prediction block")
    check(all(not any(k in r for k in ("em", "f1", "gold", "answers", "supporting")) for r in blob["rows"]),
          "unexpected target field")
    return blob["rows"]


def predictions(base):
    """Validate the whole prediction tree before scoring or comparing cap pairs."""
    base = Path(base)
    plan = read(base / "plan.json")
    end = read(base / "generated.json")
    plan_id = digest(plan)
    check(end["plan_id"] == plan_id, "wrong generation manifest")
    ids, size = plan["ids"], plan["batch_size"]
    files = [batch_path(base, i) for i in range(1, (len(ids)+size-1)//size + 1)]
    check(sorted((base / "batches").glob("*.json")) == files, "extra or missing blocks")
    check([sha(p) for p in files] == end["batch_sha256"], "generation manifest no longer matches")
    rows = []
    for i, path in enumerate(files):
        rows.extend(verify_batch(read(path), plan_id, ids[i*size:(i+1)*size]))
    check(len(rows) == end["n"] == len(ids), "row count mismatch")
    return plan, rows


def stats(rows):
    return {"n": len(rows), "cut": sum(x["cut"] for x in rows),
            "unparsable": sum(not x["parsable"] for x in rows),
            "mean_seconds": mean(x["seconds"] for x in rows),
            "mean_prompt_tokens": mean(x["prompt_tokens"] for x in rows),
            "mean_completion_tokens": mean(x["completion_tokens"] for x in rows),
            "mean_wall_seconds_per_item": mean(x["wall_seconds_per_item"] for x in rows)}
