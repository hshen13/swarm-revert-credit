#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
cd /workspace/arr_swarm
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
exec code/.venv/bin/python -B - <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

raw = Path("data/raw")
manifest = json.loads((raw / "livecodebench_lite.manifest.json").read_text())
destination = raw / "livecodebench_lite"
destination.mkdir(exist_ok=True)
for name, spec in manifest["files"].items():
    target = destination / name
    if target.exists():
        continue
    if shutil.disk_usage(destination).free < 40 * 2**30 + spec["bytes"]:
        raise RuntimeError(f"Downloading {name} would cross the 40 GiB disk floor")
    print(f"Fetching {name} ({spec['bytes']} bytes)", flush=True)
    temp = target.with_suffix(".part")
    url = f"{manifest['source']}/resolve/{manifest['revision']}/{name}"
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                    "--max-time", "420", "--output", str(temp), url], check=True)
    digest = hashlib.sha256()
    with temp.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    if temp.stat().st_size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected size or SHA-256 for {name}")
    temp.replace(target)
    print(f"Verified {name}", flush=True)
PY
