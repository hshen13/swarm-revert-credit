#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''

# A37 supersedes the legacy I8 gate and its pilot release.
[[ ! -f plan/smoke_v4p.json ]] || exit 0

prior=queue/replay_v4_qwen35_9b.running
while [[ -s "$prior" ]] && kill -0 "$(cat "$prior")" 2>/dev/null; do
    sleep 5
done
test -f queue/replay_v4_qwen35_9b.exit

"$root/code/.venv/bin/python" -B - <<'PY'
from swarm.ours_v3 import read, source
from swarm.ours_v4_stage_a import OUT
from swarm.runtime import ROOT, write_json

base = "qwen35_9b"
summary = read(OUT / "summary.json")
gate = summary["bases"][base]["stage_c_parse_gate"]
assert gate and not gate["passed"], "Qwen Stage C requires a training dispatch after its parse gate passes"
write_json(ROOT / "results/train_v4" / base / "dispatch_complete.json",
           {"base": base, "status": "skipped_parse_gate", "stage_c_parse_gate": gate,
            "stage_a_inputs": {path: digest for path, digest in summary["inputs"].items()
                               if path.startswith(f"results/smoke_v4/{base}/A1/")},
            "script": source(ROOT / "code/swarm/ours_v4_report.py"),
            "stage_b_exit": int((ROOT / "queue/replay_v4_qwen35_9b.exit").read_text())})
print(f"Stage C skipped after {gate['count']}/{gate['total']} parsed A1 outputs. Releasing pilot part 20.")
PY
