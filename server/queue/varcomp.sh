#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp"
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"

remaining() {
    "$python" -B -c '
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds
used = sum(int((stop - start).total_seconds()) + 1
           for _, start, stop in gpu_holds(ROOT / "logs", "varcomp_link_*.log"))
print(max(0, 16200 - used - 16))
'
}

start_baselines() {
    local name=baseline_dispatch
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/baseline.sh" 1 dispatch >/dev/null 2>&1 </dev/null &
    fi
}

dispatch() {
    local link=$1 next name model task limit allocation
    # A54 supersedes A52 and puts arm E ahead of further variance holds.
    if rg -q '^## A54[ :]' ANSWERS.md && [[ ${2:-} != after-a17 ]]; then
        return
    fi
    if rg -q '^## A52[ :]' ANSWERS.md && [[ ${2:-} != after-a16 && ${2:-} != after-a17 ]]; then
        return
    fi
    if [[ -f queue/varcomp_after_a15 && "$link" == "$(cat queue/varcomp_after_a15)" &&
          ${2:-} != after-a15 && ${2:-} != after-a16 && ${2:-} != after-a17 ]]; then
        return
    fi
    if compgen -G 'queue/baseline_link_*.running' >/dev/null; then
        return
    fi
    limit=$(remaining)
    next=$("$python" -B -c '
import sys

from swarm.derived_setup import read
from swarm.matharena_score import gold_ready
from swarm.pilot_seed import PLAN
from swarm.pilot_training import BASES
from swarm.varcomp_collect import OUT

pending = []
for model, task in [(model, task) for model in BASES for task in ("T1", "T2")] + [(model, "T4") for model in BASES]:
    if model == "gemma4_12b":
        continue
    caps = PLAN / "caps" / f"{model}.json"
    if caps.is_file() and task in read(caps) and (task != "T2" or gold_ready()):
        output = OUT / model / task
        if not (output / "complete.json").is_file():
            pending.append((model, task, output))
remaining = int(sys.argv[1])
core_cells = sum(task != "T4" for _, task, _ in pending)
for model, task, output in pending:
    if task == "T4" and core_cells:
        break
    allocation = remaining // core_cells if task != "T4" else remaining
    longest_task = max((read(path).get("wall_seconds", 0) for path in output.glob("task_*.json")), default=0)
    if allocation > 120 + longest_task:
        print(model, task, allocation)
        break
' "$limit")
    if [[ -z "$next" ]]; then
        # A49 closed the baseline pilot at its existing cap.
        if ! rg -q '^## A49 ' ANSWERS.md; then
            start_baselines
        fi
        return
    fi
    read -r model task allocation <<< "$next"
    name="varcomp_link_$link"
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        VARCOMP_ORDER="${2:-}" setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/varcomp.sh" "$link" "$model" "$task" "$allocation" >/dev/null 2>&1 </dev/null &
    fi
}

link=$1
if [[ ${2:-dispatch} == dispatch ]]; then
    dispatch "$link" "${3:-}"
    exit 0
fi
# A wrapper that was already running when A54 arrived may still dispatch
# through its old in-memory function. Do not let that successor take a ticket.
if rg -q '^## A54[ :]' ANSWERS.md && [[ ${VARCOMP_ORDER:-} != after-a17 ]]; then
    exit 0
fi
model=$2 task=$3 allocation=$4
limit=$allocation
finish=()
if (( limit <= 7180 )); then
    finish=(--finish-cell-on-deadline)
else
    limit=7180
fi
available=$(remaining)
(( available >= limit )) || limit=$available
(( limit > 0 )) || exit 0
slice=$((limit - 45))
(( slice <= 6600 )) || slice=6600
(( slice >= 1 )) || slice=1
repo=$("$python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
rc=0
bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${limit}s" \
    "$python" -u -m swarm.varcomp_collect "$model" "$task" --time-slice "$slice" "${finish[@]}" || rc=$?
if (( rc == 0 || rc == 124 )); then
    dispatch "$((link + 1))" "${VARCOMP_ORDER:-}"
fi
# Bootstrap reporting can outlast a GPU hold. Submit the next link first
# and serialize variance report writers so consecutive links can overlap.
flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.varcomp_report
(( rc == 0 || rc == 124 )) || exit "$rc"
