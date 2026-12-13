#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_DISABLE_XET=1
python="$root/code/.venv/bin/python"
action=$1
base=$2
[[ $base == qwen38 || $base == nemotron35 ]]
if [[ $base == nemotron35 ]]; then
    (( $(date +%s) >= $(date -u -d '2026-12-09 16:00 UTC' +%s) )) || exit 75
fi

repo_spec=$(CUDA_VISIBLE_DEVICES='' "$python" -B -c \
    'import sys; from swarm.runtime import MODEL_CATALOG; print("{repo}@{revision}".format_map(MODEL_CATALOG[sys.argv[1]]))' "$base")
repo=${repo_spec%@*}
revision=${repo_spec#*@}

case "$action" in
    prepare)
        [[ $base == nemotron35 ]]
        # The registered no-eviction rule applies inside the manager's lock.
        CUDA_VISIBLE_DEVICES='' "$SD4_PY" -B - "$repo" "$revision" <<'PY'
import sys
sys.path.insert(0, "/workspace/arr_sd_shared")
import model_manager

def require_space(need_gb, _protect):
    remaining = model_manager.avail_gb() - need_gb
    if remaining < model_manager.FLOOR_GB:
        raise SystemExit(f"Nemotron fetch would leave {remaining:.2f} GiB free, below the 40 GiB floor")

model_manager.make_room = require_space
model_manager.ensure(sys.argv[1], sys.argv[2], None)
PY
        bash queue/cpu_preflight.sh "$base"
        ;;
    hold|retry)
        [[ ! -e queue/DRIVER_STOP ]]
        a33=amend/AMENDMENT_33_experiment_volume.md.REGISTERED_AT
        if [[ $base == qwen38 ]]; then
            [[ -e /workspace/repro_similar/queue/GPU_RELEASED ]] || exit 75
            if [[ -s $a33 ]]; then [[ -s queue/a33_x1.done ]] || exit 75; fi
        fi
        # A79 permits the Qwen fit smoke before H1 while item review is incomplete.
        if [[ $base != qwen38 || ( -f data/oai_math/train.jsonl && -f data/oai_math/validation.jsonl ) ]]; then
            [[ -s results/a31/a32/H1/summary.json ]] || exit 75
        fi
        [[ -s results/preflight/$base.json && -s amend/AMENDMENT_27_generalization_grid.md.REGISTERED_AT ]]
        registration=amend/AMENDMENT_27_generalization_grid.md
        read -r expected _ < "$registration.sha256"
        printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
        summary="results/a27/fit/$base/summary.json"
        if [[ $action == retry ]]; then
            [[ $base == qwen38 && -s $a33 && -s $summary && ! -e queue/a27_fit_qwen38.running ]]
            jq -e '.status == "failed"' "$summary" >/dev/null
            attempt=${3:?the failed attempt number is required}
            [[ $attempt =~ ^[0-9]+$ ]]
            cp -n "$summary" "${summary%/*}/failure_${attempt}.json"
        else
            [[ ! -f $summary ]] || exit 0
        fi
        if [[ $base != qwen38 ]]; then bash queue/a26_e5a.sh ready || exit 75; fi
        mkdir -p "$TMPDIR"
        CUDA_VISIBLE_DEVICES='' "$python" -B - "$base" <<'PY'
import json
import sys
from swarm.runtime import snapshot

weights = snapshot(sys.argv[1])
index = weights / "model.safetensors.index.json"
shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
if not (weights / "config.json").is_file() or not all((weights / shard).is_file() for shard in shards):
    raise SystemExit(f"Pinned snapshot incomplete: {weights}")
PY
        if [[ $base != qwen38 ]]; then bash queue/a26_e5a.sh ready || exit 75; fi
        limit=7160
        if [[ $base == qwen38 && -s $a33 ]]; then
            remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B - <<'PY'
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds

holds = gpu_holds(ROOT / "logs", "a27_fit_qwen38*.log")
used = sum(int((end - start).total_seconds()) + 1 for _, start, end in holds)
print(3 * 3600 - used - 16)
PY
)
            (( remaining > 30 )) || exit 125
            if (( remaining < limit )); then limit=$remaining; fi
        fi
        status=0
        HF_HUB_OFFLINE=1 MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo_spec" \
            timeout -k 15s "${limit}s" "$python" -u -B -m swarm.ours_a27_fit "$base" || status=$?
        if [[ -s $summary ]]; then
            CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a27_report
        fi
        if [[ $base == qwen38 && -s $a33 && -s results/a31/a32/H1/summary.json && -s $summary &&
              ! -e queue/DRIVER_STOP && $status == 0 ]]; then
            label=$(jq -r '.variants | keys_unsorted[0]' results/a33/X2/plan.json)
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a33_x2_${label}_train_link1" \
                bash "$root/queue/a33_x2.sh" 1 train 1 > /dev/null 2>&1 < /dev/null &
        fi
        if [[ $base == qwen38 && -s results/a31/a32/H1/summary.json &&
              -s results/a27/fit/qwen38/summary.json && ! -s $a33 &&
              ! -e queue/DRIVER_STOP && ! -e queue/a31_a32.stop ]]; then
            setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a31_a32_H2_link1 \
                bash "$root/queue/a31.sh" H2 1 a32 > /dev/null 2>&1 < /dev/null &
        fi
        exit "$status"
        ;;
    *)
        exit 2
        ;;
esac
