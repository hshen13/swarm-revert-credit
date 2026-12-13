#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$root/code/.cache"
export VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp"
mkdir -p "$TMPDIR"

model=$1
phase=${2:-inference}
repo=$("$root/code/.venv/bin/python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$model")
smoke_gpu() {
    local requested_seconds=$1 remaining
    shift
    remaining=$("$root/code/.venv/bin/python" -B -m swarm.smoke_budget)
    if (( remaining == 0 )); then
        echo "Stage 0 has exhausted its 10-hour GPU allowance" >&2
        return 1
    fi
    if (( remaining < requested_seconds )); then
        requested_seconds=$remaining
    fi
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${requested_seconds}s" "$@"
}

launch_next() {
    local name=$1
    shift
    if [[ ! -f "$root/queue/$name.exit" && ! -f "$root/queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/smoke_inference.sh" "$@" >/dev/null 2>&1 </dev/null &
    fi
}

launch_speed() {
    if [[ "$model" == qwen35_9b || -s "$root/plan/smoke_caps/qwen35_9b/arxivmath_training.json" ]] &&
       "$root/code/.venv/bin/python" -B -c 'from swarm.matharena_score import gold_ready
raise SystemExit(not gold_ready())'; then
        launch_next "smoke_matharena_$model" "$model" matharena
    else
        launch_next "smoke_speed_$model" "$model" speed
    fi
}

if [[ "$phase" == followup ]]; then
    bash "$root/queue/cpu_preflight.sh" "$model"
    smoke_gpu 6600 \
        "$root/code/.venv/bin/python" -u -m swarm.smoke "$model" --follow-up
    if [[ "$model" == qwen35_9b ]]; then
        launch_next smoke_followup_gemma4_12b gemma4_12b followup
    elif [[ "$model" == gemma4_12b ]]; then
        launch_next smoke_retry_qwen35_9b_I4 qwen35_9b retry_t1_pipeline
    else
        launch_speed
    fi
    exit 0
fi

if [[ "$phase" == retry_t1_pipeline ]]; then
    smoke_gpu 1000 \
        "$root/code/.venv/bin/python" -u -m swarm.smoke "$model" --retry-t1-pipeline
    launch_speed
    exit 0
fi

if [[ "$phase" == matharena ]]; then
    smoke_gpu 6600 "$root/code/.venv/bin/python" -u -m swarm.smoke "$model" --matharena
    launch_next "smoke_speed_$model" "$model" speed
    exit 0
fi

if [[ "$phase" == matharena_hard ]]; then
    smoke_gpu 3600 "$root/code/.venv/bin/python" -u -m swarm.smoke "$model" --matharena-hard
    launch_next smoke_credit_qwen35_9b qwen35_9b credit
    exit 0
fi

if [[ "$phase" == speed ]]; then
    dataset=$("$root/code/.venv/bin/python" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["dataset"])' \
        "$root/results/smoke/inference/$model/t1_selection.json")
    if [[ ! -s "$root/results/smoke/speed/$model/summary.json" ]]; then
        smoke_gpu 3600 \
            "$root/code/.venv/bin/python" -u -m swarm.speed_smoke "$model" "$dataset"
    fi
    if [[ "$model" == qwen35_9b ]]; then
        model=gemma4_12b launch_speed
    elif [[ "$model" == gemma4_12b ]]; then
        if [[ -s "$root/plan/smoke_caps/qwen35_9b/arxivmath_training.json" &&
              ! -s "$root/results/smoke/inference/qwen35_9b/qualified/AIME26_I0.json" &&
              ! -f "$root/queue/smoke_matharena_hard_qwen35_9b.exit" ]]; then
            launch_next smoke_matharena_hard_qwen35_9b qwen35_9b matharena_hard
        else
            launch_next smoke_credit_qwen35_9b qwen35_9b credit
        fi
    else
        launch_next "smoke_train_${model}_R1" "$model" train R1
    fi
    exit 0
fi

if [[ "$phase" == credit ]]; then
    probe="$root/results/smoke/credit/$model/judge_parse_probe.json"
    if [[ ! -s "$probe" ]] || ! "$root/code/.venv/bin/python" -B -c '
import json, sys
with open(sys.argv[1]) as stream:
    raise SystemExit(not json.load(stream)["parsed"])
' "$probe"; then
        smoke_gpu 2100 \
            "$root/code/.venv/bin/python" -u -m swarm.credit_run "$model" "$model" --contribution-smoke
    fi
    if [[ "$model" == qwen35_9b ]]; then
        launch_next smoke_credit_gemma4_12b gemma4_12b credit
    elif [[ "$model" == gemma4_12b ]]; then
        launch_next smoke_process_qwen35_9b qwen35_9b process
    fi
    exit 0
fi

if [[ "$phase" == frozen_credit || "$phase" == derived ]]; then
    echo "This phase is held by A11" >&2
    exit 2
fi

if [[ "$phase" == process ]]; then
    smoke_gpu 1200 \
        "$root/code/.venv/bin/python" -u -m swarm.process_smoke "$model"
    launch_next smoke_train_qwen35_9b_R1 qwen35_9b train R1
    exit 0
fi

if [[ "$phase" == train ]]; then
    arm=$3
    dataset=$("$root/code/.venv/bin/python" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["dataset"])' \
        "$root/results/smoke/inference/$model/t1_selection.json")
    smoke_gpu 3000 \
        "$root/code/.venv/bin/python" -u -m swarm.train_smoke "$model" "$dataset" "$arm" "${@:4}"
    if [[ "$arm" =~ ^R[1-7]$ ]]; then
        next_arm="R$(( ${arm#R} + 1 ))"
        launch_next "smoke_train_${model}_$next_arm" "$model" train "$next_arm"
    elif [[ "$arm" == R8 ]]; then
        case "$model" in
            qwen35_9b) launch_next smoke_train_gemma4_12b_R1 gemma4_12b train R1 ;;
            gemma4_12b) launch_next smoke_followup_qwen38 qwen38 followup ;;
            qwen38) launch_next smoke_followup_gemma4_26b gemma4_26b followup ;;
            gemma4_26b) launch_next smoke_followup_gemma4_31b gemma4_31b followup ;;
            gemma4_31b) launch_next smoke_finalize "$model" finalize ;;
        esac
    fi
    exit 0
fi

if [[ "$phase" == finalize ]]; then
    "$root/code/.venv/bin/python" -B -m swarm.smoke_report
    name=pilot_seed_qwen35_9b
    if [[ ! -f "$root/queue/$name.exit" && ! -f "$root/queue/$name.running" ]]; then
        setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/pilot_independent.sh" qwen35_9b seed >/dev/null 2>&1 </dev/null &
    fi
    exit 0
fi

[[ "$phase" == inference ]]
if [[ ! -s "$root/results/smoke/inference/$model/hiddenbench_I5-nc.json" ]]; then
    bash "$root/queue/cpu_preflight.sh" "$model"
    set +e
    smoke_gpu 2700 \
        "$root/code/.venv/bin/python" -u -m swarm.smoke "$model"
    rc=$?
    set -e
    if [[ "$rc" == 0 && "$model" == qwen35_9b ]]; then
        launch_next smoke_inference_gemma4_12b gemma4_12b
    elif [[ "$rc" == 0 && "$model" == gemma4_12b ]]; then
        launch_next smoke_followup_qwen35_9b qwen35_9b followup
    fi
    exit "$rc"
fi
