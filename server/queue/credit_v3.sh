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
export OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
python="$root/code/.venv/bin/python"

refresh() {
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v3_credit_report
}

run_link() {
    local name=$1
    shift
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        env -u CUDA_VISIBLE_DEVICES setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/credit_v3.sh" "$@" >/dev/null 2>&1 </dev/null &
    fi
    until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
        sleep 5
    done
    echo "$name exited $(cat "queue/$name.exit")"
    refresh || echo 'Amendment 10 report refresh failed'
}

if [[ "$1" == dispatch ]]; then
    test -s results/credit_v3/stage_a.json
    test -s plan/credit_v3.json
    for prior in pilot_seed_qwen35_9b_part11 matched_07c_resume_dispatch; do
        while [[ -s "queue/$prior.running" ]] && kill -0 "$(cat "queue/$prior.running")" 2>/dev/null; do
            sleep 5
        done
    done
    if [[ -f plan/credit_v3_A35_hold ]]; then
        # A35 allows the Qwen C0 cell already holding the lock to finish.
        while [[ -f queue/credit_v3_qwen35_9b_C0.running ]]; do
            sleep 5
        done
    else
        for base in qwen35_9b gemma4_12b; do
            test -s "results/preflight/$base.json"
            # The C3 link schedules its A34 prerequisites before acquiring a GPU ticket.
            for arm in C3 C0 C1 C2 C0_imitation C3_imitation one_agent; do
                [[ ! -f plan/credit_v3_A35_hold ]] || break
                run_link "credit_v3_${base}_$arm" cell "$base" "$arm"
            done
        done
    fi
    diagnostic=missing_weights
    if CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v3_credit_train diagnostic-weights; then
        test -s results/preflight/qwen38.json
        run_link credit_v3_qwen38_diagnostic diagnostic qwen38
        diagnostic=$(cat queue/credit_v3_qwen38_diagnostic.exit)
    else
        if ! rg -q '^## Q22 ' QUESTIONS.md; then
            cat >> QUESTIONS.md <<'EOF'

## Q22 — Amendment 10 Qwen3.8-27B cache
The pinned Qwen3.8-27B weights were incomplete or absent when section 6 reached the front of the chain. I would leave this diagnostic pending and resume the independent pilot. Should the diagnostic wait for the weights to return through another registered job?
EOF
        fi
    fi
    CUDA_VISIBLE_DEVICES='' "$python" -B - "$diagnostic" <<'PY'
import sys
from swarm.ours_v3_credit import BASES, OUT
from swarm.ours_v3_credit_train import ARMS
from swarm.runtime import ROOT, write_json

exits = {f"{base}/{arm}": int(path.read_text())
         for base in BASES for arm in ARMS
         if (path := ROOT / f"queue/credit_v3_{base}_{arm}.exit").is_file()}
held = (ROOT / "plan/credit_v3_A35_hold").is_file()
if held:
    exits = {job: rc for job, rc in exits.items() if rc != 125}
failed = ", ".join(f"{job} ({rc})" for job, rc in exits.items() if rc)
diagnostic = sys.argv[1]
detail = "The author held the remaining Stage B cells after Stage A2." if held else ""
if failed:
    detail += f" Training jobs with nonzero exits: {failed}."
elif not held:
    detail = "All training jobs exited successfully."
if diagnostic == "missing_weights":
    detail += " The diagnostic is pending local weights (Q22)."
elif diagnostic != "0":
    detail += f" The diagnostic exited {diagnostic}."
else:
    detail += " The diagnostic completed."
write_json(OUT / "gpu_complete.json", {"training_exits": exits, "stage_b_held": held,
                                       "diagnostic_exit": diagnostic, "detail": detail})
PY
    refresh
    exit 0
fi

base=$2
if [[ "$1" == cell && -f plan/credit_v3_A35_hold ]]; then
    echo 'Stage B cell held under A35 before acquiring a GPU ticket'
    exit 125
fi
if [[ "$1" == cell && "$3" == C3 ]]; then
    if [[ "$base" == qwen35_9b ]]; then
        for scoring_base in qwen35_9b gemma4_12b; do
            test -s "results/preflight/$scoring_base.json"
            run_link "credit_v3_${scoring_base}_A2" a2 "$scoring_base"
        done
    fi
    for arm in C1 C0 C4 C2; do
        run_link "credit_v3_${base}_$arm" cell "$base" "$arm"
    done
fi
if [[ "$1" == cell && -f plan/credit_v3_A35_hold ]]; then
    echo 'Stage B cell held under A35 before acquiring a GPU ticket'
    exit 125
fi
if [[ "$1" == cell && "$3" == C4 ]]; then
    if CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v3_difference gate "$base"; then
        :
    else
        rc=$?
        (( rc == 3 )) || exit "$rc"
        echo 'C4 training skipped because its Stage A2 gate did not pass'
        exit 0
    fi
    export HF_HUB_OFFLINE=1 MAX_TRIES=1
fi
repo=$(CUDA_VISIBLE_DEVICES='' "$python" -B -c '
import sys
from swarm.runtime import MODELS
spec = MODELS[sys.argv[1]]
print(spec["repo"] + "@" + spec["revision"])
' "$base")
if [[ "$1" == a2 ]]; then
    export HF_HUB_OFFLINE=1 MAX_TRIES=1
    remaining=$(CUDA_VISIBLE_DEVICES='' "$python" -B -c '
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds
used = sum(int((stop - start).total_seconds()) + 1
           for _, start, stop in gpu_holds(ROOT / "logs", "credit_v3_*_A2.log"))
print(max(0, 1800 - used - 16))
')
    if [[ "$base" == qwen35_9b ]] && (( remaining > 880 )); then
        remaining=880
    fi
    (( remaining > 0 )) || exit 124
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s "${remaining}s" \
        "$python" -B -u -m swarm.ours_v3_difference collect "$base"
elif [[ "$1" == diagnostic ]]; then
    export HF_HUB_OFFLINE=1 MAX_TRIES=1
    CUDA_VISIBLE_DEVICES='' "$python" -B -m swarm.ours_v3_credit_train diagnostic-weights
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s 2684s \
        "$python" -B -u -m swarm.ours_v3_credit_train diagnostic
else
    bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" timeout -k 15s 1784s \
        "$python" -B -u -m swarm.ours_v3_credit_train cell "$base" "$3"
fi
