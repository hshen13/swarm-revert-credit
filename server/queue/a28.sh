#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source /workspace/arr_sd_shared/env.sh
root=/workspace/arr_swarm
cd "$root"
export PYTHONPATH="$root/code" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$root/code/.cache" VLLM_CACHE_ROOT="$root/code/.cache/vllm"
export TRITON_CACHE_DIR="$root/code/.cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/code/.cache/inductor"
export TMPDIR="$root/code/.cache/tmp" VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_DISABLE_XET=1
python="$root/code/.venv/bin/python"
cpu() { CUDA_VISIBLE_DEVICES='' "$python" -B "$@"; }

part=$1
link=${2:-1}
[[ ! -e queue/DRIVER_STOP ]]
[[ -e /workspace/repro_similar/queue/GPU_RELEASED ]] || exit 75
registration=amend/AMENDMENT_28_teacher_on_the_whiteboard.md
[[ -s "$registration.REGISTERED_AT" ]]
read -r expected _ < "$registration.sha256"
printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
gate() {
    cpu -c 'from swarm.ours_a28_eval import T0, read; raise SystemExit(not read(T0 / "summary.json")["gate_passed"])'
}
completed() { cpu -m swarm.ours_a28_train completed "$1"; }
remaining() { cpu -m swarm.ours_a28_train remaining "$1"; }
launch_next() {
    [[ ! -e queue/DRIVER_STOP ]] || return 0
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$1" \
        bash "$root/queue/a28.sh" "$2" "${3:-1}" > /dev/null 2>&1 < /dev/null &
}

case "$part" in
    notes)
        [[ -s results/a31/a32/H2/summary.json && -s queue/a31_h2.done ]]
        [[ ! -e queue/a28_after_h2.stop || -s queue/a35.done ]] || exit 75
        [[ ! -s results/a28/T0/notes.json ]] || exit 0
        limit=3580
        command=(-m swarm.ours_a28_teacher notes)
        ;;
    teacher)
        [[ -s results/a28/T0/notes.json ]]
        [[ ! -s results/a28/T0/summary.json ]] || exit 0
        limit=7160
        command=(-m swarm.ours_a28_eval teacher-check)
        ;;
    S-TW|BL-1TW)
        gate
        if [[ $part == BL-1TW ]]; then completed S-TW; fi
        if completed "$part"; then exit 0; fi
        limit=$(remaining "$part")
        (( limit > 30 )) || exit 125
        (( limit <= 7160 )) || limit=7160
        export SWARM_A22_LINK_SECONDS=$limit
        command=(-m swarm.ours_a28_train cell "$part")
        ;;
    heldout)
        gate
        completed S-TW
        completed BL-1TW
        [[ ! -s results/a28/T3/summary.json ]] || exit 0
        limit=7160
        command=(-m swarm.ours_a28_eval heldout)
        ;;
    *) exit 2 ;;
esac

mkdir -p "$TMPDIR"
repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
[[ -n "$repo" ]]
status=0
MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
    timeout -k 15s "${limit}s" "$python" -u -B "${command[@]}" || status=$?
CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a28_report
(( status == 0 )) || exit "$status"
case "$part" in
    notes) launch_next a28_t0_teacher teacher ;;
    teacher) if gate; then launch_next a28_S-TW_link1 S-TW; fi ;;
    S-TW|BL-1TW)
        if completed "$part"; then
            if [[ $part == S-TW ]]; then
                launch_next a28_BL-1TW_link1 BL-1TW
            else
                launch_next a28_t3 heldout
            fi
        elif (( $(remaining "$part") > 30 )); then
            next=$((link + 1))
            launch_next "a28_${part}_link$next" "$part" "$next"
        else
            exit 125
        fi
        ;;
esac
