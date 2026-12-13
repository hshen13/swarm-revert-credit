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

block=$1
index=$2
link=$3
plan=results/a35/plan.json
registration=amend/AMENDMENT_35_reference_cap_4096.md
[[ ! -e queue/DRIVER_STOP && ! -s queue/a35.done ]]
[[ -s results/a31/a32/H2/summary.json && -s queue/a31_h2.done && -s "$registration.REGISTERED_AT" ]]
[[ -e /workspace/repro_similar/queue/GPU_RELEASED ]]
read -r expected _ < "$registration.sha256"
printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
jq -e '.passed == true' results/a35/request_check.json >/dev/null
jq -er '.request_check | "\(.sha256)  \(.path)"' "$plan" | sha256sum -c -
base=$(jq -er --arg b "$block" '.blocks[$b].base' "$plan")
[[ -s "results/preflight/$base.json" ]]
mapfile -t labels < <(jq -er --arg b "$block" '.blocks[$b].order[]' "$plan")
label=${labels[index-1]}
case "$label" in
    direct-4096) slug=direct ;;
    default-4096) slug=default-thinking ;;
    'S u8') slug=S ;;
    *) exit 2 ;;
esac
folder=results/a35/block_$block/$slug

launch_next() {
    [[ ! -e queue/DRIVER_STOP ]] || return 0
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a35_b${1}_r${2}_link$3" \
        bash "$root/queue/a35.sh" "$1" "$2" "$3" > /dev/null 2>&1 < /dev/null &
}

report() {
    CUDA_VISIBLE_DEVICES='' flock "$root/queue/varcomp_report.lock" "$python" -B -m swarm.ours_a35_report "$block" "$@"
}

record_block() {
    [[ ! -s "queue/a35_block_$block.done" ]] || return 0
    local now
    now=$(date -u +%FT%TZ)
    printf '%s\n' "$now" > "queue/a35_block_$block.done"
    printf '%s Amendment 35 block %s recorded%s.\nWAITING_GPU\n' "$now" "$block" "${1:-}" >> STATE.md
}

close() {
    report "$@"
    local note= now
    if [[ ${1:-} == --cap-reached ]]; then note=' (GPU cap reached)'; fi
    record_block "$note"
    now=$(date -u +%FT%TZ)
    printf '%s\n' "$now" > queue/a35.done
    printf '%s Amendment 35 closed.\nWAITING_GPU\n' "$now" >> STATE.md
    [[ ! -e queue/DRIVER_STOP ]] || return 0
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a28_t0_notes \
        bash "$root/queue/a28.sh" notes > /dev/null 2>&1 < /dev/null &
}

finished() {
    [[ -s "$folder/dev50/a25_summary.json" && -s "$folder/H300/a25_summary.json" ]]
}

rows() {
    [[ -d "$folder" ]] || { printf '0\n'; return; }
    find "$folder" -name 'musique_*.json' -o -name 'hotpot_*.json' | wc -l
}

if ! finished; then
    limit=$(cpu -m swarm.ours_a35 budget)
    if (( limit <= 30 )); then
        close --cap-reached
        exit 0
    fi
    (( limit <= 7160 )) || limit=7160
    mkdir -p "$TMPDIR"
    repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec "$base" --value-only)
    [[ -n "$repo" ]]
    before=$(rows)
    bash "$root/queue/wait_gpu_a69.sh" 'A35' >/dev/null
    [[ ! -e queue/DRIVER_STOP ]] || exit 0
    status=0
    MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
        timeout -k 15s "${limit}s" "$python" -u -B -m swarm.ours_a35 evaluate "$block" "$label" || status=$?
    [[ ! -e queue/DRIVER_STOP ]] || exit "$status"
    if ! finished; then
        if (( $(cpu -m swarm.ours_a35 budget) <= 30 )); then
            close --cap-reached
        elif (( status == 124 && $(rows) > before )); then
            launch_next "$block" "$index" "$((link + 1))"
        else
            printf 'A35 block %s row %s exited before both splits completed (status %s).\n' "$block" "$label" "$status" >&2
            exit 1
        fi
        exit 0
    fi
fi

if (( index < ${#labels[@]} )); then
    launch_next "$block" "$((index + 1))" 1
elif (( block < 3 )); then
    report
    record_block
    launch_next "$((block + 1))" 1 1
else
    close
fi
