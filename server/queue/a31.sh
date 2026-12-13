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
results=results/a31/a32
boundary_stop=queue/a31_a33_boundary.stop
[[ ! -e queue/DRIVER_STOP && -e /workspace/repro_similar/queue/GPU_RELEASED ]] || exit 75
[[ ${3:-} == a32 && ! -e queue/a31_a32.stop && -s data/oai_math/a32_labels.json ]] || exit 75
[[ $part != H1 || ! -e $boundary_stop ]] || exit 75
[[ -s results/preflight/qwen35_9b.json ]]
sha256sum -c data/oai_math/a32/{train,validation}.jsonl.sha256
for registration in amend/AMENDMENT_31_sixteen_agents_half_hour.md amend/AMENDMENT_32_oai_math_item_repair.md; do
    [[ -s "$registration.REGISTERED_AT" ]]
    read -r expected _ < "$registration.sha256"
    printf '%s  %s\n' "$expected" "$registration" | sha256sum -c -
done

case "$part" in
    cheap) ;;
    calibration) [[ -s "$results/cheap/summary.json" ]] || exit 75 ;;
    H1) [[ -s "$results/cheap/summary.json" && -s "$results/calibration.json" ]] || exit 75 ;;
    H2)
        [[ -s "$results/H1/summary.json" && -s results/a27/fit/qwen38/summary.json ]] || exit 75
        [[ ! -s amend/AMENDMENT_34_cone_onewave_audit.md.REGISTERED_AT || -s queue/a34.done ]] || exit 75
        if [[ -e queue/a31_h2.stop && ! -s "$results/H2/summary.json" ]]; then
            cpu -m swarm.ours_a31_run H2 --author-stopped
            cpu -m swarm.ours_a31_report
        fi
        ;;
    *) exit 2 ;;
esac
launch_part() {
    [[ ! -e queue/DRIVER_STOP && ! -e queue/a31_a32.stop ]] || return 0
    [[ $1 != H1 || ! -e $boundary_stop ]] || return 0
    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "a31_a32_${1}_link$2" \
        bash "$root/queue/a31.sh" "$1" "$2" a32 > /dev/null 2>&1 < /dev/null &
}

count_rows() (
    shopt -s nullglob
    rows=("$results/$part"/*/*/metrics.json)
    printf '%s\n' "${#rows[@]}"
)

if [[ $part == calibration && ! -s "$results/calibration.json" ]]; then
    reuse_status=0
    cpu -m swarm.ours_a31_run calibration --reuse-calibration || reuse_status=$?
    (( reuse_status == 0 || reuse_status == 3 )) || exit "$reuse_status"
    if (( reuse_status == 0 )); then cpu -m swarm.ours_a31_report; fi
fi

if [[ ! -s "$results/$part/summary.json" &&
      ( $part != calibration || ! -s "$results/calibration.json" ) ]]; then
    limit=$(cpu -m swarm.ours_a31_run "$part" --remaining)
    (( limit > 120 )) || exit 125
    (( limit <= 7160 )) || limit=7160
    mkdir -p "$TMPDIR"
    repo=$(cpu -m swarm.ours_v4_stage_a cached-model-spec qwen35_9b --value-only)
    [[ -n "$repo" ]]
    before=$(count_rows)
    status=0
    MAX_TRIES=1 bash /workspace/arr_sd_shared/fetch_then_run.sh "$repo" \
        timeout -k 15s "${limit}s" "$python" -u -B -m swarm.ours_a31_run "$part" \
        --limit "$((limit - 25))" || status=$?
    cpu -m swarm.ours_a31_report
    if (( status == 124 )); then
        after=$(count_rows)
        (( after > before )) || exit "$status"
        printf 'GPU hold timed out after saving %s rows. Continuing from saved rows.\n' "$((after - before))"
    else
        (( status == 0 )) || exit "$status"
    fi
fi

if [[ -s "$results/$part/summary.json" || ( $part == calibration && -s "$results/calibration.json" ) ]]; then
    case "$part" in
        cheap) launch_part calibration 1 ;;
        calibration) launch_part H1 1 ;;
        H1)
            if [[ -e $boundary_stop ]]; then
                :
            elif [[ -s results/a27/fit/qwen38/summary.json && ! -s amend/AMENDMENT_33_experiment_volume.md.REGISTERED_AT ]]; then
                launch_part H2 1
            elif [[ ! -s results/a27/fit/qwen38/summary.json && ! -e queue/DRIVER_STOP ]]; then
                setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a27_fit_qwen38 \
                    bash "$root/queue/a27_fit.sh" hold qwen38 > /dev/null 2>&1 < /dev/null &
            fi
            ;;
        H2)
            printf '%s\n' "$(date -u +%FT%TZ)" > queue/a31_h2.done
            if [[ ! -e queue/DRIVER_STOP ]]; then
                if [[ -e queue/a28_after_h2.stop && ! -s queue/a35.done ]]; then
                    [[ -x queue/a35.sh && -s results/a35/plan.json ]] || exit 75
                    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a35_b1_r1_link1 \
                        bash "$root/queue/a35.sh" 1 1 1 > /dev/null 2>&1 < /dev/null &
                else
                    setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" a28_t0_notes \
                        bash "$root/queue/a28.sh" notes > /dev/null 2>&1 < /dev/null &
                fi
            fi
            ;;
    esac
else
    launch_part "$part" "$((link + 1))"
fi
