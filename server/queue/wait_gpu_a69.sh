#!/usr/bin/env bash
# Check GPU readiness before the timed workload starts.
set -euo pipefail
ulimit -c 0

consecutive=0
reported=0
stage=${1:-A69}
while :; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || used=unavailable
    now=$(date -u +%FT%TZ)
    if [[ $used =~ ^[0-9]+$ ]] && (( used < 2048 )); then
        consecutive=$((consecutive + 1))
    else
        consecutive=0
        if (( ! reported )) && [[ $stage == A69 && $now > 2026-12-03T05:59:59Z ]]; then
            printf '%s A69 GPU memory still above the readiness limit or unavailable (%s MiB).\nWAITING_GPU\n' \
                "$now" "$used" >> /workspace/arr_swarm/STATE.md
            reported=1
        fi
    fi
    printf '%s %s GPU memory %s MiB, %s/3 checks below 2 GiB\n' "$now" "$stage" "$used" "$consecutive" >&2
    if (( consecutive == 3 )); then
        printf '%s\n' "$used"
        exit 0
    fi
    sleep 90
done
