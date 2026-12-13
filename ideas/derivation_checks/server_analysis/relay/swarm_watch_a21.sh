#!/bin/bash
# Exit on: new question, a STATE line about Amendment 21 (A/B/C recorded, predictions sealed, stopped), driver gone, or 10 h.
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=25 -o "HostKeyAlias=[174.27.185.39]:40038" -p 40038 root@174.27.65.87)
probe() {
  "${SSH[@]}" 'cd /workspace/arr_swarm && q=$(grep -c "^## Q" QUESTIONS.md); d=$(grep -ciE "Amendment 21.*(recorded|sealed|PREDICTIONS_A21B|stopped|failed|skipped)|PREDICTIONS_A21B" STATE.md); r=$(ps -eo cmd | grep -v grep | grep -c run_swarm_loop.sh); echo "Q=$q D=$d R=$r"' 2>/dev/null | grep -E "^Q="
}
start=$(probe); echo "$(date -u +%FT%TZ) start: $start"; t0=$(date +%s)
while :; do
  sleep 600
  now=$(probe) || continue; [ -z "$now" ] && continue
  case "$now" in *"R=0"*) echo "$(date -u +%FT%TZ) driver not running: $now"; exit 0;; esac
  if [ "${now%% R=*}" != "${start%% R=*}" ]; then echo "$(date -u +%FT%TZ) changed: $now"; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge 36000 ]; then echo "$(date -u +%FT%TZ) 10 h passed: $now"; exit 0; fi
done
