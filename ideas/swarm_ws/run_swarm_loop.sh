#!/bin/bash
# Round-based codex driver for the Swarm-RL workspace (copy of run_fcg_loop.sh with its own round prompt).
# usage: START=<n> MAX=<n> run_swarm_loop.sh <workspace> [stop_file]
# The model is read before every round from $MODEL_FILE (one line, default gpt-6.2-sol).
# Last line WAITING_GPU: wait for an event (a launch.sh job of this workspace ended, ANSWERS.md changed, or 3 h).
# Last line WAITING_APPROVAL: wait until a prereg/LOCKED* file newer than STATE.md exists.
# A usage limit or a capacity error does not consume the round number.
# Stops when the stop file exists (default <workspace>/queue/DRIVER_STOP, created by the main line only), at the
# deadline, at MAX rounds, or on an auth failure.
export PATH=/opt/nvm/versions/node/v24.16.0/bin:$PATH
ulimit -c 0
R=$1
STOPF=${2:-$R/queue/DRIVER_STOP}
MODEL_FILE=${MODEL_FILE:-/workspace/arr_sd_driver/CODEX_MODEL}
model_now() { m=$(head -1 "$MODEL_FILE" 2>/dev/null | tr -d "[:space:]"); echo "${m:-gpt-6.2-sol}"; }
MAX=${MAX:-600}
DEADLINE=${DEADLINE:-2027-01-31T00:00:00Z}
cd $R || exit 1
log() { echo "$(date -u +%FT%H:%MZ) $*" >> $R/logs/driver.log; }
last_line() { grep -v '^[[:space:]]*$' $R/STATE.md | tail -1; }
jobs_alive() { ps -eo args | grep -c "^bash /workspace/arr_sd_shared/launch.sh $R "; }
i=${START:-1}
while [ "$i" -le "$MAX" ]; do
  if [ -e "$STOPF" ]; then log "stop file $STOPF seen, stop"; break; fi
  if [ "$(date -u +%s)" -ge "$(date -u -d "$DEADLINE" +%s)" ]; then log "deadline $DEADLINE reached, stop"; break; fi
  while [ "$(last_line)" = "WAITING_APPROVAL" ] && [ -z "$(find $R/prereg -name 'LOCKED*' -newer $R/STATE.md 2>/dev/null)" ]; do
    if [ -e "$STOPF" ]; then break; fi
    sleep 600
  done
  if [ -e "$STOPF" ]; then log "stop file $STOPF seen, stop"; break; fi
  if [ "$(last_line)" = "WAITING_GPU" ]; then
    n0=$(jobs_alive); a0=${a_pre:-$(stat -c %Y $R/ANSWERS.md)}; t0=$(date +%s); why=""
    if [ "$n0" -eq 0 ]; then
      sleep 900; why="no job alive, 15 min"
    else
      while [ -z "$why" ]; do
        sleep 60
        n=$(jobs_alive); a=$(stat -c %Y $R/ANSWERS.md)
        if [ "$n" -lt "$n0" ]; then why="job ended"; fi
        if [ "$a" -ne "$a0" ]; then why="answer"; fi
        if [ $(( $(date +%s) - t0 )) -ge 10800 ]; then why="3 h"; fi
        if [ "$n" -gt "$n0" ]; then n0=$n; fi
      done
    fi
    log "wake: $why"
  fi
  r=$(printf "%03d" "$i")
  M=$(model_now)
  a_pre=$(stat -c %Y $R/ANSWERS.md)   # an answer written during the round wakes the next wait
  log "round $r start model=$M"
  timeout 3h codex exec -m "$M" -c model_reasoning_effort=high --skip-git-repo-check \
    --dangerously-bypass-approvals-and-sandbox -C $R -o $R/rounds/round_$r.md \
    "You are round $r of a long-running research build (UTC now: $(date -u +%FT%H:%MZ)). Read $R/COMMON.md and $R/CODEX_GOAL.md in full. Read the last 120 lines of $R/STATE.md (older lines are history), the latest file in rounds/, $R/QUESTIONS.md, and $R/ANSWERS.md (answers and rulings from the main line; they override your own earlier choices). Read $R/DESIGN_v0.md in round 001 and later only when a task needs it. Do not reread lit/ unless a task needs a specific fact from it. Continue the unfinished work in the order of CODEX_GOAL.md and save often. Launch GPU work only through /workspace/arr_shared/gpu_run.sh inside a detached /workspace/arr_sd_shared/launch.sh job, and never wait for a queued job inside this session. When only waiting is left, write at most three lines to STATE.md and make WAITING_GPU its last line: the driver wakes you when a job of this workspace ends or ANSWERS.md changes, so a waiting round writes no status files. Make WAITING_APPROVAL the last line only where CODEX_GOAL.md says so. Before you stop, append at most ten progress lines to STATE.md and end with a short summary. Obey every rule in COMMON.md." \
    < /dev/null > $R/logs/codex_round_$r.log 2>&1
  rc=$?
  log "round $r end rc=$rc"
  if [ $rc -ne 0 ] && tail -n 40 $R/logs/codex_round_$r.log | grep -qE "^(ERROR|error)[: ].*(401|Unauthorized|refresh_token|session has ended|Not logged in)|^Not logged in"; then log "AUTH FAILURE, stop"; break; fi
  if [ $rc -ne 0 ] && tail -n 40 $R/logs/codex_round_$r.log | grep -qiE "^(ERROR|error)[: ].*(usage limit|quota|rate limit reached)"; then log "usage limit, sleep 20 min, retry round $r"; sleep 1200; continue; fi
  if [ $rc -ne 0 ] && tail -n 40 $R/logs/codex_round_$r.log | grep -qiE "at capacity|overloaded|try again later"; then log "model at capacity, sleep 10 min, retry round $r"; sleep 600; continue; fi
  i=$((i+1))
  sleep 30
done
log "driver exit"
