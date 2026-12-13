#!/bin/bash
# One-off setup of /workspace/arr_swarm from the files staged in /tmp/swarm_ws. Refuses to run twice.
set -eu
R=/workspace/arr_swarm
S=/tmp/swarm_ws
if [ -e "$R" ]; then echo "EXISTS $R, nothing done"; exit 1; fi
mkdir -p $R/{code,data,ext,results,logs,queue,plan,rounds,adapters,prereg,amend,lit,paper}
cp $S/COMMON.md $S/CODEX_GOAL.md $S/DESIGN_v0.md $R/
cp $S/lit/*.md $R/lit/
printf '# STATE (append only)\n\n%s main line: workspace created; stage 0 (build and smoke) starts.\n' "$(date -u +%FT%TZ)" > $R/STATE.md
printf '# QUESTIONS (codex to main line; each entry starts with "## Q<nn>" and ends with the decision asked for)\n' > $R/QUESTIONS.md
printf '# ANSWERS (main line to codex; appended, never rewritten)\n' > $R/ANSWERS.md
# registration of stages 0 and 1: read-only copies with hashes
mkdir -p $R/prereg/stage01
cp $S/COMMON.md $S/CODEX_GOAL.md $S/DESIGN_v0.md $R/prereg/stage01/
( cd $R/prereg/stage01 && sha256sum COMMON.md CODEX_GOAL.md DESIGN_v0.md > SHA256SUMS && date -u +%FT%TZ > REGISTERED_AT )
chmod -R a-w $R/prereg/stage01
chmod a-w $R/COMMON.md $R/CODEX_GOAL.md $R/DESIGN_v0.md
# driver (new file next to the others; nothing existing is overwritten)
if [ ! -e /workspace/arr_sd_driver/run_swarm_loop.sh ]; then
  cp $S/run_swarm_loop.sh /workspace/arr_sd_driver/run_swarm_loop.sh
  chmod 755 /workspace/arr_sd_driver/run_swarm_loop.sh
fi
bash -n /workspace/arr_sd_driver/run_swarm_loop.sh
cat $R/prereg/stage01/SHA256SUMS $R/prereg/stage01/REGISTERED_AT
ls $R $R/lit
echo SETUP_OK
