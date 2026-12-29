#!/bin/bash
set -eo pipefail
umask 077
job=$(cd "$(dirname "$0")" && pwd -P)
source "$job/../../clean_qa_20261221/environment.sh"
legacy=$root
ram=/dev/shm/arr_swarm_cross35/fit36
export TMPDIR="$ram/tmp"
mkdir -p "$TMPDIR"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$job"
choose() {
    case "$1" in hotpot|wiki) ;; *) exit 21 ;; esac
    work="$ram/$1"
    cd "$work"
    export PYTHONPATH="$work/code:$legacy/code:$legacy/code/tests"
    sha256sum -c --quiet "$job/$1/runtime.sha256"
    test ! -e "$job/STOP" && test ! -e "$job/../STOP" || exit 73
}
