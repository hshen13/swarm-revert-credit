#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
root=/workspace/arr_swarm
cd "$root"
python="$root/code/.venv/bin/python"

remaining() {
    "$python" -B -c '
import sys
from swarm.runtime import ROOT
from swarm.smoke_budget import gpu_holds
occupied = sum(int((stop - start).total_seconds()) + 1 for _, start, stop in gpu_holds(ROOT / "logs", sys.argv[1]))
print(int(sys.argv[2]) * 3600 - occupied - 20)
' "$1" "$2"
}

run_link() {
    local name=$1
    shift
    local seconds
    if [[ "$name" == browsecomp_smoke_* ]]; then
        seconds=$(remaining 'browsecomp_smoke_*.log' 4)
    else
        seconds=$(remaining 'smoke_v2_*.log' 11)
    fi
    if [[ ! -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; then
        if (( seconds < 60 )); then
            echo "Registered GPU cap reached before $name"
            return 0
        fi
        env -u CUDA_VISIBLE_DEVICES setsid nohup bash /workspace/arr_sd_shared/launch.sh "$root" "$name" \
            bash "$root/queue/smoke_v2.sh" "$@" >/dev/null 2>&1 </dev/null &
    fi
    until [[ -f "queue/$name.exit" && ! -f "queue/$name.running" ]]; do
        sleep 5
    done
    if [[ $(cat "queue/$name.exit") != 0 ]]; then
        echo "$name exited $(cat "queue/$name.exit")"
    fi
}

protocol() {
    local base=$1 dataset=$2 width=${3:-16}
    run_link "smoke_v2_${base}_${dataset}_b${width}" "$base" ours_v2 "$dataset" "$width"
}

fit_and_report() {
    "$python" -B -m swarm.ours_v2_metrics "$1"
    "$python" -B -m swarm.ours_v2_report
}

train() {
    local task=$1
    [[ -f "results/smoke_v2/offline/qwen35_9b_${task}.json" ]] || return 0
    run_link "smoke_v2_qwen35_9b_${task}_train_1" qwen35_9b ours_v2_train "$task" link 1
    if [[ -f "results/smoke_v2/training/$task/update_1/summary.json" ]]; then
        run_link "smoke_v2_qwen35_9b_${task}_train_2" qwen35_9b ours_v2_train "$task" link 2
    fi
}

t5_case() {
    local base=$1 case=$2
    run_link "browsecomp_smoke_${base}_${case}_collect" "$base" browsecomp_smoke collect "$case"
    if [[ -f "data/browsecomp_plus/runs/$base/$case/repeat0.json" ]]; then
        run_link "browsecomp_smoke_${base}_${case}_judge" qwen38 browsecomp_smoke score "$case" --policy "$base"
    fi
}

t5() {
    echo 'T5 GPU dispatch closed by Amendment 09'
    return 0
}

t5_amendment_08() {
    if [[ ! -s results/smoke_v2/t5/bm25_recall.json || ! -s plan/t5_judge_prompt.txt ]]; then
        echo "T5 waits for CPU preparation"
        return 0
    fi
    for base in qwen35_9b gemma4_12b; do
        t5_case "$base" smoke
    done
    if [[ ! -s results/smoke_v2/offline/qwen35_9b_T5.json ]]; then
        return 0
    fi
    for step in 1 2; do
        t5_case qwen35_9b "train$step"
        local input="$root/data/browsecomp_plus/runs/qwen35_9b/train$step/scored.json"
        [[ -s "$input" ]] || return 0
        run_link "browsecomp_smoke_qwen35_9b_update_$step" qwen35_9b ours_v2_train T5 update "$step" --rollout-path "$input"
        [[ -s "results/smoke_v2/training/T5/update_$step/summary.json" ]] || return 0
    done
    t5_case qwen35_9b evaluation
}

if [[ ${1:-} == retry-t2 ]]; then
    if [[ -s results/smoke_v2/training/T2/update_1/rollout.json &&
          ! -s results/smoke_v2/training/T2/update_1/summary.json ]] &&
       [[ $(cat queue/smoke_v2_qwen35_9b_T2_train_1.exit) == 1 ]] &&
       grep -q 'torch.OutOfMemoryError' logs/smoke_v2_qwen35_9b_T2_train_1.log; then
        run_link smoke_v2_qwen35_9b_T2_train_1_retry qwen35_9b ours_v2_train T2 link 1
    fi
    if [[ -s results/smoke_v2/training/T2/update_1/summary.json ]]; then
        run_link smoke_v2_qwen35_9b_T2_train_2 qwen35_9b ours_v2_train T2 link 2
    fi
    "$python" -B -m swarm.ours_v2_report
    exit 0
fi

# The first GPU ticket was submitted before the width addenda. The entry point
# interprets its original argument as the registered headline width.
"$python" -B -c '
from swarm.derived_setup import read
from swarm.ours_v2 import OUT, WIDTH
p = OUT / f"protocol/qwen35_9b/musique/b{WIDTH}/repeat0.json"
if not p.is_file():
    raise SystemExit("I6 plumbing did not produce a saved headline protocol repeat")
data = read(p)
if data["width"] != WIDTH:
    raise SystemExit("The saved protocol width differs from Amendment 07b")
r = data["rows"]
if not any(a["card_parsed"] for task in r for a in task["attempts"]):
    raise SystemExit("I6 plumbing produced no parsable cards")
if not any(c["cached_prompt_tokens"] for task in r for c in task["phases"]["check"]):
    raise SystemExit("I6 plumbing produced no probe prefix-cache hits")
'
fit_and_report qwen35_9b

if [[ ${1:-} == t5 ]]; then
    t5
    "$python" -B -m swarm.ours_v2_report
    exit 0
fi

for width in 4 8; do
    protocol qwen35_9b musique "$width"
done
train T1
run_link smoke_v2_qwen35_9b_spec_off qwen35_9b ours_v2_speculation off
run_link smoke_v2_qwen35_9b_spec_on qwen35_9b ours_v2_speculation on
"$python" -B -m swarm.ours_v2_report
for base in qwen35_9b gemma4_12b; do
    for dtype in float32 bfloat16; do
        run_link "smoke_v2_${base}_logits_${dtype}" "$base" ours_v2_attention equality "$dtype"
    done
    "$python" -B -m swarm.ours_v2_report
done

for base in qwen35_9b gemma4_12b; do
    for dataset in musique AIME26 HMMT26 arxivmath_training livecodebench; do
        if [[ $base == qwen35_9b && $dataset == musique ]]; then
            continue
        fi
        protocol "$base" "$dataset"
        fit_and_report "$base"
        if [[ "$base" == qwen35_9b ]]; then
            case "$dataset" in
                arxivmath_training) train T2 ;;
                livecodebench) train T4 ;;
            esac
        fi
    done
    run_link "smoke_v2_${base}_reference_width" "$base" ours_v2_attention timing bfloat16
    "$python" -B -m swarm.ours_v2_report
done
t5
"$python" -B -m swarm.ours_v2_report
