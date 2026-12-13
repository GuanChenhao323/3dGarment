#!/usr/bin/env bash
# One assigned device, two matched adapters. No reserved-image inference.
set -euo pipefail
source scripts/wait_stitch_device.sh
py=$1
study=$2
pilot=$3
out=$4
gpu=$5
base=$6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
exec 7>>"$study/development.lock"
flock -n 7
check_recipe() {
    git diff --quiet "$base" -- sewable/ scripts/wait_stitch_device.sh scripts/run_paired_development.sh \
        scripts/{train_stitch_program,prepare_stitch_8b,check_paired_8b,predict_stitch_program}.py configs/{stitch_8b_sha256.json,sft_qwen3vl_8b.yaml}
    grep -Fq "waiting for 8B train geometry on $gpu" "$study/smoke_queue.log"
}
record_training() {
    "$py" -B -u scripts/check_paired_8b.py "$study" "$out" "$1"
}
check_recipe
CUDA_VISIBLE_DEVICES="" record_training check
echo "$(date -Is) waiting for end of the constrained validation pilot"
exec 8>>"$study/validation8.lock"
flock 8
exec 9>>"$study/smoke_queue.lock"
flock -n 9
test -s "$pilot/grade/summary.json"
grep -Fq "Constrained validation complete" "$pilot/run.log"
for phase in stress geometry program; do
    check_recipe
    wait_stitch_device "$gpu" "paired development $phase"
    check_recipe
    if test "$phase" = stress; then
        CUDA_VISIBLE_DEVICES="$gpu" record_training stress
    else
        test ! -e "$study/paired/run_$phase"
        test ! -e "$out/$phase.log"
        echo "$(date -Is) training $phase"
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -B -u scripts/train_stitch_program.py "$study/paired" "$study/holdout" --train "$phase" > "$out/$phase.log" 2>&1
        CUDA_VISIBLE_DEVICES="" record_training "$phase"
    fi
done
echo "$(date -Is) both development fits complete"
