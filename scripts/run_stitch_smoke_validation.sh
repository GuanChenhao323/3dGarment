#!/usr/bin/env bash
# Queue once, after the existing 4B smoke trainer has locked its queue.
set -euo pipefail
python_bin=$1
study=$2
gpu=$3
refs=$4
base=$5
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$study/validation8.lock"
flock -n 8
exec 9>>"$study/smoke_queue.lock"
echo "$(date -Is) waiting for smoke training"
flock 9
check_code() {
    git diff --quiet "$base" -- sewable/ scripts/predict_stitch_program.py \
        scripts/score_stitch_program.py scripts/solve_local_seam_graph.py \
        scripts/train_stitch_program.py scripts/run_stitch_smoke_validation.sh || {
        echo "Study code changed"
        exit 1
    }
}
check_code
for arm in geometry program; do
    test -s "$study/smoke/run_$arm/final/adapter_model.safetensors"
    grep -Fq "$arm finished" "$study/smoke_queue.log"
done
test ! -e "$study/score_validation8"
"$python_bin" -B scripts/train_stitch_program.py "$study/smoke" "$study/holdout"
"$python_bin" -B scripts/predict_stitch_program.py "$study/smoke" "$study/validation8" prepare "$study/holdout" --split val --n 8
for arm in geometry program; do
    check_code
    for k in 1 2 3; do
        sleep 5
        read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
        echo "$(date -Is) $arm free=$free util=$util"
        if (( free < 68000 || util > 5 )); then
            echo "Card busy, stopped before $arm"
            exit 1
        fi
    done
    "$python_bin" -B -u scripts/predict_stitch_program.py "$study/smoke" "$study/validation8" predict "$arm" --batch 2
done
check_code
CUDA_VISIBLE_DEVICES="" "$python_bin" -B -u scripts/score_stitch_program.py "$study/validation8" "$refs" "$study/score_validation8"
test -s "$study/score_validation8/summary.json"
echo "$(date -Is) paired smoke validation complete"
