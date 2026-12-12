#!/usr/bin/env bash
# Fresh 4B, 8B and order smoke studies only, using one designated GPU serially.
set -euo pipefail
py=$1
small=$2
large=$3
edge=$4
gpu=$5
refs=$6
base=$7
test -s "$refs" && test "$(basename "$refs")" = sft.val.jsonl || exit 1
[[ "$gpu" == GPU-* ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=""
exec 5>>"$small/paired_driver.lock"
flock -n 5
source scripts/wait_stitch_device.sh
verify_driver() {
    git diff --quiet "$base" -- sewable/ scripts/{queue_stitch_smokes,wait_stitch_device,queue_stitch_8b,queue_edge_smoke,run_stitch_smoke_validation}.sh scripts/{train_stitch_program,predict_stitch_program,score_stitch_program,solve_local_seam_graph}.py
    git diff --quiet 616d837 -- sewable/gen/ scripts/train_stitch_program.py
}
verify_driver
for d in "$small" "$large"; do
    test ! -e "$d/score_validation8"
    for arm in geometry program; do test ! -e "$d/smoke/run_$arm"; done
done
test ! -e "$edge/validation8"
bash scripts/queue_edge_smoke.sh "$py" "$small" "$large" "$edge" "$gpu" "$refs" "$base" check
"$py" -B scripts/train_stitch_program.py "$small/smoke" "$small/holdout"
exec 9>>"$small/smoke_queue.lock"
flock -n 9
for arm in geometry program; do
    wait_stitch_device "$gpu" "4B train $arm"
    verify_driver
    test ! -e "$small/smoke/run_$arm"
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -B -u scripts/train_stitch_program.py "$small/smoke" "$small/holdout" --train "$arm" > "$small/smoke_$arm.log" 2>&1
    test -s "$small/smoke/run_$arm/final/adapter_model.safetensors"
    echo "$(date -Is) $arm finished" >> "$small/smoke_queue.log"
done
flock -u 9
bash scripts/run_stitch_smoke_validation.sh "$py" "$small" "$gpu" "$refs" "$base" >> "$small/validation8.log" 2>&1
bash scripts/queue_stitch_8b.sh "$py" "$small" "$large" "$gpu" "$refs" "$base" >> "$large/smoke_queue.log" 2>&1
bash scripts/queue_edge_smoke.sh "$py" "$small" "$large" "$edge" "$gpu" "$refs" "$base" >> "$edge/queue.log" 2>&1
echo "$(date -Is) sequential pilots complete"
