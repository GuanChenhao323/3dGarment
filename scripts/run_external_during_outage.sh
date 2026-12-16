#!/usr/bin/env bash
# Reorder the independent jobs during the shared volume outage. Keep all device locks.
set -euo pipefail
umask 077
py=$1
study=$2
fits=$3
validation=$4
pred=$5
grade=$6
out=$7
rev=$8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""
exec 5>>"$study/external_fronts.lock"
flock -n 5
echo "$(date -Is) external during input outage, revision $rev"
exec 6>>"$study/reserved_e1.lock"
flock -n 6
test ! -s "$study/reserved_e1/harvest_sensitivity.json"
test ! -d "$study/reserved_e1/program"
test ! -d /home/nvme04/datasets/garment/garmentcode-v2/data
exec 7>>"$study/development.lock"
flock -n 7
exec 8>>"$study/validation8.lock"
flock -n 8
exec 9>>"$study/smoke_queue.lock"
flock -n 9
check_sources() {
    git diff --quiet --diff-filter=DMRTUXB "$rev" -- sewable/ scripts/ configs/
}
check_sources
source scripts/wait_stitch_device.sh
# This device was cleared for both external arms only. Never select a fallback.
gpu=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
[[ "$gpu" = "GPU-d10fad7d-382d-9e59-54ec-b64081ae78ab" ]]
nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | grep -Fxq "$gpu"
echo "$(date -Is) external device $gpu on index 1"
cmd=("$py" -B -u scripts/decode_external_8b.py "$study" "$fits" "$validation" "$pred" "$out")
nice -n19 "${cmd[@]}" audit
for arm in geometry program; do
    wait_stitch_device "$gpu" "external 112 $arm"
    check_sources
    echo "$(date -Is) starting external $arm"
    CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" "$arm"
done
check_sources
nice -n19 "${cmd[@]}" project
check_sources
nice -n19 "$py" -B -u scripts/grade_external_8b.py "$out" "$pred" "$grade"
echo "$(date -Is) external 112 complete"
