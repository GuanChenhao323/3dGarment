#!/usr/bin/env bash
# Paired development replay only. Reuse the original device, inputs and adapters.
set -euo pipefail
source scripts/wait_stitch_device.sh
py=$1
study=$2
audit=$3
out=$4
gpu=$5
refs=$6
base=$7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
exec 7>>"$out/pilot.lock"
flock -n 7
exec 8>>"$study/validation8.lock"
flock -n 8
exec 9>>"$study/smoke_queue.lock"
flock -n 9
guard_prefix_study() {
    git diff --quiet "$base" -- sewable/ scripts/wait_stitch_device.sh scripts/run_prefix_pilot.sh \
        scripts/{audit_stitch_prefix,predict_stitch_program,predict_stitch_prefix,score_stitch_program,stitch_prefix,stitch_greedy,solve_local_seam_graph}.py
    grep -Fq "waiting for 8B train geometry on $gpu" "$study/smoke_queue.log"
    test -s "$audit/done.json"
}
guard_prefix_study
CUDA_VISIBLE_DEVICES="" "$py" -B -m pytest -q -p no:cacheprovider tests/test_stitch_prefix.py tests/test_stitch_greedy.py
for arm in geometry program; do
    guard_prefix_study
    wait_stitch_device "$gpu" "constrained pilot $arm"
    guard_prefix_study
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -B -u scripts/predict_stitch_prefix.py "$study" "$audit" "$out/pred" "$arm"
done
guard_prefix_study
CUDA_VISIBLE_DEVICES="" "$py" -B -u scripts/score_stitch_program.py "$out/pred" "$refs" "$out/grade"
echo "Constrained validation complete"
