#!/usr/bin/env bash
# Wait on the two fits, then grade a common first batch before completing the cohort.
set -euo pipefail
source scripts/wait_stitch_device.sh
py=$1
study=$2
fits=$3
pilot=$4
out=$5
gpu=$6
refs=$7
rev=$8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
cmd=("$py" -B -u scripts/decode_paired_development.py "$study" "$fits" "$pilot" "$out")
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ scripts/{run_paired_validation,wait_stitch_device}.sh \
        scripts/{decode_paired_development,check_paired_8b,prepare_stitch_8b,train_stitch_program,predict_stitch_program,stitch_greedy,stitch_prefix,score_stitch_program,solve_local_seam_graph,trace_sparse_repairs,compare_visible_repairs,seam_fragments}.py
    grep -Fq "waiting for 8B train geometry on $gpu" "$study/smoke_queue.log"
}
exec 6>>"$out/validation.lock"
flock -n 6
check_sources
CUDA_VISIBLE_DEVICES="" "${cmd[@]}" prepare
echo "$(date -Is) waiting for the paired development fits"
exec 7>>"$study/development.lock"
flock 7
grep -Fq 'both development fits complete' "$fits/run.log"
test -s "$fits/geometry.json"
test -s "$fits/program.json"
exec 8>>"$study/validation8.lock"
flock -n 8
exec 9>>"$study/smoke_queue.lock"
flock -n 9
for n in 8 500; do
    for arm in geometry program; do
        check_sources
        wait_stitch_device "$gpu" "paired validation $n $arm"
        check_sources
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" "$arm" --n "$n"
    done
    check_sources
    CUDA_VISIBLE_DEVICES="" "${cmd[@]}" score --n "$n" --refs "$refs"
done
echo "$(date -Is) matched development validation complete"
