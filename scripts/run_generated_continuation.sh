#!/usr/bin/env bash
# Diagnostic only. It must not overlap training, the original validation, or a busy GPU.
set -euo pipefail
source scripts/wait_stitch_device.sh
py=$1
study=$2
fits=$3
pred=$4
out=$5
gpu=$6
refs=$7
rev=$8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
[[ "$(realpath "$out")" == "$(realpath "$HOME")"/* ]]
test -f "$pred/validation.lock"
test -s "$pred/plan.json"
test -s "$fits/preflight.json"
test -s "$study/paired/paired.json"
test -s "$refs"
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ scripts/{run_generated_continuation,wait_stitch_device}.sh \
        scripts/{continue_generated_geometry,count_generated_spr,grade_generated_geometry,decode_paired_development,check_paired_8b,prepare_stitch_8b,train_stitch_program,predict_stitch_program,stitch_greedy,stitch_prefix,score_stitch_program,solve_local_seam_graph,trace_sparse_repairs,compare_visible_repairs,seam_fragments,audit_edge_capacity,audit_sewn_order,rematch_coupled_images,score_rule_recovery,stitch_topology,score_joint_runs,summarize_visual_mates}.py
}
check_sources
exec 5>>"$out/continue.lock"
flock -n 5
echo "$(date -Is) waiting for original validation"
exec 6<"$pred/validation.lock"
flock 6
test -s "$pred/graded.json"
test -s "$pred/first/graded.json"
test -s "$pred/grade/summary.json"
grep -Fq 'matched development validation complete' "$pred/run.log"
grep -Fq 'both development fits complete' "$fits/run.log"
exec 7<"$study/development.lock"
flock 7
exec 8<"$study/validation8.lock"
flock 8
exec 9<"$study/smoke_queue.lock"
flock 9
for n in 8 500; do
    check_sources
    wait_stitch_device "$gpu" "conditional relation continuation $n"
    check_sources
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -B -u scripts/continue_generated_geometry.py \
        "$study" "$pred" "$out/answers" --fits "$fits" --n "$n"
    check_sources
    CUDA_VISIBLE_DEVICES="" "$py" -B -u scripts/grade_generated_geometry.py \
        "$study" "$pred" "$refs" "$out/audit" --fits "$fits" --bridge "$out/answers" --n "$n"
    CUDA_VISIBLE_DEVICES="" "$py" -B scripts/count_generated_spr.py "$out/audit" --n "$n" > "$out/spr_$n.csv"
done
echo "$(date -Is) conditional development diagnostic complete"
