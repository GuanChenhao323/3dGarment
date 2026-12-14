#!/usr/bin/env bash
# CPU diagnostic on the original paired generations. Never starts a decoder.
set -euo pipefail
py=$1
study=$2
fits=$3
pred=$4
refs=$5
out=$6
rev=$7
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
[[ "$(realpath "$out")" == "$(realpath "$HOME")"/* ]]
[[ "$(realpath "$pred")" != "$(realpath "$out")" ]]
test -s "$pred/plan.json"
test -s "$fits/preflight.json"
test -s "$refs"
exec 5>>"$out/read.lock"
flock -n 5
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ scripts/run_paired_amounts.sh \
        scripts/{read_generated_amounts,read_paired_amounts,continue_generated_geometry,decode_paired_development,predict_stitch_program,stitch_prefix,stitch_greedy,score_stitch_program,rematch_coupled_images,score_coupled_images,solve_local_seam_graph,score_rule_recovery,compare_visible_repairs,score_joint_runs,summarize_visual_mates}.py
}
check_sources
echo "$(date -Is) waiting for the paired development predictions"
# The continuation diagnostic holds the same lock long after validation ends.
# A sealed record allows read-only scoring while that diagnostic runs.
exec 6<"$pred/validation.lock"
until grep -Fq 'matched development validation complete' "$pred/run.log"; do
    if flock -s -w 60 6; then
        flock -u 6
        break
    fi
done
test -s "$pred/graded.json"
test -s "$pred/first/graded.json"
grep -Fq 'matched development validation complete' "$pred/run.log"
for n in 8 500; do
    check_sources
    nice -n19 "$py" -B -u scripts/read_generated_amounts.py "$study" "$pred" "$refs" "$out/results" --fits "$fits" --n "$n"
done
echo "$(date -Is) paired development amount checks complete"
