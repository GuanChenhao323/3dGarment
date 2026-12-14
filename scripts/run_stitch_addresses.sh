#!/usr/bin/env bash
# CPU-only replay of frozen generations after the original queue releases its slot.
set -euo pipefail
py=$1
study=$2
pred=$3
refs=$4
fit=$5
draw=$6
grade=$7
previous=$8
rev=$9
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
for root in "$fit" "$draw" "$grade"; do
    [[ "$(realpath "$root")" == "$(realpath "$HOME")"/* ]]
    test -s "$root/first/done.json"
done
test -s "$fit/all/done.json"
test -s "$pred/first/graded.json"
test -s "$previous/run.log"
exec 5>>"$grade/lookup.lock"
flock -n 5
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ scripts/run_stitch_addresses.sh \
        scripts/{fit_stitch_address_table,project_stitch_addresses,grade_stitch_addresses,decode_paired_development,predict_stitch_program,score_stitch_program,stitch_prefix,stitch_greedy,prepare_anonymous,probe_mate_length,score_coupled_images,score_joint_runs,score_rule_recovery,solve_local_seam_graph,rematch_coupled_images,compare_visible_repairs,compare_vertex_transfer,draw_port_stream,direct_gather_mode,summarize_visual_mates,seam_fragments}.py
}
check_sources
echo "$(date -Is) waiting for sealed generations and the earlier CPU queue"
exec 6<"$previous/run.lock"
flock -s 6
flock -u 6
test -s "$pred/graded.json"
grep -Fq 'matched development validation complete' "$pred/run.log"
check_sources
if [[ ! -s "$draw/all/done.json" ]]; then
    nice -n19 "$py" -B -u scripts/project_stitch_addresses.py "$study/paired" "$fit" "$draw" --validation "$pred"
fi
test -s "$draw/all/done.json"
check_sources
if [[ ! -s "$grade/all/done.json" ]]; then
    nice -n19 "$py" -B -u scripts/grade_stitch_addresses.py "$study/paired" "$refs" "$draw" "$grade" --validation "$pred"
fi
test -s "$grade/all/done.json"
echo "$(date -Is) paired stitch address controls complete"
