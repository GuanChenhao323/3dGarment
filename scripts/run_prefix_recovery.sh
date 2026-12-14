#!/usr/bin/env bash
# CPU-only secondary analysis after the full validation has finished.
set -euo pipefail
py=$1
study=$2
fits=$3
pred=$4
refs=$5
draw=$6
grade=$7
bands=$8
replay=$9
rev=${10}
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
for dir in "$draw" "$grade" "$bands" "$replay"; do
    [[ "$(realpath "$dir")" == "$(realpath "$HOME")"/* ]]
    test -s "$dir/first/done.json"
done
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ scripts/run_prefix_recovery.sh \
        scripts/{close_exhausted_prefix,grade_exhausted_prefix,gather_band_bound,audit_gather_bands,replay_gather_bands,score_rule_recovery,free_boundary_lengths,seam_reach,shared_endpoint_bound,shared_lengths,rematch_coupled_images,score_coupled_images,solve_local_seam_graph,decode_paired_development,score_stitch_program,predict_stitch_program,stitch_prefix,stitch_greedy,compare_vertex_transfer,direct_gather_mode}.py
}
exec 5>>"$replay/recovery.lock"
flock -n 5
check_sources
echo "$(date -Is) waiting for both 500-image arms"
exec 6<"$pred/validation.lock"
until grep -Fq 'matched development validation complete' "$pred/run.log"; do
    if flock -s -w 60 6; then
        flock -u 6
        break
    fi
done
test -s "$pred/graded.json"
grep -Fq 'matched development validation complete' "$pred/run.log"
run_stage() {
    local folder=$1
    shift
    check_sources
    if [[ ! -f "$folder/all/done.json" ]]; then
        nice -n19 "$py" -B -u "$@"
    fi
    test -s "$folder/all/done.json"
}
run_stage "$draw" scripts/close_exhausted_prefix.py "$study" "$fits" "$pred" "$draw" all
run_stage "$grade" scripts/grade_exhausted_prefix.py "$study" "$pred" "$draw" "$refs" "$grade"
run_stage "$bands" scripts/audit_gather_bands.py "$study" "$pred" "$grade" "$refs" "$bands"
run_stage "$replay" scripts/replay_gather_bands.py "$study" "$pred" "$grade" "$bands" "$refs" "$replay"
echo "$(date -Is) prefix and ratio checks complete"
