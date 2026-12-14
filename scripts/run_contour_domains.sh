#!/usr/bin/env bash
# Follow the sealed paired validation and prefix grades, without occupying a GPU.
set -euo pipefail
py=$1
study=$2
pred=$3
refs=$4
draw=$5
grade=$6
replay=$7
domains=$8
results=$9
rev=${10}
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
for dir in "$draw" "$grade" "$replay" "$domains" "$results"; do
    [[ "$(realpath "$dir")" == "$(realpath "$HOME")"/* ]]
    test -s "$dir/first/done.json"
done
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ scripts/run_contour_domains.sh \
        scripts/{audit_contour_domains,replay_contour_domains,contour_domains,audit_edge_capacity,gather_band_bound,replay_gather_bands,score_rule_recovery,guard_cut_geometry,seam_reach,shared_endpoint_bound,score_coupled_images,solve_local_seam_graph,score_stitch_program,predict_stitch_program,compare_vertex_transfer,direct_gather_mode,draw_port_stream,seam_fragments}.py
}
exec 5>>"$results/domains.lock"
flock -n 5
check_sources
echo "$(date -Is) waiting for paired development and prefix grades"
exec 6<"$replay/recovery.lock"
flock -s 6
for dir in "$draw" "$grade" "$replay"; do test -s "$dir/all/done.json"; done
test -s "$pred/graded.json"
flock -u 6
check_sources
if [[ ! -s "$domains/all/done.json" ]]; then
    nice -n 19 "$py" -B -u scripts/audit_contour_domains.py "$study/paired" "$refs" "$draw" "$grade" "$domains" --pred "$pred"
fi
test -s "$domains/all/done.json"
check_sources
if [[ ! -s "$results/all/done.json" ]]; then
    nice -n 19 "$py" -B -u scripts/replay_contour_domains.py "$study/paired" "$refs" "$draw" "$grade" "$domains" "$results" --pred "$pred"
fi
test -s "$results/all/done.json"
echo "$(date -Is) contour reassignment checks complete"
