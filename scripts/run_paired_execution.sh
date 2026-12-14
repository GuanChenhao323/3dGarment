#!/usr/bin/env bash
set -euo pipefail
py=$1
pred=$2
control=$3
constant=$4
out=$5
rev=$6
[[ "$(realpath "$out")" == "$(realpath "$HOME")"/* ]]
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
exec 7>>"$out/run.lock"
flock -n 7
echo "$(date -Is) waiting for paired constant comparison"
exec 8<"$constant/run.lock"
flock -s 8
grep -Fq 'constant gather comparison complete' "$constant/run.log"
test -s "$constant/results/all/done.json"
test -s "$control/results/all.json"
for part in first all; do
    git diff --quiet "$rev" -- sewable/ scripts/{run_paired_execution.sh,measure_paired_execution.py,check_paired_constant.py,read_generated_amounts.py,read_paired_amounts.py,solve_local_seam_graph.py,score_coupled_images.py,repair_rectangular_panels.py,score_stitch_program.py}
    flags=()
    if [[ $part == first ]]; then flags+=(--first); fi
    nice -n19 "$py" -B -u scripts/measure_paired_execution.py "$pred" "$control/results" "$constant/results" "$out/results" "${flags[@]}"
done
echo "$(date -Is) paired execution measured"
