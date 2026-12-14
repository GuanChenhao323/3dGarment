#!/usr/bin/env bash
set -euo pipefail
py=$1
pred=$2
refs=$3
control=$4
out=$5
rev=$6
[[ "$(realpath "$out")" == "$(realpath "$HOME")"/* ]]
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
exec 5>>"$out/run.lock"
flock -n 5
echo "$(date -Is) waiting for sealed paired readouts"
exec 6<"$control/read.lock"
flock -s 6
grep -Fq 'paired development amount checks complete' "$control/run.log"
test -s "$control/results/all.json"
for stage in first all; do
    git diff --quiet "$rev" -- sewable/ scripts/{run_paired_constant.sh,check_paired_constant.py,read_generated_amounts.py,read_paired_amounts.py}
    flags=()
    if [[ $stage == first ]]; then flags+=(--first); fi
    nice -n19 "$py" -B -u scripts/check_paired_constant.py "$pred" "$refs" "$control/results" "$out/results" "${flags[@]}"
done
echo "$(date -Is) constant gather comparison complete"
