#!/usr/bin/env bash
# Follow an existing training run. This script never launches a fit.
set -euo pipefail
umask 077
if [[ $# != 12 ]]; then
    echo "usage: $0 PY FEATURES DATA SERIAL PLAIN RELATIONS RECEIVER VECTORS ROOT PAIRED REFS PID" >&2
    exit 2
fi
py=$1
receiver=$7
vectors=$8
root=$(realpath -e "$9")
paired=${10}
refs=${11}
pid=${12}
[[ $pid =~ ^[1-9][0-9]*$ ]]
[[ $root = "$(realpath -e "$HOME/sim_outputs")"/* ]]
fit="$root/orbit_fit"
test -s "$fit/small/done.json"
exec 9<"$fit"
flock -n 9
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=scripts:.
files=(scripts/{orbit_margin,train_orbit_margin,draw_orbit_margin,grade_orbit_margin,train_curve_assignment,curve_assignment_loss,grade_curve_assignment,draw_curve_assignment}.py docs/orbit-{margin,training}.md)
revision=$(sha256sum "${files[@]}")
echo "started $(git rev-parse HEAD)"
while [[ ! -s "$fit/full/done.json" ]]; do
    if ! grep -aFq 'train_orbit_margin.py' "/proc/$pid/cmdline"; then
        test -s "$fit/full/done.json" && break
        echo "Missing trainer or unfinished fit" >&2
        exit 1
    fi
    sleep 30
done
draw=("$2" "$3" "$4" "$5" "$6" "$receiver/full" "$vectors/full" "$root")
for part in first all; do
    flags=()
    if [[ $part = first ]]; then flags+=(--first); fi
    for step in draw grade; do
        dest="$root/orbit_$step/$part/done.json"
        [[ "$revision" = "$(sha256sum "${files[@]}")" ]]
        if [[ -s "$dest" ]]; then
            echo "sealed $step $part"
            continue
        fi
        echo "begin $step $part"
        if [[ $step = draw ]]; then
            "$py" -B scripts/draw_orbit_margin.py "${draw[@]}" "${flags[@]}"
        else
            "$py" -B scripts/grade_orbit_margin.py "$paired" "$refs" "$root" "${flags[@]}"
        fi
        test -s "$dest"
        sha256sum "$dest"
    done
done
echo "complete"
