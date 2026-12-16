#!/usr/bin/env bash
# Blind drawing starts after both its weights and the original paired drawings seal.
set -euo pipefail
umask 077
if [[ $# != 11 && $# != 13 ]]; then
    echo "usage: $0 PY FEATURES DATA SERIAL PLAIN RELATIONS RECEIVER VECTORS ROOT PAIRED REFS [FIT_PID ORIGINAL_DRIVER_PID]" >&2
    exit 2
fi
py=$1
common=("$2" "$3" "$4" "$5" "$6")
receiver=$7
vectors=$8
root=$(realpath -e "$9")
paired=${10}
refs=${11}
case "$root" in
    "$(realpath -e "$HOME/sim_outputs")"/*) ;;
    *) echo "Expected a private study directory" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="scripts:."
exec 9<"$root/bounded_centers"
flock -n 9
files=(scripts/{train_bounded_centers,draw_bounded_centers,grade_bounded_centers,check_bounded_evidence,centroid_probe,grade_curve_assignment}.py docs/bounded-centers.md)
revision=$(sha256sum "${files[@]}")
echo "bounded driver $(git rev-parse HEAD)"

await_stage() {
    local folder=$1 pid=$2 command=$3
    local done_file="$root/$folder/done.json"
    echo "checking $folder"
    while [[ ! -s "$done_file" ]]; do
        if [[ ! "$pid" =~ ^[1-9][0-9]*$ ]] || ! kill -0 "$pid" 2>/dev/null || ! grep -aFq "$command" "/proc/$pid/cmdline"; then
            test -s "$done_file" && break
            echo "Missing $folder with no corresponding producer" >&2
            exit 1
        fi
        sleep 45
    done
}
both() {
    local stage=$1
    shift
    local dest="$root/$stage"
    for part in first all; do
        [[ "$revision" == "$(sha256sum "${files[@]}")" ]]
        if [[ -s "$dest/$part/done.json" ]]; then
            echo "$stage $part already sealed"
            continue
        fi
        local args=()
        if [[ "$part" == first ]]; then args+=(--first); fi
        echo "begin $stage $part"
        "$py" -B "$@" "${args[@]}" >> "$root/$stage.log" 2>&1
        test -s "$dest/$part/done.json"
        echo "sealed $stage $part"
    done
}

await_stage bounded_centers/full "${12:-}" train_bounded_centers.py
await_stage curve_draw/all "${13:-}" run_curve_assignment.sh
both bounded_draw scripts/draw_bounded_centers.py "${common[@]}" "$receiver/full" "$vectors/full" "$root"
await_stage curve_grade/all "${13:-}" run_curve_assignment.sh
both bounded_grade scripts/grade_bounded_centers.py "$paired" "$refs" "$root"
"$py" -B scripts/check_bounded_evidence.py "$root"
echo "complete bounded comparison"
