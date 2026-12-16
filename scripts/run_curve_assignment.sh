#!/usr/bin/env bash
# Continue an already launched CPU fit. Never start or restart training here.
set -euo pipefail
umask 077
if [[ $# != 11 && $# != 12 ]]; then
    echo "usage: $0 PY FEATURES DATA SERIAL PLAIN RELATIONS RECEIVER VECTORS ROOT PAIRED REFS [TRAIN_PID]" >&2
    exit 2
fi
py=$1
common=("$2" "$3" "$4" "$5" "$6")
receiver=$7
vectors=$8
root=$(realpath -e "$9")
paired=${10}
refs=${11}
pid=${12:-}
case "$root" in
    "$(realpath -e "$HOME/sim_outputs")"/*) ;;
    *) echo "Expected a private study directory" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="scripts:."
fit="$root/curve_assignment_v2"
test -s "$fit/small/done.json"
exec 9<"$fit"
flock -n 9
files=(scripts/{curve_assignment_loss,train_curve_assignment,draw_curve_assignment,grade_curve_assignment,check_plan_evidence}.py docs/curve-assignment-training.md)
revision=$(sha256sum "${files[@]}")
echo "post-fit driver $(git rev-parse HEAD)"
if [[ -n "$pid" ]]; then
    [[ "$pid" =~ ^[1-9][0-9]*$ ]]
    while [[ ! -s "$fit/full/done.json" ]]; do
        if ! kill -0 "$pid" 2>/dev/null; then
            test -s "$fit/full/done.json" && break
            echo "Trainer exited without a sealed fit" >&2
            exit 1
        fi
        if ! grep -aFq 'train_curve_assignment.py' "/proc/$pid/cmdline"; then
            test -s "$fit/full/done.json" && break
            echo "Unexpected training process" >&2
            exit 1
        fi
        sleep 30
    done
fi
test -s "$fit/full/done.json"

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

both curve_draw scripts/draw_curve_assignment.py "${common[@]}" "$receiver/full" "$vectors/full" "$root"
both curve_grade scripts/grade_curve_assignment.py "$paired" "$refs" "$root"
"$py" -B scripts/check_plan_evidence.py "$root" curves --first
"$py" -B scripts/check_plan_evidence.py "$root" curves
echo "complete curve study"
