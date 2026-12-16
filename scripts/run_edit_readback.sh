#!/usr/bin/env bash
# Use only the frozen message-edit study. Optional last arguments wait for a CPU slot.
set -euo pipefail
umask 077
if [[ $# != 4 && $# != 6 ]]; then
    echo "usage: $0 PY PAIRED REFS MESSAGE_ROOT [BOUNDED_DRAW_DRIVER_PID DRAW_DIR]" >&2
    exit 2
fi
py=$1
paired=$2
refs=$3
root=$(realpath -e "$4")
case "$root" in
    "$(realpath -e "$HOME/sim_outputs")"/*) ;;
    *) exit 2 ;;
esac
export PYTHONPATH="scripts:." OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -s "$root/readback_draw/first/done.json"
exec 9<"$root/readback_draw"
flock -n 9
files=(scripts/{draw_edit_readback,grade_edit_readback,check_edit_readback,execute_message_edit,audit_message_edit}.py docs/edit-readback.md)
revision=$(sha256sum "${files[@]}")
echo "edit driver $(git rev-parse HEAD)"
if [[ $# == 6 ]]; then
    [[ "$5" =~ ^[1-9][0-9]*$ ]]
    echo "waiting for bounded drawing"
    while [[ ! -s "$6/all/done.json" ]]; do
        if ! kill -0 "$5" 2>/dev/null || ! grep -aFq 'run_bounded_centers.sh' "/proc/$5/cmdline"; then
            test -s "$6/all/done.json" && break
            echo "Missing drawing and inactive producer" >&2
            exit 1
        fi
        sleep 30
    done
fi
stage() {
    local where=$1
    shift
    [[ "$revision" == "$(sha256sum "${files[@]}")" ]]
    if [[ ! -s "$root/$where/done.json" ]]; then
        echo "begin $where"
        "$py" -B "$@"
        test -s "$root/$where/done.json"
    fi
    echo "sealed $where"
}
stage readback_draw/all scripts/draw_edit_readback.py "$root"
stage readback_grade/first scripts/grade_edit_readback.py "$paired" "$refs" "$root" --first
stage readback_grade/all scripts/grade_edit_readback.py "$paired" "$refs" "$root"
"$py" -B scripts/check_edit_readback.py "$root"
echo "complete readback"
