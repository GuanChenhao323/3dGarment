#!/usr/bin/env bash
# Run single-threaded CPU repair scoring after the official scorer completes each arm.
set -euo pipefail
official=${1:?official validation directory}
repairs=${2:?paired repair directory}
named=${3:?named-edge prediction directory}
compare=${4:?path to compare_endpoint_repairs.py}
python_bin=${5:-python}
here="$(cd -- "$(dirname -- "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for view in clean pert sparse ckpt5250_pert; do
    case "$view" in
        pert|ckpt5250_pert) named_view=broad ;;
        *) named_view="$view" ;;
    esac
    while [[ ! -s "$official/$view/complete" ]]; do sleep 45; done
    for cap in 6 461; do
        nice -n 16 "$python_bin" "$here/evaluate_frozen_repair.py" \
            --decoded "$official/$view" --clean-decoded "$official/clean" \
            --repair-roster "$repairs/guarded_sparse/protocol.json" --weights "$repairs/paired.npz" \
            --calibration "$repairs/donor_route/calibration.json" --named "$named/v2${named_view}_named_edges.jsonl" \
            --named-source "$named/v2${named_view}_named_edges_input.json" --out "$repairs/final_v2_repair_$view" --limit "$cap"
    done
    arms=()
    if [[ "$view" == ckpt5250_pert ]]; then
        for policy in old switch conditional; do
            arms+=(--arm "final_$policy" "generator_$policy" "$repairs/final_v2_repair_pert" -)
            arms+=(--arm "ckpt5250_$policy" "generator_$policy" "$repairs/final_v2_repair_ckpt5250_pert" -)
        done
        "$python_bin" "$compare" "${arms[@]}" --reference final_conditional --out "$repairs/final_vs_ckpt5250_repair_broad.json"
    else
        for arm in generator_old generator_switch generator_conditional named_conditional length_conditional; do
            arms+=(--arm "$arm" "$arm" "$repairs/final_v2_repair_$view" "$repairs/final_v2_repair_clean")
        done
        "$python_bin" "$compare" "${arms[@]}" --reference generator_conditional --out "$repairs/final_v2_repair_${view}_twins.json"
    fi
done
