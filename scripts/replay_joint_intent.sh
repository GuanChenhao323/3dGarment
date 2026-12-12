#!/usr/bin/env bash
# One CPU, one stage at a time. The fit and its two image-only decodes must be complete.
set -euo pipefail
py=$1
paired=$2
refs=$3
features=$4
study=$5
base=$6
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}"
[[ "$study" = "$HOME/"* && "$refs" = */sft.val.jsonl ]]
exec 6>>"$study/replay.lock"
flock -n 6
verify() {
    git diff --quiet "$base" -- sewable/ scripts/replay_joint_intent.sh scripts/{fit_joint_intent,decode_conditioned_graphs,draw_image_incidence,infer_joint_intent,score_image_incidence,grade_joint_intent,evaluate_joint_drawings,score_incidence_rules,couple_image_drawings,generate_coupled_panels,coupled_drawing,score_coupled_images,rematch_coupled_images,solve_local_seam_graph}.py
    test -s "$study/geometry/decode/graphs.json"
    test -s "$study/program/decode/graphs.json"
}
step() {
    verify
    local script=$1
    shift
    echo "$(date -Is) $script"
    "$py" -B -u "scripts/$script.py" "$@"
}
for arm in geometry program; do
    echo "$(date -Is) $arm"
    fit="$study/$arm"
    root="$fit/reranked"
    if [[ ! -f "$root/graphs/protocol.json" ]]; then
        step decode_conditioned_graphs "$fit" "$fit/decode" "$root/graphs"
    fi
    if [[ ! -f "$root/draw/protocol.json" ]]; then
        step draw_image_incidence "$paired" "$features" "$fit" "$root/graphs" "$root/draw"
    fi
    if [[ ! -f "$root/rules/protocol.json" ]]; then
        step infer_joint_intent "$features" "$study" "$arm" "$root/graphs" "$root/draw" "$root/rules"
    fi
    if [[ ! -f "$root/structure/protocol.json" ]]; then
        step score_image_incidence "$paired" "$fit" "$root/graphs" "$root/structure"
    fi
done
args=("$paired" "$refs" "$features" "$study" "$study/evaluation")
if [[ ! -s "$study/evaluation/pilot/contrasts.csv" ]]; then
    step grade_joint_intent "${args[@]}" --pilot
fi
step grade_joint_intent "${args[@]}"
echo "$(date -Is) complete"
