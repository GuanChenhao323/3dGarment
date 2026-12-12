#!/usr/bin/env bash
# CPU continuation for the image-only reranking study. Run in a new results root.
set -euo pipefail
py=$1
paired=$2
refs=$3
fit=$4
z=$5
d=$6
r=$7
s=$8
b=$9
base_score=${10:-"$b/score"}
base_shape=${11:-"$b/shape"}
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -s "$z/old/scores.csv"
test -s "$base_shape/scores.csv"
test -s "$z/panels/case_500.json"
exec 7>>"$z/finish.lock"
flock -n 7
run() {
    echo "$(date -Is) $1"
    "$py" -B -u "scripts/$1.py" "${@:2}"
}
run score_image_incidence "$paired" "$fit" "$z/graphs" "$z/structure"
run summarize_incidence_rules "$z/old" "$z/structure" "$z/independent"
run reuse_unchanged_drawings "$d" "$r" "$s" "$b/panels" "$base_score" "$base_shape" "$z" final
for part in pilot full; do
    opt=()
    if [[ "$part" == pilot ]]; then opt=(--pilot); fi
    run score_coupled_images "$paired" "$refs" "$z/draw" "$z/rules" "$z/old" "$z/panels" "$z/score" "${opt[@]}"
    run summarize_coupled_images "$z/old" "$z/score" "$z/structure" "$z/tables/$part" "${opt[@]}"
    run rematch_coupled_images "$paired" "$refs" "$z/draw" "$z/old" "$z/panels" "$z/score" "$z/shape" "${opt[@]}"
    run summarize_coupled_images "$z/old" "$z/score" "$z/structure" "$z/tables/${part}_shapes" --rematch "$z/shape" "${opt[@]}"
done
echo "$(date -Is) complete"
