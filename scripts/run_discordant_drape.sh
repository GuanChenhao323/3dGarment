#!/usr/bin/env bash
# Reproduce the 2D-conditioned validation panel using the pinned native simulator.
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
root="$HOME/sim_outputs/gen_v2_val"
out="${1:-$root/discordant_drape}"
repo="$HOME/cache/repo_main"
py="$HOME/venvs/sewable/bin/python"
warp="$HOME/cache/garment-warp-src-63baf6855efdd89b2834b74640f84b3bb0d86b50"
dataset=/home/nvme04/datasets/garment/garmentcode-v2/data
native="$root/native_drape_pilot/garmentcode_native"
records="$HOME/sim_outputs/sft/freeze_sparse/sft.val.jsonl"
trace="$root/visible_repair/trace_sparse_500.jsonl"
cd "$repo"
test "$(git rev-parse HEAD)" = cb107c3b385807e7aa7517e2e17d1240db811677
export PYTHONPATH="$repo" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$out"
exec 8>"$out/run.lock"
flock -n 8 || exit 3
if [[ ! -f "$out/ids.txt" ]]; then
    "$py" "$scripts/select_discordant_seams.py" --trace "$trace" --pilot-ids "$root/paired_drape/ids.txt" --out "$out"
fi
while IFS= read -r gid; do
    IFS=: read -r batch body sid <<< "${gid//__/:}"
    for arm in raw model length; do
        dir="$out/$sid/$arm"
        mkdir -p "$dir"
        if [[ -s "$dir/export.json" ]]; then continue; fi
        extra=()
        case "$arm" in
            model) extra=(--predictions "$HOME/sim_outputs/gen_v1_val/sparse/raw.jsonl");;
            length) extra=(--predictions "$root/v1_intent_diagnostic/rule_sparse.jsonl");;
        esac
        "$py" "$scripts/export_repair_spec.py" --id "$gid:geo2con" --records "$records" \
            --native "$dataset/$batch/$body/$sid/${sid}_specification.json" \
            "${extra[@]}" --out "$dir/${sid}_specification.json" > "$dir/export.log"
        tail -1 "$dir/export.log" > "$dir/export.json"
    done
done < "$out/ids.txt"
PYTHONPATH="$warp:$HOME/GarmentCode:$repo" "$py" -u "$scripts/run_paired_drape.py" --ids "$out/ids.txt" \
    --dataset "$dataset" --variants "$out" --out "$out/simulations" --config "$native/batch0_config.yaml" \
    --texture "$HOME/GarmentCode/assets/img/fabric_texture.png" --system-dir "$native"
while IFS= read -r gid; do
    IFS=: read -r batch body sid <<< "${gid//__/:}"
    if [[ ! -s "$out/$sid/seam_curves.json" ]]; then
        "$py" "$scripts/trace_draped_seams.py" --simulations "$out/simulations" --reference "$out/simulations" \
            --spec "$dataset/$batch/$body/$sid/${sid}_specification.json" --traces "$trace" --out "$out/$sid/seam_curves.json"
    fi
done < "$out/ids.txt"
