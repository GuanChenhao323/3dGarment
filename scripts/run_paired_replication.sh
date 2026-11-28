#!/usr/bin/env bash
# Run after the official 500-design validation and earlier shared GPU work.
set -euo pipefail
root="$HOME/sim_outputs/gen_v2_val"
study="$root/paired_replication128"
repo="$HOME/cache/repo_main"
py="$HOME/venvs/sewable/bin/python"
src="$(cd "$(dirname "$0")" && pwd)"
cd "$repo"
exec 9>"$study/worker.lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
for arm in clean pert sparse ckpt5250_pert; do
    test -f "$root/$arm/complete"
    "$py" -c 'import json,sys; g=json.load(open(sys.argv[1])); assert g["views"]["b"]["n"]==500 and g["view_check"]["views"]["b"]["ok"]' "$root/$arm/grade.json"
done
for view in clean sparse; do
    digest=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["subsets_sha256"][sys.argv[2]])' "$study/protocol.json" "$view")
    PYTHONPATH="$repo" "$py" -u "$src/run_chunked_validation.py" --repo "$repo" --config configs/sft_qwen3vl_4b_gen_v2.yaml \
        --expected-rev cb107c3b385807e7aa7517e2e17d1240db811677 --adapter "$HOME/sim_outputs/runs/gen_v2_4b/final" \
        --records "$study/$view.jsonl" --records-sha256 "$digest" --batch-size 8 --limit 128 --out "$study/pred_$view"
done
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$(dirname "$src")" "$py" -u "$src/score_paired_replication.py" --study "$study" \
    --official-manifest "$root/clean/batch_protocol.json" --prior "$root/panel_shape_prior/clean16000.npz" \
    --bands "$root/nominal_seam_residuals/training_only.json"
