#!/usr/bin/env bash
# Resume the D-046 v2 validation on the research server after the standard one-record smoke.
set -euo pipefail
root="$HOME/sim_outputs/gen_v2_val"
data="$HOME/sim_outputs/sft"
repo="$HOME/cache/repo_main"
py="$HOME/venvs/sewable/bin/python"
runner="$(cd "$(dirname "$0")" && pwd)/run_chunked_validation.py"
revision=cb107c3b385807e7aa7517e2e17d1240db811677
config=configs/sft_qwen3vl_4b_gen_v2.yaml
cd "$repo"
exec 9>"$root/worker.lock"
flock -n 9 || exit 3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
test -f "$root/smoke/complete"
for arm in parity clean pert sparse ckpt5250_pert; do
    out="$root/$arm"
    [[ -f "$out/complete" ]] && continue
    view=len
    n=500
    batch=8
    adapter=final
    compare=()
    case "$arm" in
        parity) n=1; batch=1 ;;
        pert) view=pert ;;
        sparse) view=sparse ;;
        ckpt5250_pert) view=pert; adapter=checkpoint-5250; compare=(--compare "$root/pert/grade.json") ;;
    esac
    input="$data/freeze_v2_$view/sft.val.jsonl"
    digest=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["val_sha256"]["freeze_v2_"+sys.argv[2]+"/sft.val.jsonl"])' "$root/protocol.json" "$view")
    mkdir -p "$out"
    "$py" -u "$runner" --repo "$repo" --config "$config" --expected-rev "$revision" \
        --adapter "$HOME/sim_outputs/runs/gen_v2_4b/$adapter" --records "$input" --records-sha256 "$digest" \
        --batch-size "$batch" --limit "$n" --out "$out" >> "$out/predict.log" 2>&1
    CUDA_VISIBLE_DEVICES="" "$py" scripts/ablation_grade.py --raw "$out/raw.jsonl" --pred-records "$input" \
        --view "b=$input" --rules "$root/val_rules" "${compare[@]}" --out "$out/grade.json" > "$out/grade.log" 2>&1
    "$py" -c 'import json,sys; g=json.load(open(sys.argv[1])); assert g["views"]["b"]["n"]==int(sys.argv[2]) and g["view_check"]["views"]["b"]["ok"]' "$out/grade.json" "$n"
    if [[ "$arm" == parity ]]; then
        "$py" -c 'import json,sys; a,b=(json.loads(open(x).readline()) for x in sys.argv[1:]); assert a==b' "$out/raw.jsonl" "$root/smoke/raw.jsonl"
    fi
    date -u > "$out/complete"
done
