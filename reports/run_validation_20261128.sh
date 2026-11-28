#!/usr/bin/env bash
set -euo pipefail
root="$HOME/sim_outputs/gen_v2_val"
data="$HOME/sim_outputs/sft"
py="$HOME/venvs/sewable/bin/python"
repo="$HOME/cache/repo_main"
cfg=configs/sft_qwen3vl_4b_gen_v2.yaml
cd "$repo"
exec 9>"$root/worker.lock"; flock -n 9 || exit 3
test "$(git rev-parse HEAD)" = cb107c3b385807e7aa7517e2e17d1240db811677
test -s "$root/protocol.json"
test -s "$root/val_rules/selected.jsonl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
claim=""
release() { if [[ -n "$claim" ]]; then rmdir "$claim"; claim=""; fi; }
trap release EXIT
log() { date -u "+%FT%TZ $*"; }
get_card() {
  while true; do
    while read -r idx uuid mem util; do
      [[ "$mem" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] || continue
      if (( mem < 1000 && util <= 5 )) && mkdir "$HOME/cache/card_$idx.claim" 2>/dev/null; then
        claim="$HOME/cache/card_$idx.claim"
        if [[ -n "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)" ]]; then release; continue; fi
        card="$uuid"; return
      fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    sleep 60
  done
}
for task in smoke clean pert sparse ckpt5250_pert; do
  dir="$root/$task"
  if [[ -f "$dir/complete" ]]; then continue; fi
  cond=len; adapter=final; n=500; batch=8; extra=()
  case "$task" in
    smoke) n=1; batch=1 ;;
    pert) cond=pert ;;
    sparse) cond=sparse ;;
    ckpt5250_pert) cond=pert; adapter=checkpoint-5250; extra=(--compare "$root/pert/grade.json") ;;
  esac
  rec="$data/freeze_v2_$cond/sft.val.jsonl"
  log "waiting for idle GPU for $task"
  get_card
  mkdir -p "$dir"
  log "starting $task $card"
  CUDA_VISIBLE_DEVICES="$card" "$py" scripts/predict_sft.py --config "$cfg" --records "$rec" --adapter "$HOME/sim_outputs/runs/gen_v2_4b/$adapter" --out "$dir" --limit "$n" --batch-size "$batch" > "$dir/predict.log" 2>&1
  release
  "$py" -c 'import json,sys,itertools; rows=[json.loads(x) for x in open(sys.argv[1])]; ids=[json.loads(x)["id"] for x in itertools.islice(open(sys.argv[2]),int(sys.argv[3]))]; assert [r["id"] for r in rows]==ids and all(r["text"].strip() for r in rows)' "$dir/raw.jsonl" "$rec" "$n"
  CUDA_VISIBLE_DEVICES="" "$py" scripts/ablation_grade.py --raw "$dir/raw.jsonl" --pred-records "$rec" --view "b=$rec" --rules "$root/val_rules" "${extra[@]}" --out "$dir/grade.json" > "$dir/grade.log" 2>&1
  "$py" -c 'import json,sys; g=json.load(open(sys.argv[1])); assert g["views"]["b"]["n"]==int(sys.argv[2]) and g["view_check"]["views"]["b"]["ok"]' "$dir/grade.json" "$n"
  date -u > "$dir/complete"
  log "finished $task"
done
