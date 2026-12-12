#!/usr/bin/env bash
# Start after the 4B smoke validation has taken its lock. One designated device only.
set -euo pipefail
python_bin=$1
small=$2
study=$3
gpu=$4
refs=$5
base=$6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$gpu"
exec 7>>"$study/queue8b.lock"
flock -n 7
guard() {
    git diff --quiet "$base" -- sewable/ scripts/train_stitch_program.py scripts/predict_stitch_program.py \
        scripts/score_stitch_program.py scripts/solve_local_seam_graph.py scripts/run_stitch_smoke_validation.sh \
        scripts/queue_stitch_8b.sh scripts/prepare_stitch_8b.py configs/stitch_8b_sha256.json configs/sft_qwen3vl_8b.yaml
    test "$(realpath "$study/holdout")" = "$(realpath "$small/holdout")"
    "$python_bin" -B - "$study" "$small" <<'PY'
from pathlib import Path
from predict_stitch_program import digest,read
import sys
study,small=map(Path,sys.argv[1:])
if read(study/"verified.json")!={"lock":digest(Path("configs/stitch_8b_sha256.json")),**{k:digest(study/k/"paired.json") for k in ("smoke","paired")}}:
    raise ValueError("Missing or changed 8B verification")
a,b=[read(path/"validation8/inputs.json") for path in (study,small)]
if a["cases"]!=b["cases"] or a["split"]!="val" or b["split"]!="val" or len(a["cases"])!=8:
    raise ValueError("Different smoke inputs")
for arm in ("geometry","program"):
    cfg=read(study/"smoke"/(arm+".json"))
    if cfg["model"]["id"].split("/")[-1]!="Qwen3-VL-8B-Instruct" or cfg["train"]["epochs"]!=1 or cfg["train"]["grad_accum"]!=8:
        raise ValueError("Unexpected training configuration")
PY
}
guard
echo "$(date -Is) waiting for 4B validation"
flock "$small/validation8.lock" true
grep -q "paired smoke validation complete" "$small/validation8.log"
test -s "$small/score_validation8/summary.json"
exec 9>>"$study/smoke_queue.lock"
flock -n 9
for arm in geometry program; do
    guard
    test ! -e "$study/smoke/run_$arm"
    for k in 1 2 3; do
        sleep 5
        read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
        echo "$(date -Is) $arm free=$free util=$util"
        if (( free < 68000 || util > 5 )); then
            echo "Card busy, stop before $arm"
            exit 1
        fi
    done
    "$python_bin" -B -u scripts/train_stitch_program.py "$study/smoke" "$study/holdout" --train "$arm" > "$study/smoke_$arm.log" 2>&1
    test -s "$study/smoke/run_$arm/final/adapter_model.safetensors"
    echo "$(date -Is) $arm finished"
done
flock -u 9
bash scripts/run_stitch_smoke_validation.sh "$python_bin" "$study" "$gpu" "$refs" "$base" > "$study/validation8.log" 2>&1
echo "$(date -Is) 8B smoke complete"
