#!/usr/bin/env bash
# Serialize the validation-only 2x2 feasibility experiment after the existing 8B queue.
set -euo pipefail
py=$1
small=$2
large=$3
root=$4
gpu=$5
refs=$6
base=$7
mode=${8:-queue}
src="$small/smoke"
study="$root/smoke"
inputs="$small/validation8/inputs.json"
out="$root/validation8"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=""
guard() {
    git diff --quiet "$base" -- sewable/ scripts/{edge_program,edge_reach,seam_reach,fit_edge_ablation,evaluate_edge_ablation,predict_stitch_program,score_stitch_program,solve_local_seam_graph,stitch_topology,compare_visible_repairs,repair_rectangular_panels,trace_sparse_repairs}.py scripts/queue_edge_smoke.sh
    test "$(basename "$refs")" = sft.val.jsonl
    test -s "$refs"
    "$py" -B - "$src" "$study" "$inputs" "$large" <<'PY'
import sys,itertools,json
from pathlib import Path
from fit_edge_ablation import check
from predict_stitch_program import digest,read
from edge_program import ARMS,ORDERS
src,study,inputs,large=map(Path,sys.argv[1:])
m=check(src,study)
x=read(inputs)
if not m["smoke"] or m["sizes"]!={"train":128,"val":32} or m["training"]!={"steps":16,"global_batch":8,"warmup_steps":0}:
    raise ValueError("Smoke training only")
if x["paired"]!=m["source"] or x["split"]!="val" or len(x["cases"])!=8 or x["max_new_tokens"]!=8192 or x["cases"]!=read(large/"validation8/inputs.json")["cases"]:
    raise ValueError("Unpaired smoke inputs")
source=src/"geometry.val.jsonl"
if digest(source)!=x["source"] or digest(source)!=read(src/"paired.json")["val"]["geometry"]["sha256"]:
    raise ValueError("Validation source changed")
with source.open() as f:
    for i,case in enumerate(x["cases"],1):
        row=json.loads(next(f))
        if case!={"rank":i,**{k:row[k] for k in ("images","garment_id","design_id")}}:
            raise ValueError("Smoke cases changed")
stats=read(study/"processor_check.json")
if len(stats)!=8 or {(s["order"],s["arm"],s["rank"]) for s in stats}!=set(itertools.product(ORDERS,ARMS,(1,50))):
    raise ValueError("Missing prefix checks")
for a in ARMS:
    if Path(read(src/(a+".json"))["model"]["id"]).name!="Qwen3-VL-4B-Instruct":
        raise ValueError("Wrong base model")
PY
}
guard
if [[ $mode == check ]]; then
    echo "Edge pilot preflight passed"
    exit 0
fi
test "$mode" = queue
exec 6>>"$root/queue.lock"
flock -n 6
test -f "$large/queue8b.lock"
echo "$(date -Is) waiting for 8B validation"
flock "$large/queue8b.lock" true
grep -q '8B smoke complete' "$large/smoke_queue.log"
test -s "$large/score_validation8/summary.json"
test ! -e "$out"
ready() {
    guard
    for k in 1 2 3; do
        sleep 5
        read -r free util < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
        echo "$(date -Is) $1 free=$free util=$util"
        if (( free < 68000 || util > 5 )); then
            echo "Busy card, stopping before $1"
            exit 1
        fi
    done
}
for order in links_first shapes_first; do
    for arm in geometry program; do
        test ! -e "$study/$order/run_$arm"
        ready "train $order $arm"
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -B -u scripts/fit_edge_ablation.py "$src" "$study" train "$order" "$arm" > "$root/train_${order}_$arm.log" 2>&1
        test -s "$study/$order/run_$arm/complete.json"
        echo "$(date -Is) trained $order $arm"
    done
done
for order in links_first shapes_first; do
    for arm in geometry program; do
        ready "predict $order $arm"
        CUDA_VISIBLE_DEVICES="$gpu" "$py" -B -u scripts/evaluate_edge_ablation.py "$src" "$study" "$inputs" "$out" predict "$order" "$arm"
    done
done
guard
"$py" -B -u scripts/evaluate_edge_ablation.py "$src" "$study" "$inputs" "$out" score "$refs"
test -s "$out/scores/reach.json"
echo "$(date -Is) edge smoke complete"
