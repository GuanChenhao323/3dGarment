#!/usr/bin/env bash
# One process at a time on the original paired development device.
set -euo pipefail
umask 077
source scripts/wait_stitch_device.sh
py=$1
study=$2
fits=$3
validation=$4
rev=$5
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""
cmd=("$py" -B -u scripts/paired_endpoint.py "$study" "$fits" "$validation")
gpu=$(awk '/waiting for paired validation 500 geometry on GPU-/ {print $NF}' "$validation/run.log" | sort -u)
[[ "$gpu" =~ ^GPU-[0-9a-f-]{36}$ ]]
grep -Fq "waiting for paired validation 500 program on $gpu" "$validation/run.log"
grep -Fq "waiting for 8B train geometry on $gpu" "$study/smoke_queue.log"
nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | grep -Fxq "$gpu"
exec 6>>"$study/reserved_e1.lock"
flock -n 6
exec 7>>"$study/development.lock"
flock -n 7
exec 8>>"$study/validation8.lock"
flock -n 8
exec 9>>"$study/smoke_queue.lock"
flock -n 9
check_sources() {
    git diff --quiet "$rev" -- sewable/ configs/ docs/reserved-e1.md \
        scripts/{run_reserved_endpoint,wait_stitch_device}.sh \
        scripts/{paired_endpoint,paired_controls,audit_harvest_eligibility,partition_paired_t2,decode_paired_development,check_paired_8b,prepare_stitch_8b,train_stitch_program,predict_stitch_program,stitch_greedy,stitch_prefix,score_stitch_program,solve_local_seam_graph,trace_sparse_repairs,compare_visible_repairs,seam_fragments,fit_stitch_address_table,project_stitch_addresses,grade_stitch_addresses,rematch_coupled_images,score_rule_recovery,score_coupled_images,direct_gather_mode,score_joint_runs,summarize_visual_mates}.py
}
echo "$(date -Is) paired E1 revision $rev"
check_sources
"${cmd[@]}" audit
for arm in geometry program; do
    check_sources
    wait_stitch_device "$gpu" "reserved E1 $arm"
    check_sources
    echo "$(date -Is) starting E1 $arm"
    CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" "$arm"
    echo "$(date -Is) finished E1 $arm"
done
check_sources
echo "$(date -Is) starting CPU comparison"
nice -n19 "${cmd[@]}" grade
echo "$(date -Is) reserved comparison complete"
