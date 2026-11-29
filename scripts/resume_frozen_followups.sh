#!/usr/bin/env bash
# Resume registered studies using completed artifacts across worker handoffs.
set -euo pipefail
task=${1:?choose per-view, audit, repair or replication}
root="$HOME/sim_outputs/gen_v2_val"
data="$HOME/sim_outputs/sft"
repo="$HOME/cache/repo_main"
py="$HOME/venvs/sewable/bin/python"
chain="$root/repair_then_edit"
rel="$root/released_seam_reference/source"
route="$HOME/cache/intent-route-96ede5a"
prior="$root/panel_shape_prior"
bands="$root/nominal_seam_residuals/training_only.json"
pool="$root/pooled_gather_evidence"
rep="$root/paired_replication128"
cd "$repo"
export PYTHONPATH="$chain:$rel:$root:$repo/scripts:$repo:$route/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
wait_file() { until [[ -s "$1" ]]; do sleep 45; done; }
run() { nice -n 12 "$py" "$@"; }
case "$task" in
    per-view|audit|repair|replication) ;;
    *) exit 2 ;;
esac
exec 9>"$root/follow-${task}.lock"
flock -n 9 || exit 3
case "$task" in
    per-view)
        for arm in pert sparse ckpt5250_pert; do
            wait_file "$root/$arm/complete"
            view=pert
            if [[ "$arm" == sparse ]]; then view=sparse; fi
            if [[ ! -s "$root/${arm}_ratio_disagreements.json" ]]; then
                run "$rel/trace_frozen_ratio_disagreements.py" --arm "$root/$arm" --out "$root/${arm}_ratio_disagreements.json" --track "$root/clean_ratio_disagreements.json"
            fi
            if [[ ! -s "$root/frozen_source_fidelity/$arm.json" ]]; then
                run "$rel/score_frozen_source_fidelity.py" --arm "$root/$arm" --clean "$root/clean" --rules "$root/val_rules/selected.jsonl" --out "$root/frozen_source_fidelity/$arm.json"
            fi
            for policy in majority localized; do
                run "$rel/pool_gather_factors.py" --policy "$policy" --records "$data/freeze_v2_$view/sft.val.jsonl" --predictions "$root/$arm/raw.jsonl" --out "$pool/${policy}_v2_$arm"
            done
        done
        ;;
    audit)
        wait_file "$root/ckpt5250_pert/complete"
        if [[ ! -s "$root/frozen_audit.json" ]]; then
            run "$chain/audit_frozen_v2.py" --root "$root" --out "$root/frozen_audit.json"
        fi
        for view in sparse pert; do
            path="$root/mixed_intent_garments/v2_$view.json"
            if [[ -s "$path" ]]; then continue; fi
            extra=()
            if [[ "$view" == pert ]]; then extra+=(--arm checkpoint5250 "$root/ckpt5250_pert/raw.jsonl"); fi
            run "$rel/score_mixed_intent_garments.py" --clean "$data/freeze_v2_len/sft.val.jsonl" --damaged "$data/freeze_v2_$view/sft.val.jsonl" --arm clean_final "$root/clean/raw.jsonl" --arm final "$root/$view/raw.jsonl" "${extra[@]}" --reference-arm final --out "$path"
        done
        ;;
    repair)
        wait_file "$root/frozen_audit.json"
        dest="$root/v2_localized_replication"
        for view in sparse clean; do
            condition=sparse
            rules=(model length equal)
            if [[ "$view" == clean ]]; then condition=len; rules=(model); fi
            for rule in "${rules[@]}"; do
                path="$dest/${view}_$rule.jsonl"
                if [[ -e "$path" ]]; then test "$(wc -l < "$path")" -eq 488; continue; fi
                run "$chain/localize_seam_repairs.py" --records "$data/freeze_v2_$condition/sft.val.jsonl" --clean "$data/freeze_v2_len/sft.val.jsonl" --predictions "$root/$view/raw.jsonl" --rule "$rule" --skip 12 --limit 488 --arm group_l1 0.98 --out "$path"
            done
        done
        if [[ ! -s "$dest/triage.json" ]]; then
            run "$chain/evaluate_selective_repair.py" --sparse-records "$data/freeze_v2_sparse/sft.val.jsonl" --sparse-predictions "$root/sparse/raw.jsonl" --sparse-repairs "$dest/sparse_model.jsonl" --clean-records "$data/freeze_v2_len/sft.val.jsonl" --clean-predictions "$root/clean/raw.jsonl" --clean-repairs "$dest/clean_model.jsonl" --bands "$bands" --out "$dest/triage.json"
        fi
        shcode="$prior/translation_study"
        export PYTHONPATH="$shcode:$PYTHONPATH"
        for mode in v2pred_v2geom v2pred_v1geom; do
            stem=freeze_v2
            if [[ "$mode" == v2pred_v1geom ]]; then stem=freeze; fi
            path="$prior/representation/$mode.jsonl"
            if [[ -e "$path" ]]; then test "$(wc -l < "$path")" -eq 488; continue; fi
            run "$shcode/localize_seam_repairs.py" --records "$data/${stem}_sparse/sft.val.jsonl" --clean "$data/${stem}_len/sft.val.jsonl" --predictions "$root/sparse/raw.jsonl" --rule model --arm group_l1 0.98 --skip 12 --limit 488 --shape-prior "$shcode/model.npz" --out "$path"
        done
        ;;
    replication)
        wait_file "$root/frozen_audit.json"
        ims="$root/image_sensitivity_v1_protocol"
        if [[ ! -s "$ims/sensitivity.json" ]]; then
            for arm in own swap; do
                n=$(wc -l < "$ims/$arm.jsonl")
                digest=$(sha256sum "$ims/$arm.jsonl" | cut -d' ' -f1)
                run "$root/run_chunked_validation.py" --repo "$repo" --config configs/sft_qwen3vl_4b_gen_v2.yaml --expected-rev cb107c3b385807e7aa7517e2e17d1240db811677 --records "$ims/$arm.jsonl" --records-sha256 "$digest" --adapter "$HOME/sim_outputs/runs/gen_v2_4b/final" --batch-size 8 --limit "$n" --out "$ims/$arm"
            done
            run "$chain/check_image_sensitivity.py" score --study "$ims"
        fi
        if [[ ! -s "$rep/paired_results.json" ]]; then
            nice -n 15 bash "$HOME/cache/intent-replication-571ea9f/scripts/run_paired_replication.sh"
        fi
        partner="$HOME/cache/intent-partner-4124e30"
        PYTHONPATH="$partner:$partner/scripts" run "$partner/scripts/replicate_partner_prior.py" evaluate --study "$rep" --out "$root/paired_partner_replication128" --pairs "$prior/sewn_partner/pairs.npz" --base "$prior/clean16000.npz" --bands "$bands"
        for view in clean sparse; do
            for policy in majority localized; do
                run "$rel/pool_gather_factors.py" --records "$rep/$view.jsonl" --predictions "$rep/pred_$view/raw.jsonl" --policy "$policy" --limit 128 --out "$pool/${policy}_rep128_$view"
            done
        done
        ;;
esac
