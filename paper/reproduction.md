# Reproducing the validation experiments

The generator validation uses the ordered IDs and validation-file digests in `~/sim_outputs/gen_v2_val/protocol.json` on the research server. The predictor and scoring environment are pinned to cb107c3b385807e7aa7517e2e17d1240db811677. The four v2 runs use the entry point in `scripts/run_frozen_v2_validation.sh`. A complete eight-example batch is the resume boundary.

The following commands reproduce the v1 downstream analysis from archived predictions and repair decisions. Run in a checkout of this research branch on the server. The per-arm commands use a fresh output directory because the analysis scripts create their result files exclusively.

```bash
set -eu
root="$HOME/sim_outputs/gen_v2_val"
sft="$HOME/sim_outputs/sft"
clean="$sft/freeze_len/sft.val.jsonl"
sparse="$sft/freeze_sparse/sft.val.jsonl"
pred="$HOME/sim_outputs/gen_v1_val/sparse/raw.jsonl"
py="$HOME/venvs/sewable/bin/python"
run=$(mktemp -d "$HOME/sim_outputs/seam-replay.XXXXXX")
export PYTHONPATH="$PWD/scripts:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in model length equal; do
    "$py" scripts/edit_repaired_patterns.py --records "$sparse" --predictions "$pred" \
        --repairs "$root/full_graph_repair/sparse_$arm.jsonl" \
        --budget "$root/budget_feasibility/all_$arm.jsonl" --rule "$arm" \
        --out "$run/chain_$arm.jsonl"
    "$py" scripts/score_repair_geometry.py --records "$sparse" --clean "$clean" \
        --predictions "$pred" --budget "$root/budget_feasibility/all_$arm.jsonl" \
        --rule "$arm" --out "$run/geometry_$arm.jsonl"
done
"$py" scripts/score_repair_chain.py --chain "$run" \
    --raw-edits "$root/gather_edit/predicted_graph/all324.jsonl" \
    --repairs "$root/full_graph_repair" --budget "$root/budget_feasibility" \
    --out "$run/paired.json"
"$py" scripts/audit_seam_ambiguity.py --records "$sparse" --out "$run/ambiguity.json"
```

For the localization ablation, use `scripts/localize_seam_repairs.py` with the same clean records, sparse records and model predictions. Supply the four arms `--arm quadratic 0.05 --arm group_l1 0.05 --arm quadratic 0.98 --arm group_l1 0.98`. The first 12 records are exploratory. The remaining 488 use `--skip 12 --limit 488`. The clean control pairs the clean records with the matching v1 clean predictions. Band widths are measured in millimeters on the short seam line.

The preselected drape studies retain native, raw, model and length-rule simulation records under `discordant_drape` and `recovered_drape` inside the evaluation root. For either study, run the following after simulation, with the case selection and per-arm native exports in place.

```bash
"$py" scripts/score_selected_drapes.py --study "$root/discordant_drape" \
    --records "$sparse" --dataset /home/nvme04/datasets/garment/garmentcode-v2/data \
    --out "$run/discordant_seams.json"
```

Failed meshes and missing curves remain in each case record. The native simulation within each case supplies its body-frame seam reference. To build the working manuscript, run pdfLaTeX twice on `seam_intent.tex` in a temporary build directory.
