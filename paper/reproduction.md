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

## Paired follow-up studies

Use the archived program trace `$root/visible_repair/trace_sparse_500.jsonl` for the two seam-matching analyses. The exact-collision audit accepts repeated `--arm NAME PREDICTIONS` options. The near-match experiment accepts the same options, takes `--traces` and compares against its own length rule. It uses maximum-cardinality, minimum-total-distance bipartite matches. Each seam is used at most once within an analysis. For each length band the garment designs of the two members must differ.

```bash
trace="$root/visible_repair/trace_sparse_500.jsonl"
"$py" scripts/match_corrupted_and_gathered_seams.py --records "$sparse" --traces "$trace" \
    --arm v1 "$pred" --arm retrieval "$root/seam_retrieval/sparse.jsonl" --out "$run/matches.json"
"$py" scripts/audit_seam_ambiguity.py --records "$sparse" --arm v1 "$pred" \
    --arm retrieval "$root/seam_retrieval/sparse.jsonl" --out "$run/exact.json"
"$py" scripts/measure_oracle_restoration.py --records "$sparse" --clean "$clean" --out "$run/oracle.jsonl"
"$py" scripts/score_oracle_restoration.py --oracle "$run/oracle.jsonl" --geometry "$root/shape_preservation" \
    --out "$run/clean_strata.json"
"$py" scripts/score_localized_repairs.py --geometry "$root/shape_preservation/sparse_model.jsonl" \
    --localized "$root/localized_repair/sparse_model_remaining488.jsonl" --out "$run/localized.json"
```

The restoration diagnostic clips each known displacement vector to the 5 mm disk. The support-only diagnostic in `scripts/localize_seam_repairs.py` receives only the binary mask of controls with a changed position. Compare `--support explicit` to `--support oracle` under the same explicit mirror constraints. `--graph-source declaration` provides the recorded program graph in a separate diagnostic. The main localized repair uses `--support free --graph-source prediction` and a group L1 penalty at 0.98 mm.

The prospective 3D study takes the first 36 IDs in ascending SHA-256 order after prefixing each frozen sparse ID with `seam-drape-cohort-v1/`. All 500 inputs have the fully specified panel geometry and default body. The generator, repair outcomes and native meshes play no role in this ranking. Batch-level simulation and rendering configurations were verified equal across the three batches. The primary comparison uses symmetric mean surface distance to the released garment. The two seam subgroups use the rerun native seam as the reference, pair only mutually traceable curves, average within each garment and bootstrap garments. Simulation failures, missing curves, static status and collisions have separate denominators.

```bash
"$py" scripts/prepare_recovered_drapes.py --uniform-count 36 --records "$sparse" --predictions "$pred" \
    --budget-dir "$root/budget_feasibility" --repair-dir "$root/full_graph_repair" --trace "$trace" \
    --dataset /home/nvme04/datasets/garment/garmentcode-v2/data --out "$run/drape36"
# After the four-arm simulation using run_paired_drape.py:
"$py" scripts/score_drape_cohort.py --study "$run/drape36" --dataset /home/nvme04/datasets/garment/garmentcode-v2/data \
    --trace "$trace" --out "$run/drape36/metrics.json"
```

For a matched comparison of localized repairs, run `scripts/compare_repair_policies.py` with `--oracle "$run/oracle.jsonl" --view sparse`, repeat `--arm NAME JSONL` for each 488-row file, and supply `--compare LEFT RIGHT --out NEW_JSON`. The clean view checks every input against the clean reference. In `scripts/localize_seam_repairs.py`, `--mobility nominal` measures residual against the predicted relation. Use `--mobility calibrated` or `--mobility permuted` with `--mobility-bands TRAINING_ONLY_JSON` to compare a training-keyed residual interval to a within-panel permutation of the affected controls. All use the original hard tolerances. The separate `--tangent-weight` ablation takes weights 1 and 1000.

For the 3D edit pilot, run `scripts/prepare_edit_drapes.py` with `--records`, `--clean`, `--predictions`, `--chains` (containing the original 324-row model and length sequential traces), `--dataset` and `--out STUDY`. Give `run_paired_drape.py` the additional `--edit-study` flag, `--ids STUDY/ids.txt --variants STUDY --out STUDY/simulations` and the same dataset, config, texture and simulator directory as for the uniform cohort. Run `scripts/score_edited_drapes.py --study STUDY --out STUDY/metrics.json` after all arms finish. Both edit sizes use the same target identity and the same absolute requested dimensions across methods.
