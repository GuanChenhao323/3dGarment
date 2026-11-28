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
## Independent program replays

For the published NeuralTailor patterns, put the installed GarmentCode checkout (revision d449629979028123a5c4dc9e732a2ec19b7fce31) and this project on PYTHONPATH. Use the shared test directory in place, keeping outputs in the personal study directory. Run the same probe twice with different roster positions.

```bash
nt=/home/nvme04/datasets/garment/neuraltailor-data/test
"$py" scripts/probe_parametric_edit_response.py --test-root "$nt" --out "$run/nt-pilot.json"
"$py" scripts/probe_parametric_edit_response.py --test-root "$nt" --offset 1 --per-family 3 --out "$run/nt-confirmation.json"
```

The Sandy experiment needs Node 20 or newer with FreeSewing dependencies. In an isolated package directory install exact version 4.10.2 of @freesewing/sandy, @freesewing/core, @freesewing/config, @freesewing/plugin-ringsector, @freesewing/plugin-transform and @freesewing/snapseries. Run `node /absolute/path/to/scripts/probe_sandy_ambiguity.mjs` from that directory. Standard output contains all fifteen matched contour digests, measured lengths and the lower bound for a balanced pair. It uses synthetic measurements and the released design implementation.

For the image sensitivity experiment, use `scripts/check_image_sensitivity.py prepare --records "$sparse" --out "$run/image"`. Decode `own.jsonl` and `swap.jsonl` into the corresponding `own/` and `swap/` directories with the same adapter, configuration, eight-record batching and row order. For each arm set the limit to the number of lines in its input. Run `scripts/check_image_sensitivity.py score --study "$run/image"`. Score the directional response to the donor declaration on the designated seam and type changes on shared stable seams. Both arms use identical geometry and prompt text. Generic accuracy from the predictor on deliberately mismatched photos is outside the study endpoint.

For solver choices, `scripts/replay_repair_choices.py --strict STRICT_JSONL --pooled POOLED_INTERVAL_JSONL --out SUMMARY_JSON` replays feasibility-first, pooled-first and minimum-peak-motion decisions on the matched post-pilot records. Both candidate solvers must use the same view, predicted graph and displacement budget. Clean/reference information participates only in scoring.
To reproduce the paired no-edit policy, pass the corresponding records, predictions and archived strict repairs using `--sparse-{records,predictions,repairs}` and `--clean-{records,predictions,repairs}` to `scripts/evaluate_selective_repair.py`. Pass the training-only residual table via `--bands` and a new JSON path via `--out`. The nominal comparison matches sparse coverage before scoring the same threshold on clean designs. After frozen validation finishes, run `scripts/audit_frozen_v2.py --root "$root" --out "$root/frozen_audit.json"` with the pinned grader on the Python path. It verifies all four arms and reports the checkpoint-minus-final contrast on the identical broad perturbations.
On the completed native cohort, `scripts/trace_native_transfer.py --study STUDY --records "$sparse" --out STUDY/transfer.json` joins the 2D program residuals of the exported raw/model/length specifications to each indexed native seam. For the matched localized follow-up, run `scripts/prepare_localized_drape_cohort.py` with `--original` pointing to the completed 36-design study and `--archived` pointing to the matching pilot and remaining localized repair records. Supply the same records, predictions, dataset and simulation config. Optional `--bands` selects calibrated displacement costs. Run the existing four-arm simulator and cohort scorer using the prepared study directory. Simulation records are reusable only for the same garment and matching curve file and config hashes.

## Front-view evidence and missing candidates

Use the 36-design native study with its original ordered IDs. The first three calibrate the camera. Use the matching release batch config and default body. For appearance, put the GarmentCode simulation checkout and its dependencies on the Python path, and use software OpenGL with OSMesa, PyOpenGL 3.1.7 and Mesa 23.2.1. Each command opens a new JSON output. Photographs, rendered frames and meshes stay on the research server.

```bash
study="$root/uniform_drape36"
dataset=/home/nvme04/datasets/garment/garmentcode-v2/data
config="$root/native_drape_pilot/garmentcode_native/batch0_config.yaml"
body="$HOME/GarmentCode/assets/bodies/mean_all.obj"
common=(--study "$study" --dataset "$dataset" --body "$body" --config "$config")
judge=(--study "$study" --records "$sparse" --predictions "$pred")
"$py" scripts/trace_native_boundary_motion.py --study "$study" --clean "$clean" --out "$run/boundary_motion.json"
for split in pilot followup; do
    opt=()
    if [ "$split" = pilot ]; then opt=(--pilot); fi
    "$py" scripts/select_drape_by_silhouette.py "${common[@]}" "${opt[@]}" --out "$run/silhouette_$split.json"
    PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" "$py" scripts/score_rendered_appearance.py \
        "${common[@]}" "${opt[@]}" --out "$run/render_$split.json"
done
"$py" scripts/evaluate_visual_repair_selection.py "${judge[@]}" --scores "$run/silhouette_followup.json" --out "$run/iou.json"
for metric in negative_luminance_mae gradient_cosine; do
    "$py" scripts/evaluate_visual_repair_selection.py "${judge[@]}" --scores "$run/render_followup.json" --metric "$metric" --out "$run/$metric.json"
done
"$py" scripts/compare_rerun_surfaces.py --study "$study" --policy silhouette "$run/iou.json" \
    --policy brightness "$run/negative_luminance_mae.json" --policy gradient "$run/gradient_cosine.json" --out "$run/rerun_surface.json"
```

For the cap intervention, keep calibrated mobility and the 0.98 mm band fixed in the localized solver. Compare the original solution with `--gather-guard targeted --gather-cap-mm 0.25` and `--gather-guard permuted --gather-cap-mm 0.25` under the same pilot and post-pilot rosters. Compare the three result files with `compare_repair_policies.py`. Once the two localized native studies finish, run `scripts/evaluate_localized_drape_candidates.py --bounded "$study" --uniform "$root/localized_drape36/uniform" --calibrated "$root/localized_drape36/calibrated" --records "$sparse" --predictions "$pred" --out "$run/expanded_candidates.json"`. It checks shared comparator outcomes and reports whether the enlarged set contains a pattern meeting both endpoints. First-valid selection preserves the old candidate order before adding the two localized alternatives.

## Shape proposals and response fields

Fit the shape prior once with the training split below. Group keys contain panel name, vertex count, edge connectivity and curve types. Training and threshold calibration use different design hashes. The file stores numerical arrays and group metadata without executable objects. The original two-arm fit can be loaded by the same tools. The third arm explicitly removes dependence on a translation of panel coordinates.

```bash
model="$run/panel-prior.npz"
"$py" scripts/panel_shape_prior.py train --train "$sft/freeze_v2_len/sft.train.jsonl" --validation "$clean" --train-limit 16000 --out "$model"
for view in len sparse pert; do
    for scope in pilot postpilot; do
        idx=0
        n=12
        if [ "$scope" = postpilot ]; then idx=12; n=488; fi
        "$py" scripts/panel_shape_prior.py evaluate --records "$sft/freeze_$view/sft.val.jsonl" --clean "$clean" --model "$model" --offset "$idx" --limit "$n" --out "$run/${view}_${scope}.jsonl"
    done
done
"$py" scripts/audit_panel_restoration.py --records "$sparse" --clean "$clean" --trace "$root/visible_repair/trace_sparse_500.jsonl" --model "$model" --out "$run/panel-audit.jsonl"
"$py" scripts/score_panel_shape_prior.py --sparse "$run/panel-audit.jsonl" --clean "$run/len_postpilot.jsonl" --out "$run/panel-summary.json"
"$py" scripts/score_panel_shape_prior.py --view broad --sparse "$run/pert_postpilot.jsonl" --clean "$run/len_postpilot.jsonl" --out "$run/broad-summary.json"
```

Add `--shape-prior "$model" --shape-model conditional` to the existing group-L1, 0.98 mm localized solve. Movement budgets and hard tolerances refer to the original input. Run the matching marginal control by changing the shape model. Repeat with each of the learned, length-rule and all-equal declarations. Use `route_shape_prior_repairs.py --records "$sparse" --predictions "$pred" --prior "$model" --rule model --direct "$run/sparse_postpilot.jsonl" --solves MODEL_POSTPILOT_JSONL --out NEW_JSON` to replay early graph checks and fallback policies on the same 488 designs. Substitute the corresponding rule-specific solve when changing the graph. Repeat on the clean twins. For the 324-design edit chain, add `--shape-prior "$model"` to `edit_localized_patterns.py` and run the original `score_localized_edits.py` against the archived bounded reference counts.

For the matched native repair cohort, add `--shape-prior "$model" --length-archived LENGTH_PILOT_JSONL LENGTH_POSTPILOT_JSONL` to `prepare_localized_drape_cohort.py` and pass the model's own prior-targeted records via `--archived`. The optional `--reuse` directories supply additional completed native studies. Only simulations with identical design, shape and config can be reused. Follow the original four-arm simulation and scoring commands.

For the 12-design edit study, run `trace_draped_edit_displacement.py --study EDIT_STUDY --out NEW_JSON`. The scorer samples 128 locations on each indexed seam of the pre-drape mesh, aligns its orientation in the initial frame and traces the same locations into the final frame. To estimate independent simulation variability, run `run_paired_drape.py --edit-reference-only` in a fresh simulator output directory with the original edit IDs, variants, dataset, config, material and system directory. Pass this new directory via `--repeat` to the displacement scorer. It checks matched geometry/config hashes and rejects a reused reference mesh path.

The routed native experiment uses the original 36 garments. Run `evaluate_routed_drape.py prepare` with the bounded study, shape-targeted solver exports, original config, sparse records, predictions, fitted prior and native dataset. Pass the uniform and calibrated native studies and solver cohort to `--reuse`. Use `run_paired_drape.py --direct-shape-only` on the new directory, then `evaluate_routed_drape.py score` with the earlier expanded candidate JSON, both archived routing policies and completed solver metrics. Confidence intervals resample whole garments. Missing surfaces count as failures for the joint endpoint. Count post-hoc candidate availability separately from the two policies.

To reproduce the sleeve registration diagnostic, install `@freesewing/diana@4.10.2` and `@freesewing/plugin-transform@4.10.2` in the same Node environment, then run `node /path/to/scripts/probe_diana_notch_ease.mjs` there. The release imports the transform plugin without listing it in the core plugin bundle's dependencies. The script uses the printed front and back notch anchors, three scaled synthetic measurement sets, and sleeve-cap ease settings of 0%, 2%, 5% and 10%. It measures signed sleeve arclength offsets relative to uniform whole-seam assignment.

For the native candidate selection diagnosis, run `trace_drape_candidate_selection.py` with the bounded, uniform, calibrated and direct garment folders, expanded candidate table, and native config. It resolves first admissible, nearest raw boundary, and nearest direct shape boundary before evaluating on the released or independently rerun native reference. `repeat_missed_drapes.py prepare` takes the resulting trace plus the bounded, uniform and calibrated folders. On the three diagnostic cases it exposes the original raw, first-admissible and calibrated specifications. Run `run_paired_drape.py --repeat-selection` twice into separate new directories, using the prepared IDs and variants and the original simulation settings. Run `repeat_missed_drapes.py score --study PREPARED --config CONFIG --repeat RUN1 RUN2 --out RESULTS`. Outputs identify reference dependence and simulator variability separately. This is a post-selection mechanism study.

For native material registration, from the GarmentCode system directory and the pinned simulator environment run `probe_native_notch_registration.py --out RESULTS`. Its 64 independently built meshes comprise eight dimension pairs, four correspondence rules and two resolutions. Temporary synthetic inputs are removed at exit. `check_curved_seam_registration.py --ids ORIGINAL_36_IDS --dataset NATIVE_DATA_ROOT --out RESULTS` checks the first garment seam covering each requested curve family or sewing orientation. Both programs inspect the material coordinates of vertices the native mesher actually merges.

The standalone native simulator accepts `--registration MARKS_JSON`. For each native stitch index, provide ordered pairs of interior arclength fractions starting at the sewn endpoints. Under the native default swap the first edge runs backward and the second forward. An optional object supplies both `marks` and positive integer `intervals` (one count per interval, including the ends), to hold the seam discretization fixed across different marks. The patch is evaluated against GarmentCode commit `d449629979028123a5c4dc9e732a2ec19b7fce31`. To replicate the garment sensitivity experiment, run `pilot_registered_gather.py` with the bounded original study, native dataset, config, texture, native system directory and a new output directory. Add `--prepare-only` to write just the selected seam and declarations. The experiment tries uniform, central, central and uniform assignment in four independent output directories. Its primary measurements are the local seam distances within and between the two assignments.

### Paired clean and damaged garments

Apply `repair_with_seam_evidence.py` to a visible geometry and predicted graph using `--prior` for the fitted conditional panels, `--bands` for the training residual intervals and `--native` for the export template. The gate is identical on clean and damaged inputs. For the v1 exploration, use `evaluate_paired_repair_evidence.py` with the clean and damaged direct scores and graph-specific routed scores. Its `--seam-inputs` argument takes both record files, both prediction files and the training-band JSON, in that order. Repeat for model, length and equal with matched archives. Use `verify_evidence_replay.py` on each view to run the reference-free repair and independently check its output against the saved per-design results.

On the research server the following commands reproduce the separate 128-design validation roster and its prospective evaluation. The roster excludes all designs from the standing 500-garment validation experiment. It ranks eligible default-body designs by a fixed hash. The script records input fingerprints, primary and restricted endpoints, decision rule and baseline comparisons before prediction. Run the second command after the original frozen validation and earlier GPU work. It checks the four official grades, runs the same final adapter, verifies prediction order and model hashes, and scores each visible-input repair against the original program and clean boundary. Per-design scores resume under matching inputs and implementation.

```bash
root="$HOME/sim_outputs/gen_v2_val"
data="$HOME/sim_outputs/sft"
py="$HOME/venvs/sewable/bin/python"
PYTHONPATH="$PWD" "$py" scripts/prepare_paired_replication.py \
    --clean "$data/freeze_v2_len/sft.val.jsonl" --sparse "$data/freeze_v2_sparse/sft.val.jsonl" \
    --frozen-protocol "$root/protocol.json" --prior "$root/panel_shape_prior/clean16000.npz" \
    --bands "$root/nominal_seam_residuals/training_only.json" --out "$root/paired_replication128"
bash scripts/run_paired_replication.sh
```

### Traceability of the 3D edit response

Use `audit_frozen_stitch_ids.py` on the paired rosters and native specifications to identify omitted tagged rows and map visible stitches to their original mesh indices. Use the indexed scoring scripts on existing meshes. The bounded, uniform and calibrated cohort regrades are under `native_index_audit/{bounded,uniform,calibrated}` in the server experiment directory. Run `trace_draped_edit_displacement.py` with `--repeat` and `--decompose` to measure centroid and centered seam motion separately. Supply the same study, repeat directory and resulting response JSON to `audit_native_edit_repeats.py`. Pass the component JSON to `trace_edit_response_transfer.py --study EDIT_STUDY --components COMPONENTS_JSON --out NEW_JSON` to compare target-edge displacement in the exported 2D patterns with centered seam motion in 3D on the same designs.

Run `trace_new_repair_failures.py` with the calibrated paired model archive, sparse model routing archive and original seam trace. Pass `--controls LENGTH_RISK_JSON EQUAL_RISK_JSON` for checks and paired confidence intervals under all three graph policies. For the separate step-length experiment, run `shorten_predicted_repair.py` with the v1 clean and sparse inputs and predictions, conditional prior and calibrated bands. Run the 12-design pilot, then use `--skip 12 --limit 488`. Pass the post-pilot JSONL to `trace_new_repair_failures.py --shorter`. The comparison verifies that the full-step scores for every garment reproduce the original method. The shorter step uses the first of eight fractions that passes the visible graph's checks. The half-step control uses the same solver direction.

### Rechecking released drapes and printed notches

For the 36-design shape-first cohort, run `check_routed_reference.py` with the direct and strict-solver study directories, the original batch simulator config, sparse records and predictions, conditional prior and training bands. It replays the routing decision before surface scoring, checks the source specifications and archived outcomes, then samples 20,000 points per direction against the native clean rerun. The output lists both-reference successes by garment. The archived cases are in `routed_shape_drape36/two_references.json` and the both-reference IDs are in the sibling `both_references.json`. Run `trace_released_seam_reference.py` with the original native study, released dataset root and native seam transfer JSON to recover ordered seam curves after UV splitting. The results are in `released_seam_reference/strict36.json`.

Run `trace_printed_material_marks.py --out NEW_JSON` with the GarmentCode meshing environment and the project on the Python path. It compiles and reads back the cutter DXF and checks native sewing indices for each length, ease and material allocation. For the relaxed coupons, use `drape_muslin_coupon.py --length L --excess E --mode M --config configs/xpbd_default.yaml --out NEW_JSON` on the Warp CPU backend. Cross 180 and 280 mm, excess of 0, 5, 15 and 25 mm, and uniform and marked assignment. Compare the 15 mm plane with the six published eased conditions. For the staged controls use 180 mm, excess 0 and 25 mm, both assignments and `--assembly held` or `--assembly sham` with `--frames 180` for a 180-frame release after the 180-frame assembly. Read the final sections, final sewn arclength and stationarity together with the intermediate profile. Archives are under `material_notches/relaxed_coupons`. The measurements in Lee et al. are approximate heights from physical specimens.

### Local sewing metric on digital muslin strips

Before examining any simulated metric outcome, fix the cotton preset, 10 mm grid, seed 0, registered marks, the tabletop, no pins, free assembly and an 8 mm band based on the published allowance. For every configuration pass `--metric-band-mm 8` so the three grids match exactly. Cross `--metric cut`, `midpoint` and `receiving`. The latter two set the effective seam lengths to the mean or shorter original length, tapering the longitudinal strain linearly to zero across the band. The original panels set all masses and stiffness coefficients. This is a homogenized uptake hypothesis. The reference does not supply a measured rest metric.

First test 180 mm with 0 and 25 mm excess. If the pilot produces finite results and reproduces the zero-excess control, run the remaining conditions without changing the setup, including the held-out 280 mm length. Score absolute error in sewn short-edge arclength relative to its cut length as a mechanism check. For physical transfer compare the relaxed height range 15 mm from the seam with the approximate published values of 5, 10 and 15 mm for 180 mm strips, and 5, 5 and 10 mm for 280 mm strips. Record termination, final movement, seam alignment and intersections. Do not equate a reduced arc error with a recovered profile.

### Linking repair and editing on the same sparse patterns

Run `trace_repair_edit_fidelity.py --shape SHAPE_EDITS --original ORIGINAL_EDITS --raw PILOT12_JSONL FOLLOWING488_JSONL --rules model length --out NEW_JSON` using `panel_shape_prior/edit324`, `localized_edits`, and the raw geometries in `localized_repair/{sparse12,sparse_model_remaining488}.jsonl`. Use the default three rules once the all-equal arm completes. The script verifies the complete roster and clean reference edits, counts unavailable outcomes as failures, and reports the full threshold series and matched final-outline differences. The two-graph archive is `panel_shape_prior/edit324/fidelity_two_graphs.json`.

Add `--shape-prior PANEL_PRIOR_NPZ` to the 12-design edit preparation command and choose a new study directory. Run `reuse_matched_edit_drapes.py --source PREVIOUS_STUDY --study NEW_STUDY --edits SHAPE_EDITS --config SAME_BASE_CONFIG`. It verifies all 48 localized 2D export decisions, checks all twelve native targets and both edit sizes, and retains the earlier simulation for each byte-identical specification under the matched config. The same native software, cotton material and texture must be used for the new runs. Run the usual native edit study and displacement analysis, passing the earlier independent clean-reference repeats to the latter. The new archive lives in `shape_prior_edited_drape12`.

### Mixed-intent garments and downstream edits

Run `score_mixed_intent_garments.py --clean CLEAN --damaged VIEW --arm final VIEW_PRED --arm clean_final CLEAN_PRED --arm retrieval RETRIEVAL --reference-arm final --out NEW_JSON`. For the broad condition also give the perturbation-view checkpoint predictions as another arm. Use all 500 ordered designs. Before reusing retrieval on the v2 encoding, verify the full ordered visible stitch rows, lengths and IDs against the original retrieval inputs. The script scores the declared long side and predicted factor on the clean edge geometry. The equal-seam targets pass or warn in the clean reference and fail after perturbation. Eligible gathers pass or warn on both views, and have a length difference greater than 1 mm in both. The classifier receives the observed view. The program arm measures the numerical ceiling of the 3 mm test. Archive names under `mixed_intent_garments` distinguish v1, v2 and their checkpoints.

Run `trace_mixed_intent_edits.py --mixed V1_SPARSE_MIXED_JSON --chain MODEL_CHAIN --edits CONDITIONAL_MODEL_EDITS --fidelity FIDELITY_JSON --out NEW_JSON`. This requires an exact match between the requested edit's two edges and a gather evaluated in the classification task. Missing repairs, failed checks, failed edits and successful chains without a geometric improvement remain distinguishable by garment.

### Geometry from a sewn neighboring panel

Run `paired_panel_prior.py fit --train CLEAN_V2_TRAIN --validation CLEAN_V1_VALIDATION --out NEW_NPZ`. Use the original 16,000-record window and design-hash split. Select the most frequently stitched different panel, breaking ties by panel name, before reading coordinates. The matched group is the ordered pair of panel topologies. Regress target coordinates on the observed neighbor with the same 0.25 square mm ridge, then use the original conditional vertex restoration on the residuals. Target-only and shuffled-neighbor controls use the same group, fit and calibration rows, with the original prior as a shared fallback. Run `evaluate` with `--base ORIGINAL_PANEL_PRIOR --pairs NEW_NPZ --records VIEW --clean CLEAN --out NEW_JSONL`, first on 12 and then at `--offset 12 --limit 488`. Use the same model for both twins. Run `summarize --study STUDY --original ORIGINAL_PRIOR_STUDY --out NEW_JSON` to verify all 976 baseline geometries and compute paired effects.

The follow-up policies were specified after inspecting error counts for the first 198 sparse post-pilot garments. With `--context-audit`, the cleaned policy first restores the observed partner using its own panel prior. The attributed policy uses cross-panel evidence only when the target has at least as large a standardized discrepancy as its neighbor, otherwise retaining the matched target-only prior. Score the full 488 and the later 290 separately by adding `--audit --method attributed --start 0` or `--start 198`. These designs remain part of the original v1 development cohort. For the downstream model and length comparisons use `evaluate_partner_repairs.py run` with the paired source views, both prediction archives, original prior, partner prior, seam bands and the rule's archived `risk_model.json` or `risk_length.json`. Compare actual geometry with the reference only after repair. An exact vertex-for-vertex match in the shape proposal allows reuse of the previous routing outcome. Replay the first eight regardless of equality, then score with `evaluate_partner_repairs.py summarize`. An end user can activate the same policy with `repair_with_seam_evidence.py --partner-prior PAIR_MODEL --partner-method attributed`. Original experiments and the prospective v2 replication retain their registered policy.

### Material-point response to prescribed fullness

Run `trace_registered_gather_motion.py --study GATHER_STUDY --out NEW_JSON` on four independent native simulations, two per prescribed allowance allocation. It checks simulator registration digests, identical counts and receiving-side material marks, rest endpoints and repeat rest curves. Body-frame displacements, centroid-removed displacements and within-seam pair distances quantify different effects. The latter is invariant to rigid motion. The estimate of squared effect averages the two cross-replicate displacement inner products. With one garment these are descriptive comparisons. Run `pilot_registered_gather.py --prepare-only` with `--exclude-selection EARLIER_SELECTION_JSON` for each previously selected garment to prepare subsequent distinct eligible garments in fixed roster order. Use the index-corrected native study, the same solver and texture, and retain all attempted arms.

For a separate prospective challenger on the original 128-design replication roster, run `replicate_partner_prior.py register` with `--study ORIGINAL_128 --out NEW_STUDY --base ORIGINAL_PANEL_PRIOR --pairs PAIRED_PANEL_PRIOR --bands TRAINING_BANDS --train CLEAN_V2_TRAIN` before any prediction on that roster. This records the training window and verifies that the 8,884 training designs exclude all 128. Once the original frozen replication finishes, run `evaluate` on the separately frozen challenger using the same paths. It verifies the original scored cases, prediction hashes and clean/sparse records. The primary contrast changes the panel prior with the inferred seam graph fixed. An additional length control uses the same attributed panel prior. Both comparisons use the original paired endpoint and new-failure subset.

For the attributed repair/edit ablation on the original 324 v1 garments, supply both the single-panel and partner model to the original edit runner. Compare the new and original conditional archives with the same geometric metrics.

```bash
python scripts/edit_localized_patterns.py --records "$sparse" --clean "$clean" --predictions "$pred" --chain "$chain" --rule model --shape-prior "$original_prior" --partner-prior "$partner_prior" --out "$new_study/model_324.jsonl"
```

Repeat for the length rule with its corresponding chain. Pass the two directories to the original fidelity scorer using `--compare-partner --rules model length`.
### Editing the deployed repair and constraining the receiving seam

For the v1 post-pilot study, intersect the 488 paired designs with the 324 eligible gathers in original order (315 designs). Use `edit_routed_repairs.py run` for the model and length graphs. Supply the existing clean and sparse records, sparse predictions, the corresponding paired original/attributed repair archive, gather chain, conditional edit archive, both training priors and the keyed training bands. Run `summarize --model MODEL_JSONL --length LENGTH_JSONL --out NEW_JSON`. Carry a repair forward only if it preserves the clean twin, improves the damaged outline and passes the program checks. Count every other garment in the full denominator. Reproduce the selected geometry, give it the unchanged absolute short-edge requests, and also apply those requests directly to the damaged input. Compare the final +5 mm outline to the same edit on the clean paper pattern wherever the reference edit succeeds.

For a kinematic test of short-edge elongation in the muslin experiment, use the marked, unstaged Warp CPU configuration from the 8 mm band experiment. Set `--metric cut --metric-band-mm 8 --spacing 10 --seed 0 --iterations 1`. Cross the original strip lengths (180 and 280 mm) and excess lengths (0, 5, 15 and 25 mm) with the existing unconstrained runs and the new `--free-receiving-line` condition. Re-run the unconstrained 180/0 and 180/25 controls in the new executable. For each solver iteration, the new condition reconstructs the receiving line with its cut segment lengths and current segment headings and restores its mass center before contact projection. The line can translate and bend. This is a kinematic intervention. The cotton, long panel and stitching parameters are identical. Check the realized segment error after contact, short and long arc lengths, seam closure, self-intersections, settling, and height at the 15 mm section. A height near the physical scan range with an open or moving seam cannot establish successful transfer.
To trace the extra 2D successes into drape, supply `--matched-targets` from the sparse v1 same-gather trace to the routed edit summary. `prepare_routed_edit_drapes.py` then takes the complete model edit archive, both 488-garment repair archives, clean/sparse records, sparse predictions, model chain, priors, bands and native dataset path. It selects every new paired repair with a successful clean reference edit and propagated model edit before inspecting the 3D outputs. The selection is conditional on a 2D gain. It exports the identical 0 and +5 mm requests after direct editing, both learned-graph repair targets, the length graph with the attributed target and the clean program. An unaccepted edit leaves its input in place and has its acceptance flag recorded. Run `run_paired_drape.py --routed-edit-study` into `simulations` and `--edit-reference-only` into a separate `reference_repeat` directory, using the same native configuration, input IDs and exported variants. Run `score_routed_edit_drapes.py --study STUDY_DIR --out NEW_JSON`. The scorer retains mesh failures, compares the final +5 mm surfaces against both independently simulated clean edits, and compares the centroid-removed target seam motion to the independent repeat.

For the physical comparison run `score_receiving_line.py --archived PREVIOUS_METRIC_STUDY --study LINE_STUDY --out NEW_JSON`. At 25 mm excess, repeat line/control on both strip lengths with four iterations at 10 and 5 mm mesh spacing. Use `--refinement` to score these four pairs. The published height targets are approximate readings for the six eased geometries. The two zero-excess conditions are digital controls.
For the four registered-garment drape comparisons, run `trace_registered_gather_material.py --study STUDY --dataset NATIVE_DATA --config NATIVE_CONFIG --out NEW_JSON` in the native mesher environment. Use the pilot and all three prospectively selected follow-ups. The scorer reconstructs each native mesh with its registered material marks, checks vertices and faces against both simulations, and follows each ordered short-side CAD sample to its shared global vertex on the other side. On one garment a junction was absent from the simulator's stitch-label polyline. The direct material map recovered all 14 distinct vertices. For the remaining three garments the label-based and CAD-based estimates agree to floating-point precision.

The tabletop profile reports both the vertical range and the range after removing section tilt. The latter fits a line in the vertical section and rotates the sampled polyline to that line, following the scan analysis in Lee et al. The fit integrates along the intersected segments and is invariant to triangle subdivision. Replaying the original simulation settings produces both values in the same run. Use `sections["15"]["detrended_range_mm"]` for the tilt-corrected result.
To compare the tilted and corrected profiles on the eight pairs, save the reruns as `detrended/L{length}_E{excess}_{control,line}.json` under the line study and pass `--detrended` to `score_receiving_line.py`. It verifies the settings, both final arc lengths, termination, last moving fraction and original vertical range before scoring the rotated section.

### Regenerating the clean edit and crossing native mesh connectivity

Run `replay_native_gather_edits.py --study VARIANTS --dataset NATIVE_DATA --vary body --out BODY` in the original GarmentCode drafting environment, then repeat with `--vary design` and a separate output. The strict screen changes one numeric input, brackets the two requested short lengths, preserves the directed gather and requires its original declared factor to within 0.00001. Run again with `--local-sweep` and fresh output directories to search intermediate brackets and measure changes to that factor. Score absolute final outlines only on exact native replays (maximum boundary error at most 0.0001 mm). Record achieved short lengths, partner motion divided by the original factor, program-declared factors before and after, and paired outline separations. The nine routed gains are a conditional mechanism sample. For the separate twelve, pass their existing selection file to `prepare_routed_edit_drapes.py --reference-roster` before replay. Keep the two denominators separate.

In the native drape environment run `cross_gather_topology.py --source ORIGINAL_REGISTRATION_STUDY --out NEW_CROSSED_DIR --dataset NATIVE_DATA --config NATIVE_CONFIG --texture NATIVE_TEXTURE --system-dir NATIVE_SYSTEM --prepare-only` on the pilot and three following registrations. The preflight validates material and face identities and the original drapes' input geometry before scoring each initial state. Drop `--prepare-only` to compute the two missing topology/allocation combinations twice each. Report paired material distances and within-cell repeat variation separately from collision and convergence diagnostics. The fixed-connectivity intervention uses [Floater's mean-value weights](https://doi.org/10.1016/S0167-8396(03)00002-5) to extend imposed boundary displacements inside the flat panel.

### Holding the native gather fixed and asking for another dimension

Run `replay_fixed_fullness_edits.py --study VARIANTS --dataset NATIVE_DATA --out FIXED` separately for the nine gains and the twelve preselected reference-editable patterns. It requires an exact native source-outline replay, perturbs active continuous design parameters within 10% of their declared ranges and primary body measurements within 15%, then solves for the unchanged declared factor and requested short length. The bounded search includes individual controls and up to two feasible, locally independent pairs per family (body/body, design/body, design/design), ranked by the minimum normalized parameter displacement at first order. It records the control values needed to regenerate each native edit, achieved dimensions, alternate outline separations and changes to the other seam types, directions and gather factors. Both requests must reproduce to 0.001 mm and the target factor to 0.00001.

Use `measure_secondary_gather_edit.py --native FIXED --ids VARIANTS/ids.txt` with the sparse/clean records, sparse predictions, original priors, bands and native dataset. Compare default `--query longest`, `--query conditional` and `--query connected` in separate directories. The first chooses the longest non-target edge across the two target panels. The latter two maximize the predicted reduction in centered vertex variance on these panels or their stitched neighbors, conditioning on the known target chords. Each uses the training shape prior, a local chord linearization and 1/12 square mm rounding variance. Give every editing arm the same selected edge and round its source-program length to the nearest integer mm. Add the secondary constraint under exactly the movement budget of the primary-only solve. The unmodified one-dimension solver must reproduce the existing single-dimension exports. Repeat with `--shape-initialization` to condition training-panel vertex displacements on the requested measurements and any inferred directed gathering relation. Verify candidate movement from the original geometry before accepting it. Count a failed solve at its deployed fallback. Compare corresponding native samples both in their original panel frames and after proper per-panel rigid alignment.

For a training-program query, run `transfer_gather_query.py --train CLEAN_V2_TRAIN --sparse SPARSE_V1 --dataset NATIVE_DATA --study GAINS --study REFERENCE --out DONORS`. This uses up to two training designs matching the requested directed seam and panel topology, retrieved within the original 16,000-record window. All 500 validation design identities are excluded. Linearize the donors' program responses to bounded control changes and transfer relative variation in unrequested edge lengths on compatible panels. Apply `--query transferred --training-queries DONORS` to the existing solver and initialization comparison. An unsupported query falls back to the longest local edge. Run `score_secondary_gather_edits.py --source FIXED --study SCORED_CASES --ids VARIANTS/ids.txt --query POLICY --out NEW_JSON` for each roster, solver and query. Count solvable source interventions separately from garments. Report design-weighted errors on all available source targets and the achieved-constraint pass counts alongside them.

For an independent physical observable, rerun marked cotton coupons with the cut metric, 8 mm band, 10 mm grid and one solver iteration at 180 and 280 mm with 5 and 25 mm excess. Read `seam_planform` from `drape_muslin_coupon.py`. The estimator fits a minor circular arc through the projected endpoints with arclength-weighted radial residuals, using the average position of each stitch pair. Straight lines report zero curvature and a null radius. Compare with the radii reported in the text accompanying Fig. 8 of [Lee et al.](https://doi.org/10.1186/s40691-023-00364-6). Verify the fit residual, relaxation, seam gap and section height before interpreting the radius.

### Material motion near the gather and fixed-connectivity continuation

Use `trace_panel_edit_neighborhood.py --study EDITED --repeat REFERENCE_REPEAT --config NATIVE_CONFIG --out METRICS` in the native mesher environment. Preserve the original garment order. At each of 32 short-edge arclength fractions, trace into the two flat panels along their respective normals. Exclude rays crossing a cut boundary before the probe. Compare all methods and both independent reference edits on their common material support. Record coverage and convergence alongside the paired differences. To compare the same graph across two shape priors use `--methods model_localized previous --control-study ORIGINAL --control-method model_localized`.

To isolate settling effects run `run_drape_continuation.py` with the same study, repeat, native configuration, texture, system directory and native dataset. Use separate output roots for `--mode preflight`, `--mode warm` and `--mode cold`. Begin with `--limit 1`. Each edited mesh inherits the source mesh connectivity and material identities. Warm trials start from the separately archived zero-edit drape for their arm, with zero velocity and full gravity. Cold trials start with the same target rest geometry in the native sewing pipeline. Each mode includes a zero-change control and an independently initialized reference pair. Score warm and cold separately with the material probes.

To reproduce the two possible drafts use `drape_ambiguous_program_edits.py prepare` with both fixed-fullness cohorts and their secondary measurement results. Supply the transferred training queries and frozen solver inputs with `--with-solver`. Run `simulate` with the native drape configuration and then `score` in the same output root. Report distances to both candidate drafts and the variation between independent drapes of each. All alternatives use the same default body and original panel placements.

### Verifying alternate drafts and transferring a requested change

Run `check_native_edit_alternatives.py` on the two fixed-fullness cohorts with the native dataset and frozen clean SGSL records. For each source intervention evaluate both requests against its own harvested graph and the original frozen graph. The latter addresses canonical vertices, so reorder native vertex identifiers while keeping every full-precision edge in place. The established acceptance rule allows warnings and excludes failures at T0, T1 and T2. At +5 mm record changes in every declared ease bound between viable alternatives in addition to gather factors. For another cohort supply its exact `--roster` and `--cohort`.

Use `score_alternative_edit_motion.py --study ALTERNATIVES --fixed FIXED --out OUT` to compare correct and swapped secondary measurements on the same CAD edges, with separate scores for the requested edge, the remaining edges and panels carrying none of the three specified edges. The two rows are interventions on the same garment.

Use `transfer_edit_response_field.py` to predict the signed change in other edge lengths from the difference between two requested measurements. Center the bounded response fields within each training donor and estimate the length slope with integer-mm rounding variance of 1/12. Take the mean over compatible donors for each edge, and use zero response where unsupported. For full geometry run `solve_transferred_gather_edits.py` with the same measured alternatives, training queries, clean/sparse records, predictions, priors and bands. Compare fixed and adaptive ease crossed with static and transferred soft length targets. Apply soft targets relative to the original primary-only solver output for that request. Adaptive ease may increase the bound only on an existing directed ease incident to the measured edge, with both edge targets supported and an 8% upper limit. Keep the movement budgets, acceptance and external program checks of the two-dimension solver. Evaluate all deployed candidates including fallbacks. For a drape comparison supply `drape_ambiguous_program_edits.py simulate` with `--baseline-study ALTERNATIVES --field-study FIELD_SOLVER --field-policy transfer_ease` and a fresh output. It reuses exactly matched source drapes and computes changed candidate geometries.

The first exploratory three-garment series used `transfer_gather_query.py --vertex-order native`. This matches equal vertex identifiers directly and can miss compatible edges on reversed native panels. The canonical correspondence run uses the same donor ranking, native edge indices and training window with `--vertex-order canonical`. To repeat the prospective experiment pass both original ID lists to `prepare_routed_edit_drapes.py --replication-exclude` as two separate options, replay the resulting twelve patterns, and fit canonical-order queries with the same donor search. The replication subset is selected solely by pre-existing clean-reference edit feasibility and hash order. Among these garments evaluate all source variants, then select at most one pair per garment with a non-target edge difference above 1 mm, retaining the largest separation among feasible pairs. Report coverage of both source replay and donor support.

Run `trace_frozen_ratio_disagreements.py --arm CLEAN --out CLEAN_DISAGREEMENTS` after the arm passes its frozen audit. It reconstructs predictions on individual ease and gather seams and requires exact per-garment agreement with the pinned grade. For each other completed arm add `--track CLEAN_DISAGREEMENTS` and a new output path to retain the same clean seam identities even when the observed length ratio crosses the threshold. For the training query ablation, pass `--all-feasible` when regenerating disjoint donor queries to keep all feasible one- and two-control solutions within their native ranges.

To verify the source of each difficult gather in the frozen clean arm, run `audit_clean_gather_sources.py --traces CLEAN_DISAGREEMENTS --dataset NATIVE_DATA --rules SELECTED_VALIDATION_HARVEST --out OUT` in the native program environment. Compare the unrounded factor, unique native stitch incidence, released curve lengths, original harvest qualifications and native re-execution. Report program-factor fidelity and geometric conformity separately.
