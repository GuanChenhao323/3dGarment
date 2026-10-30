# Data audit (server `123.184.7.214`, 2026-10-30)

Shared, read-only datasets at `/home/nvme04/datasets/garment/` (owner: project lead). Rules: read in place, never
copy into a home directory or this repository, write outputs/caches to `~/sim_outputs`, `~/cache`; missing data is
requested from the lead, not downloaded by us. Everything below was checked with `ls`/small Python scripts on the
server; numbers are from the files, not from papers.

## 1. GarmentCodeData v2 — `garmentcode-v2/`
- Source: ETH Research Collection doi:10.3929/ethz-b-000690432, **CC BY 4.0** (cite Korosteleva et al., ECCV 2024).
  Copied from the HF mirror `Pekcfe/GarmentCodeData`; batch 0 default_body verified byte-identical to the official
  archive (dataset README).
- Layout: `data/garments_5000_<0..35>/{default_body,random_body}/<design_id>/` with
  `<id>_specification.json`, `_design_params.yaml`, `_body_measurements.yaml`, `_sim.ply`,
  `_sim_segmentation.txt`, `_boxmesh.ply`, `_render_front.png`, `_render_back.png`. Per-batch
  `dataset_properties_<body>.yaml` (generator seed, body sample set `body_shapes_and_measures_2023-12-30`).
  No `archives/` left (extracted, then deleted).
- Spec: `properties = {curvature_coords: relative, normalize_panel_translation: false, normalized_edge_loops: true,
  units_in_meter: 100}` -> cm, loader scales ×10. Edge curvature types seen: none (line), `quadratic`, `cubic`,
  `circle` `[radius_abs_cm, large_arc, right]`. Panel `rotation` is Euler degrees.
- **design id vs body**: `random_body/<id>` has the same design id and identical `design_params.yaml` as
  `default_body/<id>` (e.g. batch 0: 2,953 of 3,308 random-body ids also in default_body). A design therefore
  appears with two bodies; splits must be by design id across both folders (CONVENTIONS §6).
- **body id**: `random_body` measurement yamls carry no body id. Harvest uses a hash of the measurements
  (`b<sha1[:12]>`). The body archive (§2) names bodies `00000..04999`; mapping measurements -> archive id is a TODO
  (exact match on the yaml values) before body-level split hygiene can be cross-checked with other projects.

### Official split `GarmentCodeData_v2_official_train_valid_test_data_split.json`
- Lists only `default_body` paths: training 102,660 / validation 6,270 / test 6,265 (115,195 total), 112,016 unique
  design ids.
- **Leak**: batches `garments_5000_12` and `garments_5000_13` share 3,179 design ids with identical
  `design_params.yaml` (specs differ in float noise). **612 of these ids are in `test` in one batch and `training`
  in the other.** The official split therefore violates CONVENTIONS §6 as-is.
- Our `harvest.dataset.build_shards` split (sha1(seed:design_id), design and body) is leak-free by construction; the
  choice between it and a de-leaked official split is open (status report, question to the supervisor).

### Rotation convention
- Placement uses pygarment `rotation.euler_xyz_to_R` = Rz·Ry·Rx (also in `meshgen/boxmeshgen.py`, i.e. the
  simulator), which is what `core.pattern._euler_xyz_matrix` implements. pygarment `Panel` serialises with scipy
  intrinsic `'XYZ'` (= Rx·Ry·Rz). The two differ only with >= 2 non-zero angles: in the 200-garment pilot 72 of
  2,129 panels, all of the form `[180, θ, -180]`, for which both orders give the same matrix (checked by hand). No
  action needed.

## 2. GarmentCode bodies — `garmentcode-bodies/5000-body-shapes-and-measures/`
- `5000_body_shapes_and_measures.tar.gz` (7.4 GB, SHA-256 in README): `meshes/<id>_<pose>.obj`,
  `measurements/<id>.yaml`, `meta/<id>_meta.json`. CC BY 4.0 (ETH GCD). Not extracted on the shared disk; extract
  only `measurements/` into `~/cache` when the body-id mapping is needed.

## 3. GCD-MM — `gcd-mm/external-snapshot-v1/`
- `gcd-mm.parquet` (122,893 rows, 8 columns), `garment_specifications_archive.tar.gz`, `garmentcodedata_datasplit.json`,
  AIpparel-Code commit metadata (`c08e089`, 2025-07-06), split-disambiguation audit.
- `gcd_mm_editing_corrected.zip.part.incomplete` is an intentionally kept partial download (not usable).
- **License unspecified** for the data assets (AIpparel code is MIT; the README says this does not cover the data).
  Fine for internal research; check before releasing anything derived from it.
- No AIpparel **weights** and no AIpparel **outputs** on the server.

## 4. PatternRig — `patternrig/`
- What it is: another project's (`/home/nvme01/modify2garmentcode`) versioned procedural-intervention dataset built
  from GCD batch 0 (default + random body) by re-running GarmentCode programs with interventions.
- Status (its DATASET_CARD): **in progress, not produced**. First 512 base requests: 250 reproduced, **262
  rejected for original-version drift** (re-running GarmentCode does not reproduce the stored GCD spec). Source data
  CC BY 4.0 (ETH archives); the card defines access policies (protected supervision must not be opened as model
  input).
- Use for us: none now. Its drift rate is a useful cross-check of our re-instantiation fidelity (§7).

## 5. NeuralTailor test set — `neuraltailor-data/test/`
- 7 folders of 150 garments each (`dress`, `jacket_hood_sleeveless`, `jacket_sleeveless`, `jumpsuit`,
  `skirt_waistband`, `tee_hood`, `wb_jumpsuit_sleeveless`) + `test.zip`. Korosteleva & Lee 2021/2022 format; license
  to be confirmed from the original release (Zenodo, CC BY 4.0 for the 2021 dataset). Relevant for SewFormer-era
  baselines (E1), not for E0.

## 6. GarmentX / GarmentDiffusion reproduction data
- `garmentx-data/extracted/<id>/`: `design_params.yaml` + `render_front.png` only (GCD ids) — inputs for GarmentX
  reproduction; no GarmentX outputs.
- `garmentdiffusion-data/`: `cache_*.npz` (2428 / full / strat500) and `gcd_patterns/` (3,804 entries) — inputs/caches
  for GarmentDiffusion reproduction; no outputs.

## 7. Baselines for the E0 census (D-004)
| method | weights on server | released outputs on server | note |
|---|---|---|---|
| AIpparel | no | no | weights are public on Hugging Face (MIT code); GCD-MM inputs present -> first priority |
| SewFormer | no | no | public code + weights (SewFactory) |
| SewingLDM | no | no | check whether weights are released |
Nothing can be run until the weights are placed on the shared disk (rule 3: the lead downloads). Requested in the
status report.

## 8. pygarment / GarmentCode version used
- GarmentCode `master` d449629 (2025-06-29), pygarment 2.0.2, cloned to `~/GarmentCode` and put on `PYTHONPATH`
  (configs: `paths.garmentcode_repo`). The PyPI wheel `pygarment==2.0.2` is broken (installs top-level
  `garmentcode`, not `pygarment.garmentcode`) and is not used.
- GCD v2 was generated in early 2024; d449629 is newer. Re-instantiation on the pilot: 144/200 match the stored spec
  (< 0.5 mm, same panels and stitches), 49 differ in vertex positions (p95 6.5 mm), 7 in vertex counts. PatternRig
  saw 262/512 drift with its own GarmentCode copy. Pinning the exact GCD-v2 generator commit is open; the harvest
  always records the constraints on the **stored** spec geometry and flags the mismatch per garment.

## 9. Loader verification (`scripts/verify_loader.py`, 200 pilot garments, 14,552 edges)
| edge type | n | max abs ΔL vs pygarment (mm) | max midpoint distance (mm) |
|---|---|---|---|
| line | 11,013 | 2e-13 | 2e-13 |
| quadratic | 1,428 | 5e-11 | 3e-13 |
| cubic | 976 | 1e-7 | 3e-13 |
| circle | 1,135 | 0.002 (quadrature) | 0.001 |
Before CR-001 the circle row was 4,680 mm / 1,722 mm (radius heuristic + inverted side). cm -> mm (×10) and the
relative control-point conversion were already correct.

## 10. Environment notes
- GPUs visible to this account: 4 × A800 80 GB (lead's README: cards 1, 2, 5, 6, shared with two students; check
  `nvidia-smi` first, announce large jobs in the group). Driver CUDA 12.2: `warp-lang` must be < 1.10 (1.18 needs
  CUDA 13 and silently falls back to CPU); 1.9.1 installed and sees `cuda:0`.
- venv `~/venvs/sewable` (Python 3.10.6, numpy 2.2.6). Unit tests on the server: 290/290 at 62055fb except
  `test_pipeline_xpbd.DrapeTest.test_garment_hangs_on_shoulders` (strain p95 0.1026 vs < 0.1 on CPU warp/numpy 2.2;
  passes locally) — tolerance issue for the pipeline owner.
