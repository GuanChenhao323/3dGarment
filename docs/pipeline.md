# Pipeline (D1–D5): Automated 3D Garment Simulation Pipeline from 2D Pattern Pieces using XPBD

Package `sewable/pipeline` (agent P). Sponsor deliverables:

| | deliverable | module | entry point |
|---|---|---|---|
| D1 | parser (JSON flavours + ASTM/AAMA DXF) | `parse.py` | `load_any(path) -> Pattern` |
| D2 | meshing with seam vertex correspondence, initial placement | `mesh.py`, `place.py`, `body.py` | `mesh_pattern`, `initial_placement`, `procedural_body`, `load_obj_body` |
| D3 | XPBD drape (numpy reference + NVIDIA Warp kernels) | `xpbd.py`, `xpbd_warp.py` | `XPBDConfig`, `simulate(mesh, body, cfg) -> SimResult` |
| D4 | viewer | `viewer.py` | `write_html_viewer(sim, pattern, path)`, `write_panel_png` |
| D5 | report | `report.py` | `write_report(sim, check_report, path) -> dict` |

End to end: `python scripts/run_pipeline.py PATTERN [--body procedural|body.obj] [--fabric cotton|denim|silk]
[--mesh-mm 10] [--placement auto|metadata|heuristic] [--backend auto|numpy|warp] --out DIR`.
Exit code 0 when the drape reached static equilibrium, 2 otherwise. Config: `configs/xpbd_default.yaml`.
Test fixtures: `pipeline/fixtures.py` (`tank_top`, `square_sheet`).

## 1. D1 parser

`load_any` dispatches on content (`detect_format`): gslm-lite (`"format": "gslm-lite"`), GarmentCode/GCD spec
(`pattern.panels` dict with `vertices` + `edges`), PatternGSL (panel list + `meta`/`stitches`), DXF (extension or
`SECTION … ENTITIES`). Every result goes through `normalise`:

- **Units.** Same bounds as `core.load_garmentcode` (D-018, constants in `sewable/core/pattern.py`, read at call
  time): each panel extent (max bbox side) must lie in `MIN_EXTENT_MM`–`MAX_EXTENT_MM` = 20–5000 mm, and the
  garment's median panel extent in `MIN_MEDIAN_EXTENT_MM`–`MAX_MEDIAN_EXTENT_MM` = 40–3000 mm
  (`core.pattern.check_median_extent`), else `UnitError`. The per-panel bound catches ×1000 mistakes and admits
  gathered tiers up to 5 m; the garment median is a sanity bound for gross corruption only (D-019: real medians span
  74–1716 mm, so no per-garment bound separates ×10 from real data). Unit mistakes are caught per input directory by
  `core.pattern.check_batch_median_extent` (harvest summary `batch_unit_check`, E0 `batch_unit_check.json`).
- **Orientation.** CW loops are reversed, stitch edge indices remapped, and `flip` toggled when exactly one side of
  a stitch was reversed (unless the flip came from 3D placement, which is then re-derived).
- **References.** Every stitch must reference an existing panel edge (`FormatError` otherwise).
- **Provenance.** `pattern.meta['parse'] = {source_format, source, sha256, reversed_panels, n_stitches, stitches:
  present|unknown, flip_sources}`.

**PatternGSL.** The paper publishes no formal schema; the converter assumes (and `pattern_to_patterngsl` writes):
`meta.scale` σ with `v_gsl = σ · v_local` (local unit `meta.units`, default cm, or `units_in_meter`); panels as a
list with `vertices`, `translation`/`rotation` (local units, Euler XYZ degrees; `meta.translation_normalized`
switches scaling on), and `edges` with `type ∈ {line, quadratic, cubic, arc, curve}`; curve parameters are
edge-relative (GarmentCode convention `P = S + cx (E−S) + cy rot90(E−S)`), arcs `[r/chord, large_arc, right]`,
`curve` edges carry `N_s` edge-relative samples that are fitted with a least-squares cubic (two-sided error recorded
in `meta['curve_fit_error_mm']`). Stitches are index pairs `[[p, e], [p, e]]`, `[p, e, p, e]` or dicts with optional
`flip`. Without `flip`, flips are derived from placement when every panel has one, else `flip_source='default'`.
**Verify against real PatternGSL files on the server** and adjust `patterngsl_to_pattern` only.

**DXF.** `sewable.compile.read_dxf` (mm, ENGLISH already scaled) via `compile.dxf.as_legacy_tuples`; fallback
`read_dxf_minimal` (POLYLINE/VERTEX, LWPOLYLINE, LINE, POINT, TEXT; `$INSUNITS` / `Units: ENGLISH` scaling).
Boundary = layer 14 sew line when present (simulation needs the sew line), else layer 1 cut line
(`panel.meta['dxf_boundary']` says which). Edges: layer-2 turn points when they lie on the chosen polyline, else
corners with turning angle > 12°; each run becomes a `Line` (deviation < 0.1 mm) or a cubic fit, split recursively
until point→curve error ≤ 0.5 mm and curve→polyline overshoot ≤ max(0.5 mm, 10 % of the longest segment).
Layer-15 `placement:` annotations (written by `compile`) restore `Panel.placement`. **DXF has no stitches**:
`pattern.stitches == []`, `meta['stitches'] == 'unknown'`; the drape then has nothing to sew (policy: report
unknown, never infer seams from geometry).

## 2. D2 meshing (`mesh_pattern(pattern, target_edge_mm=10)`)

1. **Seam-consistent boundary sampling.** Union–find over edge references linked by stitches; every edge of a
   component gets `n = ceil(max_len / h)` segments and is sampled at arc-length fractions `k/n` (exact for lines,
   0.25 mm chord table otherwise). Stitch `k` pairs `a[i] ↔ b[i]` (`flip=False`) or `a[i] ↔ b[n−i]`
   (`flip=True`). Ease and gather seams therefore pair *proportional* positions (a 1.5 gather has 1.5× the
   spacing on the gathered side). Unstitched edges: `ceil(L/h)` segments. Corners are shared by consecutive edges.
2. **CDT.** `triangle` (`pq28Ya…Y`, no Steiner points on segments) when installed; otherwise the pure
   numpy/scipy fallback: hexagonal interior lattice (spacing h, ≥ h/2 from the boundary) + 4 far "super" points
   → `scipy.spatial.Delaunay` → missing boundary segments recovered by Sloan's edge flips → triangles outside the
   loop removed (centroid parity; exact because all boundary segments are edges) → Lawson flips with locked
   boundary → 3 guarded Laplacian smoothing passes (moves that flatten/invert a triangle are reverted until clean)
   → Lawson again. Boundary vertices are never moved or added, so seam correspondence survives; concave loops
   (armholes, necklines, combs) work. Measured: synthetic garments min angle 22–30°, 5th percentile 36–54°.
3. **`GarmentMesh`**: `rest_2d (N,2)`, `vertex_panel`, `faces`, `face_panel`, `boundary {vid: (panel, edge,
   fraction)}`, `edge_vertices {(panel, edge): vids start→end}`, `seam_pairs` (per stitch `(K,2)`), `stitch_refs`,
   `x (N,3)` after placement, `quality` (min angle, p05, edge lengths, per panel area/counts), `meta`.
   `check_mesh(mesh, pattern)` validates positive areas, boundary segments = single-triangle edges, no mesh edge
   crossing the boundary, area equality, equal seam counts and flip.

Panels are not merged along seams: sewing is a constraint (Sec. 4), which keeps per-panel strain and seam
alignment measurable.

## 3. Body and initial placement

**Body** (`body.py`; frame y up, mm, front +z, body left +x as GarmentCode/SMPL). `load_obj_body` reads OBJ
(fan-triangulated polygons), auto-detects m/cm/mm from the height, and estimates landmarks (height proportions,
torso half-width/depth from the central occupied run of an x-histogram at waist and chest height, arms by PCA of
vertices outside the torso above the hip). SDF grid (`SDFGrid.from_mesh`, default 15 mm, 60 mm padding):
unsigned distance = exact point–triangle distance over the 16 nearest candidates (KD-tree on the centroids of a
subdivision with edges ≤ h, so large triangles are not missed); sign = majority vote of ray parity along x, y, z
(per grid column, all crossing triangles binned and prefix-summed). Requires one closed surface (GCD/SMPL bodies);
overlapping closed components break parity. Queries are trilinear (value and central-difference gradient);
outside the grid the value is box distance + clamped value. `procedural_body()` is a 13-capsule A-pose mannequin
with an exact analytic SDF (vectorised), exact landmarks and a display mesh.

**Placement** (`initial_placement(mesh, body, pattern, mode='auto')`):

- `metadata` (auto when every panel has a placement): GarmentCode box arrangement, `x = R_xyz(rot) [u, v, 0] + t +
  offset_mm`. GCD translations are in the GCD body frame; use the matching GCD body mesh (cm → mm automatically) or
  pass `--offset-mm`.
- `heuristic`: panels are classified by name (front/back/left/right/sleeve/skirt/pant/collar/cuff/band/wb…), then
  by stitch-graph adjacency (self-stitched smaller panel → sleeve; side from the front armhole it is sewn to), then
  "largest pair = front/back" seeds. Ring panels are wrapped *isometrically* (arc-length) around an elliptic
  cylinder = torso half-width/depth + 25 mm (scaled up if the ring is wider than its perimeter); front centred at
  +z, back at −z, left/right halves beside the centre line; upper garments start 40 mm above the shoulder, lower at
  the waist. Sleeves are wrapped around the arm axis (outward normal enforced). Attached pieces (waistbands,
  collars, cuffs) are wrapped on the same ellipse next to the edge they are sewn to; anything else is placed facing
  out at its neighbour edge.
- Then every vertex with SDF < 5 mm is pushed out along the gradient (6 passes). `mesh.meta['placement']` records
  mode, roles, `inside_before`, `inside_after` (vertices still inside; tests require 0).

## 4. D3 XPBD (`simulate(mesh, body, cfg, callback=None, pinned=None)`)

Both backends consume one `ConstraintSet` from `build_constraints(mesh, cfg)` (SI units: m, kg, s) and run the same
schedule. Masses: lumped triangle area/3 × `density_kg_m2`; pinned vertices get `w = 0`.

**XPBD update** (Macklin et al. 2016), constraint j, substep h, α̃ = α/h²:
`Δλ = (−C − α̃ λ) / (Σ_k w_k |∇_k C|² + α̃)`, `λ += Δλ`, `Δx_k = w_k ∇_k C Δλ`; λ reset every substep.
Within a constraint group the corrections are accumulated (Jacobi) and applied as `x += ω Σ Δx / count`
(`relaxation` ω = 1, count = active constraints per vertex); groups run sequentially. `solver='gauss_seidel'`
(numpy only) replaces Jacobi by graph-coloured Gauss–Seidel (greedy colouring; each colour vectorised).

| constraint | C | where | compliance α |
|---|---|---|---|
| stretch | `‖x_i − x_j‖ − L_ij` | every mesh edge | `c_stretch · L² / A_e`, A_e = (A₁+A₂)/3 |
| shear | `‖x_c − x_d‖ − L_cd` | diagonal across every interior edge | `c_shear · L² / A_e` |
| bend | dihedral angle θ (rest 0, panels flat) | every interior edge (a,b; opposite c,d) | `c_bend · (A₁+A₂) / (3‖e‖²)` (discrete-shell scaling) |
| sewing | `‖x_i − x_j‖` (rest 0) | corresponding seam vertices of the two panels | log-linear ramp `sew_compliance_start → sew_compliance` over `sew_ramp_frames`; during the ramp C is clamped to `sew_max_step_mm` (bounded closing speed), unclamped afterwards so loaded seams cannot unzip |
| body | `d = sdf(x) < margin ⇒ x += (margin − d) n` | every free vertex | hard projection; Coulomb friction on the tangential substep motion: static if `‖Δx_t‖ < μ_s·depth`, else scaled by `min(1, μ_k·depth/‖Δx_t‖)` |
| self | vertex–triangle: keep the side from the substep start at distance ≥ thickness (barycentric-weighted), then vertex–vertex repulsion to thickness | candidates from the spatial hash broadphase (triangle AABBs inserted into all overlapped cells, exact cell keys); pairs sharing a sewing node or a mesh edge excluded | hard, Jacobi-averaged |

Dihedral angle `θ = atan2((n̂₁×n̂₂)·ê, n̂₁·n̂₂)` with Bridson et al. 2003 gradients (sign fixed by a
finite-difference test, `_BEND_SIGN = −1`). Material compliances are inverse moduli: `c_stretch = 1/Y` (membrane
stiffness N/m), `c_shear = 1/Y_s`, `c_bend = 1/B` (bending rigidity N·m).

**Substep** (`substeps` per frame, `fps` 60): `v += g·s(frame)·h`, `v *= 1 − damping·h`, speed clamp, predict
`x += v h`; `iterations ×` {stretch, shear, bend, sewing groups → body collision (friction on the last
iteration) → self-collision}; pins reset; `v = (x − x_start)/h`. Gravity is 0 for `zero_gravity_frames` (seams
close first), then ramped over `gravity_ramp_frames`.

**Static equilibrium** (GCD): after `max(sew_ramp_frames, zero_gravity_frames + gravity_ramp_frames)`, fewer than
`static_fraction` = 1.5 % of vertices move more than `static_move_mm` = 0.3 mm per frame for `static_consecutive`
= 3 frames. Note: GCD states 0.04 cm = 0.4 mm; the interface fixes 0.3 mm (stricter) — both are config values.
Caps: `frame_cap` 2400, `time_cap_s` 300. `stopped_by ∈ {static, frame_cap, time_cap, callback, diverged}`.

**Presets** (`FABRIC_PRESETS`, `configs/xpbd_default.yaml`), order-of-magnitude, not measured:

| fabric | density kg/m² | Y N/m | Y_s N/m | B N·m | μ_s / μ_k |
|---|---|---|---|---|---|
| cotton | 0.15 | 2e4 | 1e2 | 1e-5 (~0.1 gf·cm²/cm) | 0.5 / 0.35 |
| denim | 0.35 | 5e4 | 3e2 | 5e-5 | 0.6 / 0.45 |
| silk-like | 0.06 | 1e4 | 3e1 | 1e-6 | 0.3 / 0.2 |

Calibrating these against Kawabata/FAST data (or CLO presets) is future work; the Jacobi solver under-converges
stiff stretch (≈2 % mean strain on a 40 mm hanging sheet), so effective stiffness depends on resolution and
substeps.

**`SimResult`**: `positions` (every `record_every` frames + final, mm float32), `frames`, `final`, `static_frame`,
`frames_simulated`, `seam_alignment_mm` / `seam_alignment_max_mm` per stitch (mean / max distance between
corresponding vertices), `penetration` (`body_vertices_inside`, `body_vertices_beyond_margin`,
`body_edge_midpoints_inside`, `body_edge_midpoints_beyond_margin`, `self_intersecting_edges` = edges crossing a
non-adjacent garment triangle, GCD's cloth–cloth count), `strain` per panel (mean, p95, min, max, histogram over
`strain_bins`), `runtime_s`, `backend`, `config` echo, `history` (moving fraction, seam mean, contact counts),
`mesh`, `meta` (stopped_by, versions, constraint counts). Edge-midpoint counts include chord sagitta on curved
limbs (35 mm edges on a 70 mm radius dip ≈ 2 mm) — use the `beyond_margin` variant as the penetration signal.

**Measured (numpy reference, this container, 2 CPU cores):** tank top (`fixtures.tank_top`, 35 mm mesh, 700
vertices, 1258 triangles, self-collision on): seams 57 mm → < 0.01 mm, static at frame 126,
0 vertices inside the body, 0 self-intersecting edges, ≈ 7.5–8 s (≈ 60 ms/frame, self-collision ≈ 45 %).
Hanging 400 mm sheet (130 vertices, 4 pinned corners): static at ≈ 155–170 frames for all presets.

## 5. D4 viewer and D5 report

`write_html_viewer(sim, pattern, path, mesh=None, body=None, overlays=None)` writes one self-contained HTML file:
three.js r128 from `https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js` (exact pinned version; the
only network fetch), all data embedded as JSON (≤ 30 subsampled frames with a slider, faces, per-panel colours,
seam vertex pairs with ids, flip and alignment, body display mesh), mouse orbit/zoom/pan, light/dark aware, and
the 2D panel PNG embedded as base64. `write_panel_png` (matplotlib) draws panel meshes, outlines, seam
correspondences (squares mark the first pair, i.e. the orientation) labelled `s<k> (alignment)`, and optional
overlays `{"source": Pattern, "solved": Pattern, "compiled": {panel: polyline}}` (dashed / solid / dotted) — the
hooks for the solver and compiler stages.

`write_report(sim, check_report, path, mesh=None, pattern=None, extra=None)` writes
`format: sewable-pipeline-report, version 1` with `runtime_s`, `backend`, `convergence` (static frame, stopped_by,
criterion), `penetration`, `seam_alignment` (per stitch + mean/max), `strain`, `mesh` quality, `placement`,
constraint counts, `t5` (compact verdict for SewCheck T5: converged, seams closed within 2 mm, penetration),
`config`, `versions` (python, platform, numpy, scipy, matplotlib, warp, triangle, sewable, pipeline, xpbd), the
embedded SewCheck report (`Report.to_json()` + `spr`, or any dict) and `parse` provenance.

## 6. Backend parity test plan (numpy vs Warp)

Both backends share `build_constraints` (identical index arrays, rest values, compliances, nodes, exclusion keys)
and the schedule helpers `gravity_scale_at`, `sew_alpha_at`, `settle_frame`. Kernel ↔ function map in the
`xpbd_warp.py` docstring. Body collision in Warp always uses the SDF grid, so parity runs bake the procedural
body once (`body.ensure_grid(15); body.analytic = None`) and give both backends the same grid.

1. **Unit parity (per kernel)** on random states of the tiny garment: one launch of each kernel vs the numpy
   function on the same inputs (stretch/shear/sew, bend, apply, body collision with friction, VT, VV). Expect
   ≤ 1e-5 m difference (float32 vs float64; atomics change summation order).
2. **Trajectory parity** (`WarpTest.test_numpy_warp_parity`, auto-skipped without Warp): tank top, 35 mm mesh,
   300 frames: |Δ mean seam alignment| < 0.5 mm, median vertex distance < 5 mm, static frame within ±15 %.
3. **Garment set parity**: 50 GCD garments (mixed upper/lower/full) at 10 mm, both backends, compare static frame,
   seam alignment, penetration counts and 3D Chamfer between final drapes; investigate any garment whose verdict
   (static yes/no, seams closed yes/no) differs.
4. **Determinism**: Warp run twice with the same seed → verdicts identical, positions within 1 mm.

## 7. Performance targets and robustness run

- ≤ 60 s per garment (≈ 30k triangles, 10 mm mesh) on one RTX-class GPU with the Warp backend, including meshing
  and placement; GCD reports 30 s/drape on an RTX 3090 for its Warp fork. Measure per stage (`extra.timings` in
  the report) and kernel time with `wp.ScopedTimer`.
- The numpy backend is the correctness reference, not a production path (≈ 60 ms/frame at 700 vertices; it scales
  roughly linearly).
- **500-garment robustness run**: stratified GCD sample (upper / lower / full-body, neutral and random bodies,
  split by design and body id). Record per garment: parse/mesh/placement failures, static within 2400 frames,
  seam alignment (closed if every stitch mean ≤ 2 mm), `body_vertices_beyond_margin`, `self_intersecting_edges`,
  runtime. Report success rate with the GCD definition (static ∧ collision filter) next to ours (static ∧ seams
  closed ∧ no deep penetration), failure taxonomy (sliding, interpenetration, unsewn seams, explosions), and
  runtime distribution. Target: ≥ GCD's ≈ 72 % on the same sample.

## 8. Comparison plan against Sim A (GarmentCode Warp fork) and Sim B (C-IPC)

Same garments (the 500-run sample plus the golden set), same bodies (GCD body meshes in cm), same 60 fps / 10
substeps / 2400-frame protocol where the simulator allows it.

- **Sim A — GarmentCode/GCD Warp fork** (pygarment `sim` module): run its own pipeline from the GCD spec (box mesh,
  attachment and collision-pull constraints). Compare: success rate under each simulator's own criterion and under
  ours; static frame; body/cloth collision counts (GCD definition: edges intersecting body / garment); 3D Chamfer
  between final drapes; runtime. This is the E4 "simulator" factor for SSR reliability (kappa/PABAK/McNemar on
  per-garment pass/fail).
- **Sim B — C-IPC** (codimensional IPC, intersection-free by construction): export our mesh + seam pairs (sewing
  as stitch/zero-length springs) and body; compare final drapes (Chamfer), penetration (C-IPC guarantees zero:
  any of our self-intersections are errors), seam closure and runtime. Used as the physically conservative
  reference when A and ours disagree.
- Seam-level analysis: for patterns with injected seam errors (`core.synth.inject_seam_error`), measure whether
  each simulator still reports "success" (the motivating claim: SSR absorbs centimetre seam mismatches), and
  correlate per-stitch `seam_alignment_mm` with the T2 seam-length residual.

## 9. Known limitations

- The heuristic placement is coarse for sleeves on bodies whose landmarks are estimated; GCD garments should use
  `metadata` placement with the matching body mesh. On the procedural body a coarse (40 mm) harvested shirt leaves
  some armhole seams open by 10–17 mm.
- Vertex-only body collision: at coarse resolution edges can cut through thin limbs (reported as edge-midpoint
  counts); use ≤ 10–15 mm meshes for production drapes.
- Seams are hinges (no bending across seams), no seam allowance thickness, no anisotropic (warp/weft) stretch, no
  attachment (half-space) constraints yet for lower garments — add GCD's waist half-space constraint if skirts and
  trousers slide on the server bodies.
- Mesh SDF sign needs a single closed body surface.

## 10. Server checklist

1. `pip install warp-lang>=1.7` (CUDA 12 driver) and optionally `triangle`, `trimesh`; run
   `python -m unittest tests.test_pipeline_xpbd -v` — the parity test must run (not skip) and pass. Kernel
   compilation errors, if any, are confined to `xpbd_warp.py` (written against the Warp ≥ 1.7 kernel API but never
   compiled here): check `wp.hash_grid_query`, `array3d` of `vec3`, boolean `or` in kernels.
2. Obtain the GCD body meshes (neutral body + the random body OBJs, cm, y up) and the matching spec JSONs; confirm
   the placement frame alignment (`--placement metadata`, `inside_before` should be small; otherwise find the
   `--offset-mm`).
3. Profile one 30k-triangle garment on the GPU; target ≤ 60 s end to end.
4. Install / build the GarmentCode Warp fork (Sim A) and C-IPC (Sim B); script the exporters for Sec. 8.
5. Validate the PatternGSL schema assumption on released files (Sec. 1).
6. Run the 500-garment robustness run and the 50-garment parity set; archive reports (`*.report.json`).

## 11. Open issue for the pipeline owner (logged 2026-10-30, not changed)
On the server (Python 3.10.6, numpy 2.2.6, warp-lang CPU path) `tests.test_pipeline_xpbd.DrapeTest.
test_garment_hangs_on_shoulders` fails: front-panel strain p95 = 0.1026 against the asserted < 0.1 (passes on the
Windows dev machine). The tolerance was **not** loosened (supervisor priority 4); either the XPBD result is
platform-sensitive near the threshold or the threshold has no margin. Note also: warp-lang >= 1.10 needs a CUDA 13
driver; the server driver is CUDA 12.2, so warp-lang 1.9.1 is installed (1.18 silently ran on CPU).
