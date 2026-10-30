# Core change requests

Requests against the frozen `sewable/core` package. Each one names the workaround in use, so nothing is blocked.

## From agent H (harvest), 2026-10-30

1. **Expose the CW->CCW edge remap from `load_garmentcode`.** The loader computes
   `remaps[pname] = panel.reverse()` but discards it. Request: store it as `panel.meta['edge_remap']`
   (spec index -> final index), or return it. *Workaround:* `harvest.hooks.spec_to_final_edge_maps` recomputes it
   with `panel.copy().reverse()` for panels with `meta['reversed']` (the map depends only on the edge count).

2. **`seam_relations_from_stitches` should put the gathered side first.** For `type == 'gather'` it uses
   `a = stitch.a`, but `gather` requires `a` = gathered (longer) side. Request: honour `stitch.meta['gathered_side']`
   when present, else document that callers must orient. *Workaround:* `harvest.reinstantiate.fallback_graph`
   swaps `a`/`b` after the call.

3. **Document `expr` as an optional `dimension` arg.** CONVENTIONS §8.1 says `value` *or* `expr`, but
   `Constraint.validate` requires `value`. Harvest always writes both (`value` in mm, `expr` as a mm-expression over
   `body.<name>` / `design.<a>.<b>`). Request: list `expr` as optional in the docstring / §8.1 so consumers expect it.

4. **`ConstraintGraph.validate_against` could check the dart apex.** Currently it only checks that the apex
   vertex exists. Request: also require that the apex is the shared endpoint of `leg1` and `leg2`.
   *Workaround:* `harvest.consistency` reports it as an `inf` residual.

5. **Optional vertex correspondence on `mirror`.** The solver eliminates `panel_b` through `panel_a`, which needs
   a vertex map. Request: allow `args['vertex_map']` (b-index -> a-index) as an optional field. Harvest can fill it
   from program order once agreed. *Workaround:* none needed for harvest, because consistency uses nearest
   neighbours.

## From agent C (check / compile), 2026-10-30

C-1. **`synth.bodice_with_sleeves()` is not sewable with its default parameters.** `_quad_with_length` falls back
   to a straight line when the requested length is shorter than the chord. With the defaults the sleeve cap chord
   (259.9 mm) is longer than the armhole (208.6 mm), so both armhole stitches differ by 51 mm and the "clean"
   fixture fails T2. Request: derive the sleeve width / cap height from the armhole length (or assert that every
   stitched pair has the declared ratio after construction). *Workaround:* tests use
   `body_w=150, shoulder_x=130, neck_x=60` (`tests/fixtures_check_compile.py`), for which all seams match.

C-2. **`seam_relations_from_stitches` should put the long side first for `ease`** (same issue as H-2 for
   `gather`). In `bodice_with_sleeves(ease>0)` the eased sleeve cap is `stitch.b`, so the derived `ease` relation
   declares the short side as `a`. *Workaround:* T2 reports `ease_orientation` (warn) and evaluates the magnitude
   with the sides swapped; the test fixture orients ease/gather relations itself.

C-3. **`synth.inject_spike` with its default push (60 mm) does not produce a spike** (< 20 deg) on any vertex of the
   synthetic garments; the smallest angle reached is ~77 deg. Request: document a push that does (300 mm on
   `front` vertex 3 gives 10.3 deg), or make the injector target an angle. *Workaround:* tests pass `push_mm=300`.

C-4. **Fine edge roles.** The allowance profile is keyed by fine roles (neckline, armhole, shoulder, side, hem, ...)
   but `Panel.roles` only has the coarse set (seam/hem/opening/fold/dart_leg/unknown), so shoulder and side seams
   get 10 mm instead of 13 mm. Request: a documented `Panel.meta['edge_roles']` (list, one fine role per edge) plus
   `meta['edge_roles_provenance']`, filled by harvest from pygarment interface names. *Workaround:* the compiler
   already reads `meta['edge_roles']` and `CompileProfile.role_overrides` when present.

## From agent S (solver), 2026-10-30

1. **`synth.bodice_with_sleeves` is not sewable as built.** `_quad_with_length` returns a straight edge whose
   length is the chord when the requested length is below the chord. With the defaults the sleeve-cap halves have
   chord ≈ 260 mm against armholes of ≈ 208 mm, so the armhole seams are off by ≈ 51 mm (and the eased variant's
   ratio is ≈ 1.25, outside every ease bound). Request: size the cap from the armhole lengths (e.g. choose the cap
   height / sleeve width so that the chord is below the target, or raise when the target is unreachable).
   *Workaround:* `sewable.solver.fixtures` pre-solves the raw fixture once against its full graph and tests start
   from that. **Resolved by the integrator (2026-10-30)**; the pre-solve is now a no-op and kept as a guard.

2. **`ConstraintGraph.to_json()` / `Constraint.to_json()` return `meta` by reference**, so
   `ConstraintGraph.from_json(g.to_json())` is not a deep copy: editing `meta` of the "copy" edits the original.
   Request: deep-copy `meta` in `to_json` (or add `ConstraintGraph.copy()`). *Workaround:* the solver copies through
   `json.loads(json.dumps(g.to_json()))`. **Resolved by the integrator (2026-10-30)**; the JSON copy is harmless and kept.

3. **Re harvest request 5 (`mirror.args['vertex_map']`):** supported by the solver now (optional, b vertex index ->
   a vertex index, JSON string keys accepted); without it the correspondence is found by geometry. Please list it
   as an optional `mirror` arg in CONVENTIONS §8.1 together with `expr` for `dimension`.

4. **`Quantity` refs for `panel_width` / `panel_height` are not specified.** The solver accepts `[panel]` (vertex
   extent, argmax/argmin, curve bulges ignored) and `[panel, i, j]` (`|X_j - X_i|` along the axis, smooth).
   Request: document both forms in the `Quantity` docstring.

## From agent G (gen), 2026-10-30

1. **Same as C-1 / S-1 (`bodice_with_sleeves` sleeve cap longer than the armhole).** *Workaround in gen:*
   `sewable.gen.synth_data._consistent_sleeve` rebuilds the sleeve with the same vertex/edge indexing, cap halves
   exactly `armhole × (1 + ease)` long and a horizontal common tangent at the cap top (so `tangent(sleeve, 3)` holds);
   all synthetic gen graphs have solver residuals < 0.1 mm.

2. **Mirror correspondence convention (re H-5 / S-3).** `sewable.gen.schema.mirror_panel` defines the canonical
   mirror image of a closed CCW loop: reflect, then reverse, so b-edge `j` ↔ a-edge `n-1-j` and b-vertex `j` = reflected
   end of a-edge `n-1-j` (arcs keep radius, large_arc and centre side). When the decoder rebuilds a panel in compact
   mirror mode it writes the exact `args['vertex_map']` (b -> a) that the solver now accepts. Request: list
   `vertex_map` as an optional `mirror` arg in CONVENTIONS §8.1.

## From agent E (eval), 2026-10-30

1. **`synth.bodice_with_sleeves()` with default arguments is not sewable.** The sleeve-cap half chord (259.9 mm)
   exceeds the armhole length (208.6 mm), so `_quad_with_length` falls back to a straight line and both cap seams
   mismatch by 51.3 mm. Request: default `body_w`/`shoulder_x`/`neck_x` such that the cap chord is shorter than the
   armhole (e.g. `body_w=150, shoulder_x=100, neck_x=40`, verified 0.000 mm on all five seams), or make
   `_quad_with_length` raise when `target_len < chord`. *Workaround:* `sewable.eval.fixtures.clean_bodice` clips
   `body_w` to [150, 170] mm with `shoulder_x = body_w - 50`.
2. **Document that `inject_seam_error` affects two seams.** It moves the end vertex of the stitched edge, which is
   shared with the next edge (e.g. side seam and armhole), so two seam relations break. Request: say so in the
   docstring, or add an option that moves an interior point / inserts a vertex so exactly one seam changes.
   *Workaround:* eval tests expect 2/5 broken seams on the bodice.

## From agent P (pipeline), 2026-10-30

1. **Arc-length parametrisation on `Edge`.** Seam vertex correspondence needs points at equal arc-length
   fractions on both sides of a stitch. Request: `Edge.point_at_length_fraction(fr: np.ndarray) -> (N,2)` (exact
   for lines and arcs, quadrature + inversion for Béziers; `Arc.point` is also scalar-only today). *Workaround:*
   `pipeline.mesh.points_at_fractions` inverts a dense (0.25 mm) chord-length table.

2. **Keep the CCW flip toggle consistent across loaders.** `load_garmentcode` marks `meta['reversed_one_side']`
   but leaves `flip=True` (default) when one side of a stitch is reversed and no placement exists;
   `Pattern.from_json` does not normalise orientation at all. Request: one shared `normalise_orientation(pattern)`
   in core that reverses CW loops, remaps stitch edge indices and toggles `flip` when exactly one side was reversed
   (unless `flip_source == 'placement'`). *Workaround:* `pipeline.parse.normalise` does this for every format.

3. **Public Euler helper.** `pipeline.place` uses the private `core.pattern._euler_xyz_matrix` to place full
   panels (vectorised). Request: export it (e.g. `core.placement_matrix(rotation_deg)`). *Workaround:* private import.


## Integrator resolutions (2026-10-30)
- `core.synth.bodice_with_sleeves` is now sewable by construction for any parameters (sleeve width and cap height derived from the armhole; all five seams 0.0 mm). Tests that pre-solved it keep working.
- `core.synth.inject_spike` default push raised to 300 mm so the default produces a < 20° spike.
- `seam_relations_from_stitches` orients `ease` and `gather` relations long-side-first by measured length (orientation only; the relation type is the declared stitch type).
- `ConstraintGraph.to_json` / `Constraint.to_json` deep-copy `meta`.
- `vertex_map` on `mirror` and `expr` on `dimension` are documented in CONVENTIONS §8.1 and in `core/constraints.py`.
- The CW→CCW edge remap is available as the return value of `Panel.reverse()`; a public helper is deferred (harvest resolves edges late by identity).
- Arc-length parametrisation on `Edge`, a shared normaliser and a public Euler helper (agent P) are deferred to the server phase; `pipeline.parse.normalise` and `core.pattern.panel_point_3d` cover current needs.
- `sewable/_prototype` removed; `sewable/cli.py` wires check / solve / export / pipeline / text / selftest.

## CR-001 (server verification, 2026-10-30): `load_garmentcode` circle arcs — APPLIED
Opus executor prompt §1 asks to replace the `_arc_from_gc` heuristic with the convention of the installed pygarment.
Checked against pygarment 2.0.2 (GarmentCode d449629, the generator of GCD v2), `garmentcode/edge.py`
`CircleEdge.assembly` / `as_radius_flag` and `edge_factory.CircleEdgeFactory.from_points_radius`:
- the radius is written **absolute in file units** (`_rel_radius() * _straight_len()`); the heuristic read radii
  >= 0.5 and <= 10 cm as chord-relative (44/1135 arcs in 200 garments, up to 4.68 m length error on skirt hems);
- `right = control_y < 0` means the arc **bulges** to the right of travel, so for a minor arc the centre is on the
  left. The loader used `right` as the centre side, mirroring every minor arc about its chord (same length, so seam
  checks could not see it; midpoints up to 1.7 m off).
Fix in `sewable/core/pattern.py::_arc_from_gc` (deterministic, no heuristic) and in the GCD test-fixture writer
(`eval.fixtures._arc_gc`). `scripts/verify_loader.py` compares length **and** midpoint of every edge with
pygarment's own edge objects: after the fix, max |ΔL| 0.002 mm on 1,135 arcs (quadrature), < 1e-7 mm on 13,417
lines/Béziers, 200 GCD v2 garments. Other formats' arc readers (AIpparel tokens, SewingLDM, PatternGSL in
`eval/baselines.py`, `pipeline/parse.py`) keep their own documented assumptions and still need checking against
released code. Rotation order was also checked: `_euler_xyz_matrix` = Rz·Ry·Rx matches
`pygarment.pattern.rotation.euler_xyz_to_R`, which `meshgen/boxmeshgen.py` uses to place panels for simulation
(the docstring's mention of scipy `'XYZ'` is inaccurate: pygarment's `Panel` serialises with scipy intrinsic `'XYZ'`
= Rx·Ry·Rz, so panels with two or more non-zero angles are ambiguous; counted in `docs/data_audit.md`).

## CR-002 (D-018, 2026-10-30): extent bounds — APPLIED
Pilot UnitError on `rand_BC8PYBM7KO`: `skirt_front_4`, the heavily gathered bottom tier of a SkirtLevels skirt, is
3,164 mm wide, so the per-panel upper bound of 3,000 mm rejected a valid garment. Raising the bound alone would
weaken the unit check, and the per-panel bound never caught ×10 on small panels anyway (a 300 mm panel at ×10 is
3,000 mm and passed).
Fix in `sewable/core/pattern.py` (module constants, configurable):
- per panel, extent = max bbox side in `[MIN_EXTENT_MM, MAX_EXTENT_MM]` = [20, 5000] mm (was [20, 3000]);
- per garment, new `check_median_extent(panels, context)`: median panel extent in
  `[MIN_MEDIAN_EXTENT_MM, MAX_MEDIAN_EXTENT_MM]` = [100, 1500] mm, else `UnitError` naming the median and the bounds;
  called in `load_garmentcode` after scaling (message carries `units_in_meter`).
`pipeline/parse.normalise` uses the same constants (read from `core.pattern` at call time, not duplicated) and the
same median check, so every D1 format gets it. Not changed: `sewable/check` (`CheckConfig.max_extent_mm` 3000,
T1/T3 `unit_extent`) and `sewable/eval/baselines.py` (own `MAX_EXTENT_MM` 3000) keep their bounds; aligning them is
up to their owners.
Tests: `tests/test_unit_bounds.py` — a bodice plus a 3,200 mm tier loads (core and pipeline); ×10 and ×25.4 via wrong
`units_in_meter` on a `eval.fixtures.to_gcd_spec` bodice raise in `load_garmentcode` and `load_any`; ×10 raises
specifically through the median check (~4,200 mm panels pass per panel); scaled gslm-lite vertices (×10, ×25.4,
×0.1) and mislabelled PatternGSL units (×10, ×25.4) raise in `normalise`. Existing unit tests unchanged and green.

### CR-002 amendment (D-019, 2026-10-30) — APPLIED, no interface change
The garment-median bound rejected 39 real garments of GCD batches 0–2 (medians 74–100 mm and 1,528–1,716 mm), so
`MIN_MEDIAN_EXTENT_MM` / `MAX_MEDIAN_EXTENT_MM` become 40 / 3000 mm and are documented as a sanity bound, not a unit
detector. New helpers in `sewable/core/pattern.py`: `median_extent(panels)`, `is_extent_tail(median)` (outside the old
100–1500 mm band), `batch_median_extent(medians)` and `check_batch_median_extent(medians, context)` (median of garment
medians per input directory in `BATCH_MEDIAN_MIN_MM`–`BATCH_MEDIAN_MAX_MM` = 200–1000 mm, else `UnitError`). The
harvest records `median_extent_mm` / `extent_tail` per garment, writes `batch_unit_check` and `extent_tail` into
`harvest_summary.json` and raises `UnitError` after writing the summary when a batch fails; `run_e0_spike` applies the
same check to its harvest and ground-truth sources (`batch_unit_check.json`). Tests: `tests/test_unit_bounds.py`
(×10 and ×25.4 directories whose garments all pass the per-garment bounds are rejected at batch level).
