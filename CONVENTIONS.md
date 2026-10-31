# CONVENTIONS.md — the interface contract between work packages (frozen)

Every module, every person and every data conversion follows these rules. Bugs that violate them are the
whole source of integration pain. Change requests go to `docs/CORE_CHANGE_REQUESTS.md`, never silently
into `sewable/core`.

## 1. Units and frames
- The internal unit is **mm**. GarmentCode / GarmentCodeData JSON is in cm (`properties.units_in_meter == 100`), multiply by 10 on load. PatternGSL normalised coordinates are de-normalised on load. ASTM export writes `Units: METRIC`, mm with two decimals.
- Loaders assert panel extents: bounding box between 20 mm and 5000 mm per panel (D-018, CR-002: a real SkirtLevels tier is 3.2 m wide), and a garment median panel extent between 40 mm and 3000 mm, otherwise `UnitError`. The garment bound is a sanity bound for gross corruption, not a unit detector: real garment medians span 74–1716 mm, so a x10 garment can land inside it (D-019).
- Unit mistakes are detected per batch (one input directory, i.e. one `units_in_meter` source): the median over garments of the per-garment median extent must lie in 200–1000 mm, otherwise the harvest and E0 reject the whole directory with `UnitError` (x10 lands at ≥ 2000 mm, /10 at ≤ 100 mm, x25.4 at ≥ 5000 mm). Garments outside the old 100–1500 mm band are kept and flagged `extent_tail` (D-019).
- 2D panel frame: x right, y up, panels drawn upright, +y is the grain direction unless a `grain` constraint says otherwise.
- 3D placement (`translation`, `rotation` as extrinsic XYZ Euler degrees, pygarment convention) is kept verbatim in `Panel.placement`, takes no part in 2D checks, and is written to DXF layer 15 as annotation text for round trips.

## 2. Loops and edges
- A panel outline is a **directed closed loop**. Edge `i` runs from `vertices[endpoints[i][0]]` to `vertices[endpoints[i][1]]` and the end of edge `i` is the start of edge `i+1`.
- Normalised orientation is **CCW** (signed area > 0). A CW loop is reversed on load (`Panel.meta['reversed'] = True`) and stitch references are remapped.
- Edge types: `line | quadratic | cubic | arc`. Control points are stored **absolute** in mm. GarmentCode relative control coordinates (`control = S + cx (E - S) + cy rot90(E - S)`) are converted on load.
- Arcs store `radius` (mm), `large_arc`, `center_side` (`right` means the centre is to the right of travel).
- Seam allowance is added to the **right of travel**, which is the outside of a CCW loop.

## 3. Stitches
- `Stitch(a=(panel, edge), b=(panel, edge), flip, type, intent_source, flip_source, meta)`.
- `flip=False` pairs a.start with b.start, `flip=True` pairs a.start with b.end. GarmentCode JSON has no flip field, so flip is derived from 3D placement when available and defaults to `True` otherwise (`flip_source='default'`).
- Each edge takes part in at most one stitch (GarmentCode assumption). Multi-stitch edges are represented by several stitches and flagged by T0.
- **Stitch type is intent, not measurement.** Never infer `type` from a measured length ratio and then use it to exempt a seam from T2. Ground-truth intent comes from the harvested constraint graph, generated intent from the model's declaration. When neither exists the type is `unknown` and T2 evaluates the seam as plain and flags `intent_missing`.

## 4. Tolerances (SewCheck defaults, all configurable, sources in docs/)
- Closure: coincident vertices within 0.1 mm.
- Vertex spacing on exported polylines: at least 3 mm (Gerber cutter).
- Spikes: interior angle below 20° fails, at most 45° is a lift-and-plunge warning.
- Seam length (D-024, D-025): every declared seam relation is graded by its residual on the seam line in mm (the length both sides have once the declared relation is applied), plain |La − Lb|, ease max(0, La / (1 + r_max) − Lb, Lb − La), gather |La / r − Lb| (`sewable.check.seamline`): at most 1 mm pass, at most 3 mm warn, above 3 mm fail (census and SewCheck T2; `gather_policy: ratio` keeps the old gather grading for comparison). Ratios are reported, not graded. A declared ease bound above 8 % (`ease_loose_ratio`) is a T2 declaration warning; a gather ratio below 1.10 (`GATHER_MIN`) is a schema error on the declaration.
- Model output (D-026): a constrained prediction with a stitch lacking a seam relation, or an edge in two seam relations, is a schema rejection in every sewability, census and SewCheck figure (`sewable.eval.sewability.schema_rejection`). It stays in the denominator, is never graded as plain, and the rejection rate is reported beside the graded rate; constraint P/R counts the missing relations as misses. A gather written with r < 1 + GATHER_MIN is dropped by the decoder and its bare stitch is counted under its own rejection reason `gather_below_floor` (D-027). Gather r is always the model's declared value, never read from the geometry; reports give gather type recall beside full recall and the r error as seam-line mm.
- Curve flattening: 0.1 mm chord error first, then decimation to at least 3 mm spacing. `Curve Tolerance` in the DXF header is 0.1.
- Round trip: DXF read back versus pre-export geometry within 0.5 mm.
- Solver convergence: every hard residual below `RESIDUAL_TOL_MM = 0.1` mm.

## 5. Report format (SewCheck)
```json
{"level": "T2", "check": "seam_length", "status": "fail", "ids": {"stitch": 7, "panels": ["front", "sleeve_r"], "edges": [3, 0]},
 "value": 4.6, "threshold": 3.0, "unit": "mm", "message": "..."}
```
`status` is one of `pass | warn | fail | skip`. Levels are T0–T5 (T2g is reported as level `T2g`). Aggregates are `Report.passed(level)` and `Report.spr()` which is true when T1 and T2 have no `fail`.

## 6. Split hygiene
- Every sample (golden set, CLO sample, CAD campaign, expert pack, training and evaluation sets) is split by GarmentCodeData design id **and** body id. A test design never enters training in any view or variant.
- In the GarmentCodeData main split (D-016), validation and test use the neutral body (`default_body`) only; random-body garments enter training only, apart from the two small body-held-out probes (random-body garments of held-out bodies: `body_heldout_unseen_design` for validation/test designs, `body_heldout_seen_design` for training designs, report only, D-023), and random-body garments of validation/test designs are dropped, never moved to training. Designs absent from the official split file go to training only, default and random body alike (`split_source: unlisted_design`, D-021).

## 7. Versions
- `solver.SOLVER_VERSION`, `harvest.HARVEST_VERSION`, `compile.COMPILE_VERSION` increase with any behavioural change and are written into every output file header. The idempotence test `solve(solve(x)) == solve(x)` must pass.

## 8. Constraint graph (new in v2)
### 8.1 Vocabulary (exactly ten types, `sewable.core.constraints.ALL_TYPES`)
| type | args | enforced by |
|---|---|---|
| `seam_equal` | `a`, `b` (edge refs) | solver, hard |
| `ease` | `a`, `b`, `r_max` (long side declared as `a`; `seam_relations_from_stitches` orients by measured length, the TYPE stays the declared one) | solver, inequality `len(a) <= (1 + r_max) len(b)` and `len(a) >= len(b)` |
| `gather` | `a`, `b`, `r >= 1.10` (gathered side is `a`) | solver, hard `len(a) = r len(b)` |
| `mirror` | `panel_a`, `panel_b`, `axis = {point, dir}` in panel_a's frame, optional `vertex_map` (panel_b vertex index for each panel_a vertex; default correspondence is `sewable.gen.schema.mirror_panel`: b-edge j ↔ a-edge n-1-j) | solver, linear (panel_b's variables are eliminated) |
| `dart` | `leg1`, `leg2` (edge refs), `apex` (vertex ref) | solver, hard equal length, shared apex |
| `dimension` | `quantity` (name in `graph.quantities`), `value` (mm), optional `expr` (dotted body/design expression such as `10 * ((body.waist / 4) + design.hem.ease)`, re-evaluated by body edits), `soft` flag on the constraint; quantity kinds `edge_length`, `vertex_distance`, `seam_length`, `panel_width`/`panel_height` (whole panel, or `[panel, i, j]` between two vertices) | solver, soft or hard |
| `tangent` | `panel`, `vertex` | solver, hard common tangent of the two incident curves |
| `notch_pair` | `a`, `s`, `b`, `t` (arc-length fractions) | compiler, derived |
| `grain` | `panel`, `dir` (unit vector in panel frame) | SewCheck, annotation |
| `fold` | `panel`, `edge` | SewCheck, annotation |

### 8.2 Provenance
Every constraint and every derived field carries `provenance` in `predicted | harvested | derived | configured | unknown`. A field filled at export time (`derived`, `configured`) is never counted as a correct prediction. Missing information is reported as `unknown`, never silently defaulted.

### 8.3 Structural rules (`ConstraintGraph.validate_against(pattern)`)
- Every referenced panel, edge and vertex exists.
- Every stitch carries exactly one seam relation (`seam_equal | ease | gather`). A stitch without one is rejected at the schema level.
- No edge takes part in two seam relations.
- Sewing intent is the declared relation type, never a measured ratio (rule 3).

### 8.4 Definitions
- **Sewable**: every declared seam, dart and symmetry relation of the pattern holds within 0.1 mm.
- **Assemblable**: sewable and the declared sewing precedences are acyclic (pilot only, one garment family).
- **SPR** (sewability pass rate): fraction of patterns with no T1 or T2 `fail`.

## 9. Identifiers and files
- Constraint ids: harvested `h:<n>`, predicted `p:<n>`, derived `d:<n>`, configured `k:<n>`.
- Pattern files: `*.pattern.json` (format `gslm-lite`), constraint graphs `*.constraints.json` (format `constraint-graph`), SewCheck reports `*.report.json`, DXF `*.dxf`.
- Dataset shards: JSONL, one garment per line `{"id", "design_id", "body_id", "pattern", "constraints", "split"}`.
