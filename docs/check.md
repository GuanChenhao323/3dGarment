# SewCheck (`sewable/check`) — research component R4, verification layers

```python
from sewable.check import CheckConfig, Report, Item, check_pattern
rep = check_pattern(pattern, graph=None, cfg=None, compiled=None, dxf_path=None, sim_results=None, cad_results=None)
rep.spr(); rep.passed("T2"); rep.summary(); rep.to_json(); rep.save("x.report.json")
from sewable.check.audit import reparse_dxf, compare_roundtrip     # independent DXF re-parser
from sewable.check import seam_table, resolve_intent               # census helpers (replace _prototype.sewcheck)
```

Every finding is an `Item {level, check, status, ids, value, threshold, unit, message}` (CONVENTIONS §5),
`status ∈ pass | warn | fail | skip`. A layer whose inputs are missing produces one `skip` item.
`Report.passed(level)` is true when the level was evaluated (at least one non-skip item) and has no `fail`.
`Report.spr()` = `passed("T1") and passed("T2")`: a pattern whose T1/T2 were blocked by a T0 failure is **not**
counted as sewable (CONVENTIONS §8.4 defines SPR as "no T1 or T2 fail"; we additionally require that they ran).

## Layers

| level | module | needs | checks (item `check` names) |
|---|---|---|---|
| T0 | `t0_structure` | pattern (+graph) | `loop`, `too_few_edges`, `open_loop`, `non_finite`, `bad_vertex_ref`, `no_stitches`, `bad_stitch_ref`, `self_stitch`, `duplicate_stitch`, `multi_stitch_edge` (warn), `seam_relation_missing`, `graph_structure`, `relation_without_stitch` (warn). Structural failures (not graph ones) block T1/T2/T2g. |
| T1 | `t1_cut` | pattern | `closure`, `degenerate_edge`, `micro_segment` (warn), `degenerate_ctrl` (warn), `unit_extent`, `tiny_panel`, `orientation_cw`, `self_intersection`, `spike`, `lift_plunge` (warn), `narrow_feature` (warn), `panel_geometry` (pass marker) |
| T2 | `t2_seams` | pattern (+graph) | `seam_length`, `ease_ratio`, `ease_declaration` (warn), `ease_orientation` (warn), `gather_ratio`, `intent_missing` (warn), `dart_leg_length`, `dart_apex`, `mirror_residual`, `corner_discontinuity` (warn) / `corner_continuity`, `orphan_panel` (warn), `seam_unstitched` (warn), `stitched_hem` (warn) |
| T2g | `t2g_grain` | pattern (+graph, +compiled) | `grain_present`, `grain_dir`, `grain_mirror`, `grain_compiled`, `fold_edge`, `fold_undeclared` (warn), `grain_fold_alignment` (warn) |
| T3 | `t3_export` | compiled and/or dxf_path (+cad_results) | `dxf_parse`, `style_text`, `units`, `precision`, `piece_blocks`, `layer_names`, `cut_line`, `cut_geometry`, `cut_spacing` (warn), `unit_extent`, `sew_inside_cut`, `notch_on_boundary`, `notch_depth` (warn), `grain_line`, `piece_text`, `nested_blocks`, `insert_count`; round trip via `compile.read_dxf`: `roundtrip_piece_count`, `roundtrip_sewline`, `roundtrip_cutline`, `roundtrip_notches`, `roundtrip_grain`, `roundtrip_piece_text`; independent audit: `audit_piece_count`, `audit_block`, `audit_sewline`, `audit_notches`, `audit_grain`; external: `cad_import`, `cad_grain`, `cad_notches`, `cad_sewing_length` |
| T4 | `t4_marker` | compiled | `marker_utilisation` (always `pass`, value = utilisation, diagnostic only), `marker_unplaced` (warn) |
| T5 | `t5_sim` | sim_results dict | `static_reached`, `penetrations`, `seam_alignment` |

If `compiled` is given without `dxf_path`, T3 writes a temporary DXF and checks it. With `dxf_path` only, T3 runs the
structural rules and the audit (sew line vs the pattern) but skips the compiled-vs-file round trip.

## Intent rule (T2)

Intent comes from the **declared** seam relation of the ConstraintGraph covering the stitch:

| declared | measured | pass | warn | fail |
|---|---|---|---|---|
| `seam_equal` | ΔL = \|L_a − L_b\| | ≤ 1 mm | ≤ 3 mm | > 3 mm |
| `ease(r_max)`, `a` = long side | excess = L_a − (1+bound) L_b, deficit = L_b − L_a; bound = declared `r_max` (`ease_policy=declared`), or 3 % / 8 % | max(excess, deficit) ≤ 1 mm | ratio ≤ 8 % and deficit ≤ 3 mm | otherwise |
| `gather(r)`, `a` = gathered side | \|L_a / L_b − r\| | ≤ 0.02 | ≤ 0.05 | > 0.05 |

Without a graph the fallback is `stitch.type` (`plain` → seam_equal, `ease` → `r_max` from `stitch.meta` or 3 %,
`gather` → `r` from `stitch.meta['ratio']`, else only "ratio ≥ 1.10" is checked and the item is a warn); a
report-level `intent_missing` warn says so. A stitch of type `unknown` (or a stitch without relation in a given
graph) is scored as `seam_equal` and counted in `intent_missing`. **The measured ratio is never used to pick the
intent**: a 1.5× gathered skirt declared `seam_equal` fails with ΔL = 175 mm (test `test_gather_passes_only_when_declared`).
If a declared long side is actually the shorter one, T2 emits `ease_orientation` (warn) and evaluates the magnitude
with the sides swapped (see CORE_CHANGE_REQUESTS C-2).

## Grain rule (T2g)

Grain is judged against the **declaration**, never against the panel's bounding box or longest edge.
`grain_policy`: `strict` (missing grain = fail, use for generated patterns that must declare grain), `lenient`
(default, warn; the compiler then writes +y with provenance `configured`), `off`. Under `mirror(a, b, axis)` the
expected grain of `b` is `R · reflect(grain_a, axis)`, where `R` is the rigid rotation found by the mirror
Procrustes fit (so panels drawn in different frames are handled); tolerance 1°. T2g is not part of SPR.

## Thresholds and sources

| threshold | default | source / status |
|---|---|---|
| closure | 0.1 mm | CONVENTIONS §4 (project decision) |
| cutter point spacing | 3 mm | Gerber cutter guidance quoted in CONVENTIONS §4; verify on the sponsor's cutter |
| spike / lift-and-plunge | < 20° fail, ≤ 45° warn | CONVENTIONS §4; uncalibrated, E5 expert pack |
| plain seam ΔL | 1 mm pass, 3 mm warn | CONVENTIONS §4; 3 mm is the practitioner tolerance used for CLO "Check Sewing Length" in our protocol — confirm the CLO default in the campaign |
| ease | 3 % strict, 8 % loose | CONVENTIONS §4 (industry woven sleeve cap vs textbook upper range); `core.EASE_STRICT` |
| gather | ≥ 10 %; \|r − r_declared\| ≤ 0.02 / 0.05 | `core.GATHER_MIN`; the ratio tolerances are ours, uncalibrated |
| dart legs | 1 / 3 mm | same as plain seams |
| mirror residual | 1 / 3 mm | same as plain seams (solver guarantees 0.1 mm) |
| grain angle | 1° | project decision; the landscape notes report a 3° grain rotation as an importer failure |
| round trip | 0.5 mm | CONVENTIONS §4 |
| notch on boundary | 0.1 mm (fail > 0.5 mm) | project decision |
| fabric width (T4) | 1500 mm | typical woven roll; diagnostic only |
| T5 seam alignment | 3 / 10 mm; penetrations 0 warn, > 50 or > 1 % fail | placeholders until E4 (SSR reliability study) |

All thresholds live in `CheckConfig` / `configs/check_default.yaml`; E4 and E5 threshold sweeps change them there,
never in code.

## Independent audit (`check.audit`)

`reparse_dxf` is a second DXF parser sharing no code with `sewable.compile.dxf` (it tokenises into records first
and interprets them afterwards; a test asserts it does not import `compile`). `compare_roundtrip` compares
what it reads against the **original pattern curves** (sew line Hausdorff within 0.5 mm of `Panel.outline(0.02)`),
the compiled notch count/positions (and that every notch lies on the read-back cut line), the piece count
(panels minus merged mirror halves) and the presence of a grain line. A writer/reader pair with a shared bug
(e.g. both swapping layers 1 and 14) passes `roundtrip_*` but fails `audit_sewline`.

## What must be validated outside this repository

The checks above establish that our files follow the D6673 structure as we read it. They do not establish that
commercial CAD imports them correctly. The **CAD import campaign** (server / CLO3D workstation) feeds `cad_results`:

1. **Sample.** Stratified by garment family, panel count, presence of darts / gathers / curved hems / on-fold
   pieces and by T1/T2 outcome; ≥ 30 patterns, including the deliberately broken DXFs from `tests` (missing layer-1
   boundary) as negative controls. Record `COMPILE_VERSION`.
2. **CLO3D.** Import as ASTM and as AAMA (the type is chosen manually). Record: pieces imported, notches visible and
   on the outline, grain line direction (compare to the declared one), allowance recognised (since 2026.1 it becomes
   a locked Custom Seam Allowance), sew line vs cut line not swapped (the "Swap Cutting Line and Sewing Line"
   option must stay off). Then sew the seams by notch pairs and run **"Check Sewing Length"**: every seam our T2
   passes must be within its tolerance there, every seam we fail must be flagged. Disagreements are the headline
   result of the campaign.
3. **Style3D Studio, VStitcher, AccuMark/Modaris (if available).** Same protocol; VStitcher is reported to drop
   notches and grain lines from some AAMA exports — record it, do not tune the exporter to one tool silently.
4. Enter each outcome as `cad_results[tool] = {"imported", "n_pieces", "n_notches", "grain_ok", "notches_ok",
   "sewing_length_ok", "message"}`.

## Known importer pitfalls (from `docs/paper_notes/_landscape_manufacturing.md` §A)

- ASTM vs AAMA must be chosen manually in CLO; the wrong choice silently changes layer semantics.
- Units header ignored by some importers (×25.4 errors); T1/T3 `unit_extent` catches pieces outside 20–5000 mm (D-018).
- Notch encoding has three legal forms (layer-8 line, cut-out in the layer-1 boundary, typed POINT on 4/80–83); we
  write POINTs on layer 4 (or 80–83), which some importers drop.
- Grain line lost in generic DXF or rotated; Y-flip and origin mismatch; open corners, duplicate vertices, micro
  segments and self-intersections stall cutter heads (T1 / T3 `cut_geometry`, `cut_spacing`).
- Piece names over 20 characters are truncated by Gerber (`piece_text` warns).
- "DXF extension without AAMA block structure": one BLOCK per piece and one INSERT per block are checked.
