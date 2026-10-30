# Compiler (`sewable/compile`) — production geometry and ASTM D6673 DXF

```python
from sewable.compile import COMPILE_VERSION, CompileProfile, CompiledPattern, compile_pattern, write_dxf, read_dxf, roundtrip
cp = compile_pattern(pattern, graph, CompileProfile.from_yaml("configs/compile_default.yaml"))
write_dxf(cp, "x.dxf"); d = read_dxf("x.dxf"); items = roundtrip(pattern, graph, "x.dxf", tol_mm=0.5)
from sewable.compile.nesting import nest_strip      # marker utilisation diagnostic
python scripts/export_dxf.py x.pattern.json [--constraints x.constraints.json] [--profile ...] [--nest]
```

`compile_pattern` never mutates its inputs. It returns `CompiledPattern(pieces, graph, profile, style, version,
merged, warnings, meta)`; `graph` is a copy of the input graph plus the derived `notch_pair` constraints
(ids `d:<n>`, provenance `derived`, `meta = {relation, stitch, index, relation_type}`). Without a graph the seam
relations are derived from the stitch list (`seam_relations_from_stitches`, provenance `derived`); a gather stitch
without `meta['ratio']` is rejected (missing-information policy). `COMPILE_VERSION` (currently 1.0.0) is written as
a DXF 999 comment and as layer-15 annotation text in every block.

## Per piece (`CompiledPiece`, keyed by panel name; every field is a `Field(value, provenance, source)`)

| field | how | provenance |
|---|---|---|
| `sewline` (N,2) | each edge flattened at 0.1 mm chord error (Douglas–Peucker), then decimated to ≥ 3 mm spacing; edge boundaries kept as turn points (`sew_edge_start`) | derived |
| `allowance[i]` | `Panel.sa_mm[i]` if set (and `use_pattern_sa`), else `profile.allowance_mm[role]`; 0 on `fold` edges and on the axis edge of a merged mirror | configured / constraint's |
| `roles[i]` | `profile.role_overrides["panel:edge"]` > `panel.meta['edge_roles'][i]` > `panel.roles[i]` | configured / harvested / unknown |
| `cutline` (M,2) | offset of each sew segment to the right of travel (outside of the CCW loop); joins inside an edge by mitre; corners by rule per role pair; self-intersection loops, touching contacts and collinear overlaps removed (largest-area part kept); untagged points decimated to ≥ 3 mm; `cut_tags` 1 = turn, 2 = curve point | derived (widths configured) |
| `notches` | see below; `Notch(xy on cut line, sew_xy, kind, depth, width, angle, layer, edge, frac, pair_id, relation)`; `as_tuple()` = `(xy, kind, depth, width, angle)` | derived |
| `grain` (2,2) | `grain` constraint direction, else `profile.default_grain_dir` (+y); line through the centroid, central 60 % of the chord inside the piece | constraint's / configured |
| `fold` (2,2) | edge of a `fold` constraint, or the axis edge of a merged mirror; written to layer 6 | constraint's / derived |
| `drills` | dart apex set back `drill_setback_mm` (10) towards the dart mouth, or into the piece for cut-out darts; layer 13 | derived |
| `text` | Piece Name (sanitised, ≤ 20 chars, unique), Quantity 1, Rotation (180 two-way / 0 one-way), Flip N, Tilt 0, Fold Y/N, Material | derived / configured |

### Allowance by role (mm, `CompileProfile.allowance_mm`)

neckline / opening / facing 6 · seam / armhole / waist / princess / dart_leg / unknown 10 · shoulder / side / inseam /
center_back 13 · hem 30 (validated inside `hem_range_mm` = 25–40) · fold 0. These are industry defaults, not ground
truth; the coarse core roles map onto the same table, so until harvest fills fine roles (CORE_CHANGE_REQUESTS C-4)
side and shoulder seams get 10 mm.

### Corner rules (`corner_rules`, key `"roleA|roleB"` sorted or `"role|*"`)

| rule | geometry | default use |
|---|---|---|
| `mitre` | intersection of the two offset lines; at a convex corner whose tip is further than `miter_limit` (2.4, Seamly2D ByLength) × max(width) from the sew corner the mitre is clipped perpendicular to the bisector | default |
| `intersect` | intersection, capped at `intersect_cap` (10) × width | any corner touching a `fold` edge (the cut continues along the fold) |
| `mirror_fold` | the other edge's allowance line is reflected about the hem fold line (the hem sew line, last/first hem chord) between the fold line and the hem cut line, so the turned-up hem matches the garment (Seamly2D "symmetry" corner) | any corner touching a `hem` edge |
| `square` | bevel: the two offset segment ends joined directly | opt-in |

### Notches

For every seam relation (`seam_equal | ease | gather`) that corresponds to a stitch: positions are computed on the
**shorter** side (the reference) with `notch_positions(L)`: first notch at `min(250 mm, 0.4 L)`, the rest evenly
spaced so that no gap after the first exceeds 600 mm, never symmetric about the seam midpoint (within 15 mm; the
first position is shifted otherwise), none on seams < 60 mm. The partner position is the **same arc length** from
the matched start for `seam_equal` and the **same fraction** for `ease`/`gather`; `flip=True` measures the partner
from its end. Positions are evaluated on the true curves (arc-length fractions `s`, `t` stored in `notch_pair`),
pushed out by the local allowance and snapped onto the cut line. Shape `slit` (width 0) or `V` (width = 2 × depth),
depth 4 mm, layer 4 or typed 80–83. Ease is distributed proportionally; real sleeve caps concentrate ease at the
crown — a profile option for that is future work.

### Symmetry

Mirror pairs are exported **explicitly**, left and right as separate face-up pieces (Flip N) — default.
With `merge_mirrored: true` a pair is merged into one on-fold piece only when (a) the mirror Procrustes residual
(`geom.mirror_residual`: reflect a, best rigid fit to b over every vertex correspondence, max deviation over 200
arc-length samples) is below `merge_residual_mm` (1 mm) and (b) the axis lies on a straight edge of `panel_a`. The
merged piece keeps `panel_a`'s half, gets 0 allowance and a layer-6 line on the axis edge and `Fold: Y`; notches on
the axis seam disappear. `compiled.meta['mirrors']` records residual and action for every mirror constraint.

## DXF (`compile.dxf`, pure python, R12 / AC1009)

| layer | content we write | entity |
|---|---|---|
| 1 | cut line (one closed boundary per block) + Piece System Text (`Key: Value`) | POLYLINE, TEXT |
| 2 | turn points (cut-line corners) | POINT |
| 3 | curve points (cut-line points on curved edges) | POINT |
| 4 / 80–83 | notches: 10/20 position, **30 depth**, **39 width** (V only), **50 angle** (deg, pointing into the piece) | POINT |
| 6 | mirror / fold line | LINE |
| 7 | grain line | LINE |
| 13 | drill holes | POINT |
| 14 | sew line | POLYLINE |
| 15 | annotation: 3D placement (opaque, for round trips), compile version, merge notes | TEXT |
| 0 | BLOCK / INSERT records only | |

One BLOCK per piece (block-local coordinates = panel frame, mm), one INSERT per block in ENTITIES (pieces laid out in
a row), Style System Text on layer 1 in ENTITIES starting at (0, 0): `Style Name, Creation Date, Creation Time,
Author, Sample Size, Grade Rule Table, Units, ASTM/D13 Proposal 1 Version, Curve Tolerance`. Layers are referenced by
number and declared in a LAYER table (plus LTYPE CONTINUOUS). METRIC writes mm with 2 decimals; ENGLISH writes inches
with 4 decimals and `read_dxf` scales back to mm. `profile.creation_datetime` makes files byte-reproducible.
`read_dxf` also accepts LWPOLYLINE. `ezdxf_crosscheck(path)` runs only when ezdxf is installed (not required).

## Nesting diagnostic (`compile.nesting.nest_strip`)

Bottom-left strip packing of the cut polygons: roll along +x, each piece rotated so its grain line is parallel to the
roll, rotations restricted to 0/180 (two-way) or 0 (one-way / nap), mirrored pieces never flipped (they are explicit
pieces), `Quantity > 1` placed as copies, gap 3 mm. Pieces are rasterised (5 mm, dilated by the gap + 1 px so
placements never overlap in exact geometry) and placed at the lowest-x, then lowest-y free position found by FFT
correlation. Utilisation = exact piece area / (fabric width × used length). If a `sparrow` executable is on PATH
(engine `auto` or `sparrow`), the instance is written in sparrow's JSON strip-packing format and solved by it; the
I/O format used here (`items[].shape.data`, `strip_height`, `-i <file> -t <s>`, solution JSON with `strip_width`) is
an **assumption** to verify against the installed sparrow version; any failure falls back to the raster packer and
`result['engine']` records which ran. This is a diagnostic: T4 never fails a pattern on utilisation.

## What must be validated on the server / with CLO3D

- Importability of a stratified sample in CLO3D (ASTM and AAMA), Style3D, VStitcher; protocol in `docs/check.md`.
- Notch encoding: do the importers read layer-4 POINTs with 30/39/50 as depth/width/angle, and is our angle
  convention (pointing into the piece) the one they expect? If not, switch `notch_layer` or add a layer-1 cut-out
  notch option.
- Piece text semantics: `Rotation` (we write the allowed rotation step, 180 = two-way), `Flip`, `Fold` — confirm
  how each tool interprets them; on-fold half pieces (merged mirrors) must unfold in CLO.
- Allowance recognition: CLO must reconstruct the allowance from layer 1 vs layer 14 without "Swap Cutting Line and
  Sewing Line"; measure the reconstructed width at the sample points used in `tests/test_compile_compiler.py`.
- Whether the leading DXF `999` comment and the LTYPE table are accepted by every importer (some old Gerber readers
  are strict about R12).
- Hem `mirror_fold` corners and clipped mitres look right to a pattern maker (E5 expert pack).
- The sparrow I/O format, if sparrow is installed on the server.

## `read_dxf` return schema (for consumers such as `pipeline.parse`)

```
{'header': {'$VAR': [values...]}, 'layers': [names], 'units': 'METRIC' | 'ENGLISH' | None,
 'blocks': {name: {'polylines': [{'layer', 'closed', 'pts' (N,2) mm}], 'lines': [{'layer', 'a', 'b'}],
                   'points': [{'layer', 'xy', 'depth', 'width', 'angle'}], 'texts': [{'layer', 'xy', 'text'}],
                   'inserts': [...]}},
 'entities': <same dict for loose entities>, 'inserts': [{'name', 'xy', 'layer'}],
 'style_text': {key: value}, 'piece_text': {block: {key: value}}}
```
All lengths are returned in **mm**: ENGLISH files are already scaled by 25.4. `compile.dxf.as_legacy_tuples(d)`
converts to the prototype tuple schema (`(layer, closed, pts)`, `(layer, xy)`, `(layer, xy, text)`) for code written
against it; do not rescale its output.
