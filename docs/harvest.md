# R1 harvest — constraint graphs from pygarment programs

Package `sewable/harvest` (agent H). Version: `sewable.harvest.HARVEST_VERSION` (written into every
pattern/graph `meta`, `harvest_summary.json`, `splits.json`, `stats.json`).

## What it does
GarmentCodeData (GCD) patterns are outputs of GarmentCode programs. The sewing rules (seam equality, gathers,
mirror halves, darts, body-driven sizes) live only in that program code. We re-run each design from its stored
`design_params.yaml` + body measurements with **pygarment monkeypatched**, so that every relation the program
declares is recorded as a typed constraint (`provenance: harvested`, ids `h:<n>`, lineage in `meta.lineage`).

| pygarment call (TARGETS key) | recorded as |
|---|---|
| `StitchingRule.__init__` (`stitch`), equal ruffle | `seam_equal(a, b)` |
| same, ruffle ratio r = r1/r2 >= 1.10 | `gather(a = gathered side, b, r)` |
| same, 1 < r < 1.10 | `ease(a = long side, b, r_max = r - 1)`, `meta.ruffle_below_gather_min` |
| `Panel.mirror` (`mirror`), twin found by left/right name swap | `mirror(panel_a = twin, panel_b = mirrored, axis = {point, dir} in a's frame)` |
| `EdgeSeqFactory.dart_shape` + `cut_into_edge` (`dart_shape`, `dart_insert`) | `dart(leg1, leg2, apex = shared vertex of the legs)` |
| `cut_corner` projection (`projection`) | upgrades the stitch on the projected edge to `ease(r_max)` if the projection declares ease, otherwise leaves `seam_equal`; a projection between unstitched edges becomes its own relation |
| `BodyParametrizationBase.__getitem__` + `EdgeSeqFactory.from_verts` (`body_getitem`, `from_verts`) | `dimension(quantity = len:<panel>:<edge>, value mm, expr)`, `soft=True` |

### Mechanics
1. **Events, not indices.** Hooks store references to pygarment objects (rules, edges, panels). Edges are
   still split and replaced after they are recorded (dart insertion, interface edge-count matching,
   projections), so nothing is resolved during the run.
2. **Resolution after assembly.** `EdgeResolver` maps each edge object by identity to
   `(panel.name, position in panel.edges)` = the spec edge index. `spec_to_final_edge_maps(pattern)` then
   translates to the CCW-normalised `Pattern` from `load_garmentcode`, reusing `Panel.reverse`'s map
   (computed on a copy; the map depends only on the edge count). Vertex indices are unchanged by reversal.
   Public helpers: `EdgeResolver`, `spec_to_final_edge_maps`, `final_edge_index`.
3. **Pairing check.** Each rule's edge pairs are checked against the spec stitch list (aligned or reversed).
   Pairs that are not stitches are kept with `meta.not_in_spec_stitches`.
4. **Coverage.** Every pattern stitch must carry exactly one seam relation (§8.3). Stitches no hook covered
   get `seam_equal` with provenance `derived`, id `d:<n>`, `meta.intent_missing`. They are listed in
   `graph.meta.uncovered_stitches`. Unresolvable events (for example a dimension on an edge that was later
   split) are listed in `graph.meta.unresolved`. Nothing is dropped silently.
5. **Lineage.** `TrackedFloat` is a float subclass that carries an expression and the body/design leaves it
   came from. Body reads and design `{'v': ...}` leaves (`track_design`) are tracked through Python arithmetic.
   Each constraint's `meta.lineage` holds `{hook, target, component, class, function, module,
   design_params, body_measurements}`. `meta.lineage.class/function` is the nearest `BaseComponent` on the
   call stack.
6. **Dimension expressions** are in mm: `"10 * ((body.waist / 2) + design.waistband.ease)"`.
   `hooks.evaluate_expr(expr, body_cm, design)` re-evaluates them for new measurements (solver `body` edits).
   Only axis-aligned straight edges whose coordinate difference depends on a body measurement are recorded
   (`DIMENSION_REQUIRE_BODY`).
7. **Stitch intent.** Harvested seam relations also set `Stitch.type` / `intent_source='program'` /
   `meta.ratio` (gather) / `meta.r_max` (ease) on the returned pattern (CONVENTIONS §3).

### Fallback (no pygarment)
`harvest_directory`/`build_shards` with backend `none`, or `auto` when pygarment is missing, load the stored
spec and build the graph with `seam_relations_from_stitches` (provenance `derived`, ids `d:<n>`,
`graph.meta.mode = 'fallback'`). Intent comes from the design parameters: a stitch is a gather only if its
measured ratio matches a **declared** ruffle factor within 5 % (same rule as `_prototype/intent.py`, copied
here so the prototype can be deleted). The gathered side is put first. Ratios <= 1.01 are plain, and
everything else is `seam_equal` with `meta.intent_missing`. Consequence (tested): declared ease is invisible to
the fallback, so eased sleeve caps fail consistency as plain seams. This is the gap the hooks close.

## Modules and API
```python
from sewable.harvest import HARVEST_VERSION
from sewable.harvest.hooks import TARGETS, HarvestRecorder, install_hooks, uninstall_hooks, TrackedFloat, track_design, \
    evaluate_expr, EdgeResolver, spec_to_final_edge_maps, final_edge_index, HarvestUnavailable, MIRROR_NAME_PAIRS
from sewable.harvest.reinstantiate import harvest_design, harvest_garment_dir, harvest_directory, iter_harvest, \
    fallback_graph, find_garment_dirs, declared_ruffle_factors
from sewable.harvest.consistency import check_consistency, residual
from sewable.harvest.dataset import build_shards, assign_split, sample_split, check_split_hygiene, split_overlap, \n    load_official_split, batch_and_design
from sewable.harvest.stub import FakePygarment, write_fake_gcd, sample_design, sample_body, NEUTRAL_BODY
```
* `harvest_design(design, body, *, pygarment=None, name=..., fill_uncovered=True) -> (Pattern, ConstraintGraph)`.
  `pygarment` is a module, a `FakePygarment`, or `None` (imports pygarment, raises `HarvestUnavailable`).
  Hooks are always uninstalled, even when the program raises.
* `harvest_directory(spec_dir, out_dir, workers, *, pygarment='auto', tol_mm=0.5)` writes
  `<design_id>__<body_id>.pattern.json`, `.constraints.json`, `harvest_index.jsonl` and `harvest_summary.json`.
  When hooks run, `reinstantiation` in the index compares the re-run against the stored spec (panels,
  stitch count, max vertex deviation). If hooks fail, it falls back and records `hooks_error`.
* `check_consistency(pattern, graph, tol_mm=0.5)` returns a per-constraint residual (mm), pass/fail/skip, `by_type`,
  `coverage` (stitches with any seam relation), `coverage_harvested`, `structural_problems`
  (`validate_against`), `failed_ids`, `max_residual_mm`.
* `build_shards(spec_dir, out_dir, split_cfg)` writes `shards/<split>-<k>.jsonl` (lines exactly
  `{id, design_id, body_id, pattern, constraints, split}`), `splits.json` and `stats.json`. Two split modes
  (`split_cfg.mode`):
  * `official_deleaked` (D-008, the main split; `configs/harvest.yaml`). `split_cfg.official_split` is
    `GarmentCodeData_v2_official_train_valid_test_data_split.json` (`{training, validation, test}` ->
    train/val/test; it lists `garments_5000_<k>/default_body/<design_id>` paths only).
    `load_official_split(path)` de-leaks it: a design id listed in more than one split is removed from all of
    them (`splits.json.removed`, entries `{design_id, splits, reason: "cross_split_design_id"}`; 612 ids on the
    real file, from batches 12/13). A design id listed twice in one split keeps the first path in sorted order,
    and the others go to `splits.json.duplicates` (`{design_id, split, path, kept}`). Only garments from the kept
    batch (`batch_and_design(path)`: the folder above `default_body/` / `random_body/`) are sharded.
    D-016 body rule (random bodies are shared across designs; body ids are archive ids `body_<NNNNN>`, or
    `b<sha1>` in old harvests, handled alike): val and test hold `default_body` garments only. A `random_body`
    garment of a training design, or of a design absent from the file, goes to train; one of a val/test design is
    dropped (`splits.json.dropped`, reason `random_body_of_eval_design`), never moved to train. Body-held-out
    probe: a random body is held out when sha1(seed:body_id) < `split_cfg.body_heldout_frac` (default 0.05,
    `body_is_heldout`, decided per body id); its garments never train, those of val/test designs form the
    `body_heldout` split written to `probe/body_heldout-<k>.jsonl` (outside `shards/`, so readers globbing
    `shards/*.jsonl` cannot re-split it into training), those of train designs are dropped
    (`body_heldout_train_design`). `splits.json.body_heldout` / `stats.body_heldout` give `frac`, `seed`,
    `n_random_bodies`, `n_heldout_bodies`, `heldout_bodies`, `n_samples`, `n_probe_bodies`;
    `n_dropped_by_rule` counts both drop reasons and `n_random_body_not_in_official_to_train` the unlisted random
    bodies sent to train. Default-body garments whose design is not in the file go to
    `splits.json.not_in_official_split`, and garments of removed designs are only counted. When the harvest index
    has no `dir` field, the folders are recovered by walking `spec_dir` (`stats.n_dir_recovered`).
    `n_dir_ambiguous` counts samples whose id exists in several batches; their harvested files collide in
    `harvest_out` (same `<id>.pattern.json`), so the content is whichever batch was written last.
  * `hash` (default for API callers and tests): design split = sha1(seed:design id), and body split =
    sha1(seed:body id) for non-shared bodies. A sample whose two splits disagree is dropped and listed in
    `splits.json.dropped`.
  In both modes the neutral body (`default_body/`) is shared by all designs and exempt from body hygiene.
  `check_split_hygiene` (`leak_check`) must be `[]`, and `split_overlap` (`overlap`) must be
  `{design_overlap: 0, body_overlap: 0}`: no design in two of train/val/test, no non-shared body in two of them,
  and no design or body in both train and `body_heldout`. In official mode `check_split_hygiene` is also given the
  val/test design ids of the file (`eval_designs`: any random-body garment of one of them in train is a problem)
  and `neutral_eval=True` (any non-neutral body in val/test is a problem).
  D-009: a garment with a string `quarantined` (index line, pattern meta or graph meta), or whose id is listed in
  `<harvested_dir>/harvest_summary.json.quarantined`, is left out of the shards and listed in
  `splits.json.quarantined` (`{id, design_id, body_id, reason}`). Garments with `reinstantiation.match == false`
  and no quarantine are kept with their meta unchanged.
  `stats.json` has `mode`, `per_split` (plus `body_heldout` in official mode), `per_split_designs`,
  `per_split_bodies`, `n_dropped_by_rule`, `body_heldout`, `n_quarantined`, `n_removed_designs`,
  `n_removed_garments`, `n_duplicates`, `n_duplicate_batch_garments`, `n_not_in_official_split`,
  `official_listed` (entries per split in the file) and `overlap`.
* `scripts/harvest_gcd.py {harvest, shards, check-targets, demo}` with `configs/harvest.yaml`.

## What is verified offline (tests/test_harvest_*.py, 27 tests, FakePygarment)
* Every `TARGETS` path resolves on the stub. `install_hooks`/`uninstall_hooks` restore the original attributes
  (`staticmethod` kept), are idempotent, record nothing when uninstalled, and are removed after a program error.
* Shirt: 3 mirror, 2 dart, 4 ease (sleeve cap = long side, lineage `sleeve.cap_ease`), seam_equal, dimension.
  Gathered skirt: gather r = 1.5 with the skirt side first, lineage `skirt.ruffle`, and the stitch type set to
  gather/program. Dart skirt: 4 darts with apex = shared leg vertex, 2 mirrors, waistband split into 8 pieces
  plus its end seam, all resolved.
* All constraints are `harvested` with unique `h:` ids. `validate_against == []`. Each stitch has exactly one seam relation.
  The only unresolved events are dimensions on edges that were later replaced. JSON round trip works.
* Mirrored panels are CW after `Panel.mirror`, get reversed by the loader, and their edge refs are remapped
  correctly (left/right ease lengths match).
* Dimension expressions re-evaluate to the stored value. TrackedFloat arithmetic and simplification work.
* Consistency passes (0.0 mm) on all synthetic garments and on 24 random design × body samples (300 in a
  manual stress run). It fails on `inject_seam_error` (residual = 4.0 mm), on broken mirror symmetry and
  on a wrong dart apex.
* The fallback is `derived`, gathers come from the declared ruffle, and unknown intent is flagged and fails.
* `harvest_directory` (1 and 2 workers) and `build_shards` (fresh or from `harvested_dir`) work. Shard rows
  validate, splits are leak-free by design and body, and the hygiene checker catches injected leaks.

## What to check on the server (real pygarment + GCD v2)
Run `python scripts/harvest_gcd.py check-targets` first, then `harvest --limit-dir <one garments_5000_k
folder>` on about 200 garments and inspect `harvest_index.jsonl` before the full run.

1. **TARGETS names** (`sewable/harvest/hooks.py`; every entry has a VERIFY comment):
   `garmentcode.base.BaseComponent`, `garmentcode.panel.Panel.__init__` / `.mirror`,
   `garmentcode.connector.StitchingRule.__init__`, `garmentcode.edge_factory.EdgeSeqFactory.dart_shape` /
   `.from_verts`, `garmentcode.operators.cut_into_edge` / `.cut_corner`,
   `garmentcode.params.BodyParametrizationBase.__getitem__`, and from the GarmentCode repo
   `assets.garment_programs.meta_garment.MetaGarment` / `assets.bodies.body_params.BodyParameters`
   (set `paths.garmentcode_repo`). Also check the attribute names in `TARGETS['_attrs']`: `Interface.ruffle` format,
   `StitchingRule.int1/int2`, `Interface.panel` as a per-edge list, and `pattern.spec`.
2. **Return conventions**: `cut_into_edge` returns the placed dart legs at `placed_index` (1)? `cut_corner`
   returns the new target-panel edges at `dst_index` (0)? Does `Component.mirror` call `Panel.mirror` per panel
   (otherwise mirrors are missed: `events.mirror == 0`)? Does `StitchingRule.__init__` already match edge counts?
   Does `Panel.assembly()` serialise `panel.edges` in order, without re-centring vertices?
3. **Twin naming** for mirrors: check `MIRROR_NAME_PAIRS` against real panel names (GarmentCode uses
   `left_*`/`right_*` prefixes; verify). A wrong twin shows up as mirror consistency failures.
4. **cm -> mm**: GCD `properties.units_in_meter == 100`. The loader scales ×10, dimension values and expressions
   are ×10, and the mirror axis point is (0, 0) so it is scale-free. Verify a few dimension values against body yaml × 10.
5. **Arc parameter convention**: `load_garmentcode._arc_from_gc` guesses whether `CircleEdge` radius is relative
   to the chord. Check `pygarment/garmentcode/edge.py CircleEdge.assembly` and compare a few arc lengths in
   `check_consistency` (seam residuals on arcs > 0.5 mm point at this). Same for the relative curvature
   control-point convention (`curvature_coords`).
6. **Ruffle semantics**: confirm that a ruffle coefficient r on an interface means its physical length is r ×
   the matched length (we use r1/r2). Check one gathered skirt: gather r should equal `design.*.ruffle`.
7. **Ease in projections**: pygarment's `cut_corner` has no ease argument, so real GCD sleeves will come out as
   `seam_equal` unless the sleeve program declares ease elsewhere. Look at the sleeve/armhole residuals. If
   they are systematically > 0 by a design parameter (e.g. `sleeve.cap_ease`), add a TARGETS hook on that
   program function or extend `ease_kw` handling.
8. **Body files and ids**: GCD file names for design/body yaml (`*_design_params.yaml`,
   `*_body_measurements.yaml`, or a separate body folder?). The `random_body` id is the hash of the
   measurements unless the yaml has `body_id`/`name`, so prefer an explicit id if GCD stores one. If body yaml
   lives outside the garment folder, extend `garment_files`.
9. **Re-instantiation fidelity**: `reinstantiation.match` should be true for (almost) all garments. If not,
   pygarment version drift or sampling-time randomness is the cause. Pin the GarmentCode commit used for GCD v2.
10. **Determinism / process safety**: hooks patch classes process-wide. Use `workers > 1` (processes), never
    threads.

### Expected runtime
The stub needs about 8 ms per garment, but real programs are far heavier (curve projection optimisation
(Eq. 1), fitted bodices, pygarment assembly). Budget about 5 s per garment-core, so about 160 core-hours for
115k garments (×2 fits = default and random body if both are harvested), or 5 h on 32 cores. Shard building
from `harvested_dir` is I/O-bound (minutes). Measure on the 200-garment pilot and update this estimate.

## Server findings and behaviour since 0.2.0 (200-garment pilot, GarmentCode d449629)
Verified on `garments_5000_0` (100 default + 100 random body, `scripts/make_pilot_subset.py`, seed 0):
* **TARGETS**: all 11 resolve on pygarment 2.0.2; no grain/fold semantics exist in GarmentCode (render textures only),
  so no hooks for them (D-005). The same names resolve on the pre-rename `pypattern` layout via
  `SEWABLE_PYGARMENT_LAYOUT=pypattern-2024` (GarmentCode 78243a8, 2024-02-14, last commit before the batch-0 seed).
* **Deep-copied panels** (GodetSkirt inserts, SkirtManyPanels, mirrored halves) never run `Panel.__init__`. The
  resolver therefore also walks the assembled garment (`hooks.tree_panels`, same traversal as
  `Component._get_subcomponents`); tree panels win over the registry. Harvested coverage 0.940 -> 1.000.
* **Stored geometry**: labels are copied onto the stored spec when the re-run has the same topology (panel names,
  edge counts, CW/CCW reversal, stitch set) and evaluated there; before 0.2.0 the re-run geometry was kept.
* **Quarantine (D-009, D-011, D-014, D-015)**: only re-runs whose topology differs from the stored spec are
  quarantined (7/200). Re-runs that only moved vertices (49/200, sleeves and adjacent torso panels: curve-projection
  optimisation; identical with GarmentCode 78243a8 and d449629) are kept with `meta.reinstantiation = {match: false,
  vertex_dev_p95_mm, panel_dev_mm}`. Their per-type p95 against matched garments is a diagnostic
  (`harvest_summary.json.vertex_dev_test`); `misalignment_test` checks that their uncertain relations sit on relations
  incident to deviating panels (pilot: 3.7 % uncertain between non-deviating panels vs 4.1 % in matched garments, so
  no `label_misaligned` quarantine).
* **Output keys (D-012)**: sample id / file stem `<batch>__<body_folder>__<design_id>` (symlinks resolved); index
  fields `batch`, `body_folder`, `design_id`, `body_id`, `dir`, `family`; an existing file is an error unless
  `--overwrite`.
* **Program mismatch (D-013, D-014)**: each seam relation records `meta.program_mismatch_mm`, the difference of the
  two interfaces' projected lengths that pygarment's `StitchingRule` compares (it only warns, verbose, above 3 mm).
  pygarment pairs edges by projected-length fraction, so the pair ratio is (r1/r2)·l1/l2. When |l1 − l2| > 3 mm the
  harvest looks for a design parameter in the lineage of the panels on either side (their own reads, their ancestor
  components below the garment root, the rule's ruffle) that equals l1/l2 or its inverse within 0.5 %; if found the
  relation uses that declared value (`declared_via: program_geometry`, `program_factor_expr`, e.g.
  `1 / design.levels-skirt.level_ruffle`); otherwise `meta.program_factor_unexplained`. A measured ratio never sets
  a relation type by itself.
* **Declaration fit on the stored geometry (D-017, D-020)**: with r the DECLARED factor (seam_equal 1, ease
  1 + r_max, gather r), a declaration is credible when its seam-line residual is ≤ 3 mm (D-025: plain |la − lb|,
  ease max(0, la/(1 + r_max) − lb, lb − la), gather |la/r − lb|) or the ratio is inside the band around the declared
  factor (seam_equal max/min − 1 ≤ 0.08, gather |la/lb − r| ≤ 0.05, ease la/lb ∈ [0.95, 1 + r_max + 0.05]). A declaration that does not fit becomes
  `program_mismatch_unexplained` when the program itself mismatches without lineage (a property of GCD: declared
  intent kept, GT fail in the census, not a training target unless `data_build.include_program_mismatch_unexplained`),
  else `intent_uncertain` with `uncertain_cause` `stored_run_drift` (edge drift > 0.5 mm, family A) or `residual`
  (freeze criterion (iv), < 1 % of seam relations). Uncertain relations leave the training targets and stay in
  SewCheck. The filter is idempotent; `scripts/harvest_gcd.py reflag` re-applies it.
* **Mirrors (D-014)**: a harvested mirror that does not hold on the program's own re-run geometry (> 0.5 mm; the
  program mirrors, then projects each sleeve cap separately) is removed (`graph.meta.dropped_mirror_inexact`, counts per
  family in the summary). `scripts/harvest_gcd.py reflag` re-applies these rules to an existing harvest.
* **Stale dimensions**: a dimension is emitted only if it still holds on the final program edge
  (`DIMENSION_STALE_TOL_MM`); 28 of 667 were stale (edge extended/projected after construction).
* **Fallback**: a declared ruffle below 1.10 is ease (as in the hook path); integer design parameters are not
  tracked (they are counts / indices).
* **Runtime**: 7.8 core-seconds per garment on a shared 128-core node (budget was 5).

## Known limitations
* Dimensions are only harvested for axis-aligned straight edges built by `from_verts` from tracked values.
  Values that go through numpy before reaching the factory lose tracking. Curved or rotated edges carry no
  dimension.
* Composite projections (several edges on both sides without covering stitches) are reported, not encoded,
  because the vocabulary is edge-to-edge.
* `tangent`, `notch_pair`, `grain` and `fold` are not harvested (notches are derived by the compiler).
* Mirror constraints carry no vertex correspondence. The consistency check matches vertices and edge
  midpoints by nearest neighbour.

## Batch unit check and selected subsets (D-019)
`harvest_directory` records every garment's `median_extent_mm` and `extent_tail` (median outside 100–1500 mm, kept)
and checks, per GCD batch, that the median of garment medians lies in 200–1000 mm (`batch_unit_check`; batches
0–2 are at 439–441 mm). A failing batch raises `UnitError` after the summary is written. A hand-picked set whose
median does not represent its batch (the extent-tail re-harvest of the 39 garments D-018 had rejected) is harvested
with `--selected-subset`: the summary then says `batch_unit_check: "skipped (selected subset)"` and keeps the
values under `batch_unit_values`. The bypass is never silent.

## Misalignment test and body probes (D-022, D-023)
`misalignment_test` compares, on vertex-deviation garments, the rate of residual-uncertain relations (D-020 cause
`residual`: fits neither the geometry nor any explanation) between two non-deviating panels with the matched
garments' rate. Each harvest run reports its own numbers; the quarantine decision is pooled over every harvested
batch at shard build (`build_shards` with a `harvested_dir` list, `pooled_misalignment_test`) and triggers only when
the ratio is >= 2, the one-sided Poisson p < 0.01 and the deviating rate >= 0.5 % (`label_misaligned (D-022)`).
Batches 0–2 pool to 70 relations against 44.7 expected (p = 3e-4, 0.05 % of deviating relations): small, significant
and fully filtered, no quarantine. Random-body garments of held-out bodies form two report-only probes under
`probe/`: `body_heldout_unseen_design` (val/test designs) and `body_heldout_seen_design` (train designs; the design
may be in train, the body never is).

