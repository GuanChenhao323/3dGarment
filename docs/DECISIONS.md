# DECISIONS.md — method decisions from the supervisor (Fable)

Every method change from the supervisor is logged here **before** the code changes (opus_executor.md §7).
Format per entry: date, problem, options, decision, rationale, affected packages, verification, status.
Line numbers refer to `main` at 62055fb (2026-10-30).

---

## D-001 E0 seam-coverage gate counts only `harvested` seam relations
- **Date**: 2026-10-30. Approved by the supervisor and the project lead.
- **Problem**: `eval.protocols._constraint_stats` (~l. 275) counts a stitch as covered when
  `g.seam_relation_for_stitch(...) is not None`. Harvest runs with `fill_uncovered=True`, which adds a `derived`
  `seam_equal` (`intent_missing`) to every stitch no hook covered, so coverage is 1.0 by construction and the gate
  `harvest_seam_coverage >= 0.90` can never fail.
- **Options**: (a) keep `fill_uncovered` and count only harvested relations; (b) harvest with `fill_uncovered=False`;
  (c) report both numbers.
- **Decision**: report both. `seam_coverage_harvested` is the gate value, `seam_coverage_any` is reported for
  reference; both go into `constraint_stats.json` and `gates.json`.
- **Rationale**: the gate has to be able to fail; the "any" number still shows that the schema rule (one seam
  relation per stitch) holds.
- **Affected**: `sewable/eval/protocols.py`, `docs/eval.md`.
- **Verification**: `run_e0_spike --synthetic` with a pure-fallback (backend `none`) harvest gives
  `seam_coverage_harvested == 0` and `seam_coverage_any == 1`; with hooks on the stub both are close to 1.
- **Status**: implemented (see commit log).

## D-002 E0 pilot recall gate becomes a double gate, plus a perturbed-geometry condition
- **Date**: 2026-10-30.
- **Problem**: the gate `pilot_recall >= 0.80` uses the micro recall of `gen.metrics.constraint_pr`. In the
  geo2con task the stitch pairs are inputs and each seam only needs one of seam_equal/ease/gather; most GCD seams
  are plain, so labelling everything `seam_equal` already reaches a large recall base (~32/57). With clean
  ground-truth geometry as input the model can also read ease/gather off length ratios, the shortcut rule 1
  forbids; real generation only has rough geometry.
- **Options**: (a) keep micro recall only; (b) macro recall over the non-trivial types; (c) both, plus a
  perturbed-input control.
- **Decision**: GO needs both (1) micro recall >= 0.80 and (2) macro recall >= 0.60 over
  `ease, gather, mirror, dart, dimension`, each type listed. The report carries the trivial predictor
  (`seam_relations_from_stitches`, everything `seam_equal`) on the same 500 samples as a floor. A perturbed
  condition (2–10 mm seam-length errors in the style of `core.synth.inject_seam_error` plus ±3 mm vertex noise on
  the geo2con input geometry) retrains and retests the 4B LoRA once. GO is judged on the clean condition; a
  perturbed five-type macro recall < 0.40 is a **weak go**, and 8B training must then use perturbed geometry as
  an input curriculum.
- **Affected**: `sewable/gen` (data builder `perturb_geometry` option), `sewable/eval/protocols.py` (gates),
  `configs/eval_e0.yaml`, `configs/sft_qwen3vl_4b_pilot.yaml`.
- **Verification**: trivial predictor's clean micro recall clearly below the model's. Perturbed input geometry has
  seam residuals > 3 mm under `solver.residuals()` (the length-ratio shortcut is really broken).
- **Status**: implemented (gates + data option); the pilot training itself is pending.

## D-003 Seam census of free-form baselines takes intent from the matched ground truth
- **Date**: 2026-10-30.
- **Problem**: `eval.sewability.seam_rows` (~l. 67) labels every baseline seam `seam_equal` via `baseline_graph`
  (`intent_missing`) and counts |ΔL| > 3 mm as plain failures, so a baseline's 8 % eased sleeve cap counts as a
  plain failure. Classifying baseline seams into ease/gather by length ratio would break rule 1.
- **Options**: (a) keep plain-for-all; (b) classify by ratio (forbidden); (c) transfer the declared relation from
  the matched GT seam.
- **Decision**: report three numbers. (1) Unverifiable share: baseline seams without declared intent and without
  a matched GT seam. (2) **Main number**: for baseline seams that the E1 Hungarian panel + seam matching maps to a
  GT seam, borrow the GT's declared relation (provenance `derived`, `source: gt_match`) and judge by CONVENTIONS
  §4; report the fail fraction. (3) Lower bound no intent can explain: share of seams with
  1.08 < long/short < 1.10. Gate `freeform_plain_gt3_min` uses number (2).
- **Affected**: `sewable/eval/sewability.py` (`intent_transfer`), `sewable/eval/protocols.py` (census),
  `docs/eval.md` §2.
- **Verification**: transfer from GT onto itself equals direct evaluation exactly. On `fixtures.perturb_pattern`
  synthetic perturbations the post-transfer fail fraction rises monotonically with sigma.
- **Status**: implemented.

## D-004 The E0 census needs only one free-form baseline in place
- **Date**: 2026-10-30.
- **Decision**: the gate already uses `max(ff_ok)` (`protocols.py` ~l. 401), so one baseline with a finite value is
  enough to decide; the others move to E1. Priority: AIpparel (public weights, GCD-MM data and renders), then
  SewFormer, then SewingLDM. Published output files are read directly, not regenerated.
- **Affected**: `configs/eval_e0.yaml`, status report (availability audit in `docs/data_audit.md`).
- **Status**: config and audit updated; baseline outputs not yet produced.

## D-005 State which of the ten types are harvestable before the vocabulary freeze
- **Date**: 2026-10-30.
- **Problem**: `docs/harvest.md` says tangent, notch_pair, grain and fold are not harvested and dimension only
  covers axis-aligned straight edges built from tracked values, while the `docs/gen.md` token budget assumes
  11 grain constraints per garment. Grain targets could only come from the `configured` +y default, which
  CONVENTIONS §8.2 does not count as a prediction: the model would learn a constant.
- **Decision**: until the 20 Nov freeze, training targets drop `grain` and `fold`; they stay compile-time
  `configured`. The 200-sample pilot harvest checks whether GarmentCode programs carry explicit grain/fold
  semantics (if yes, add TARGETS). The E0 report includes a per-type × per-provenance count table and histograms
  of sleeve-cap / armhole seam residuals (harvest server checklist item 7: `cut_corner` has no ease argument, so
  real GCD sleeve caps may be mislabelled `seam_equal` — the largest harvest risk).
- **Affected**: `sewable/gen` (target types), `sewable/eval/protocols.py` (type × provenance table, residual
  histogram), `docs/gen.md`.
- **Verification**: in the 200-sample `type_counts`, grain and fold are 0 or all `harvested`. If sleeve-cap
  residuals deviate systematically with a design parameter (e.g. `sleeve.cap_ease`), TARGETS gets that function.
- **Status**: implemented; pilot findings in `reports/e0_spike.md`.

## D-006 For generated patterns, "solver accepts" is separate from the displacement budget
- **Date**: 2026-10-30. Needed before the E1 pre-registration, not for E0.
- **Problem**: `SolverConfig.max_move_mm` defaults to 5 mm and exceeding it gives `converged=False,
  reason='moved_too_much'`. PatternGSL's 4B LoRA has 26.8 mm 2D Chamfer; our generator's rough geometry will often
  need > 5 mm moves, so using displacement as acceptance would drag SPR down with a quantity unrelated to
  sewability.
- **Decision**: for generated patterns, accept = converged and `reason` not in
  `{degenerate, unsolvable, diverged, max_iter, stalled}`; displacement enters the E1 fidelity axis as per-pattern
  `moved_mm` median and p95. `max_move_mm` becomes a reporting threshold for generated outputs, `abort_move_mm`
  stays as divergence protection. GT patterns and editing experiments (E2, E3) keep the 5 mm budget.
- **Affected**: `sewable/solver` (config flag + acceptance helper), `sewable/eval` (E1 fidelity columns).
- **Verification**: on harvested GT the displacement is ~0. On synthetic perturbations the acceptance rate does
  not fall with sigma while displacement p95 rises; the two curves separate.
- **Status**: implemented in the solver; E1 wiring follows the E1 pre-registration.

---

# Review of status report 2026-10-30 (supervisor, same day)

Numbers are credible (n, seed, config, commit present; loader verified against pygarment objects at 0.002 mm).
No iron rule is touched by the implementations of D-001..D-006 (`accept.py`, `intent_transfer`, gates checked).
Two findings go beyond E0 and must be preserved for the paper: (i) GCD ground truth itself satisfies its own
declared seam relations only to about 1–2 mm (family A), (ii) the official GCD v2 split leaks 612 design ids
between training and test. Decisions on Q1–Q4 follow. Open points to answer in the next report: why the GT census
counts 196 patterns out of 200; the per-family breakdown of the 6 % uncovered stitches.

## D-007 Ground-truth mismatch (family A): gate on stored geometry, census gate becomes relative, GT-projected arm reported separately
- **Date**: 2026-10-30. Answers Q1.
- **Problem**: 12.0 % of GT plain seams differ by > 1 mm and 4.9 % by > 3 mm on the 200-garment pilot; part is
  harvest error (family B, 20–380 mm, multi-section ruffles / composite projections) and part is the stored GCD
  geometry itself (family A, 0.5–2.5 mm; pygarment `StitchingRule` only warns). An absolute GT gate (< 2 %) may fail
  on data truth rather than on anything we control, and the 0.5 mm self-consistency check can no longer separate
  harvest errors from data truth.
- **Options**: (a) gate unchanged, A counted as is; (b) gate on the subset where declared relations hold (selection
  bias); (c) project GT through the solver and use the projected GT as truth.
- **Decision**:
  1. Ground truth stays the **stored geometry with harvested intent** (a). Never replace GT by a solver-projected
     version for fidelity or for training targets (c is rejected as truth; the generator draws roughly anyway).
  2. The **census gate becomes relative**: GO when some free-form arm's transferred-intent fail fraction (D-003
     number 2) is >= 0.10 **and** at least 3× the GT fail fraction at the same threshold, both measured after the
     family-B fix on >= 2,000 GT patterns. `gt_plain_gt3_max = 0.02` is still reported; if GT exceeds it after the
     B fix, that is a finding about GCD, not a no-go.
  3. A **GT-projected arm** (c) is added as a reported arm only: solve every GT pattern with its harvested graph
     (`move_budget='report'`), report fail fraction after projection (expected 0) and the displacement distribution
     (median / p95 / max of `displacement_stats`). This is the direct demonstration of sewable by construction on
     real data and the measure of how far GCD is from it. It is never used as ground truth.
  4. **Harvest correctness** is no longer judged by the 0.5 mm all-pass rate. Criteria for the 20 Nov freeze:
     harvested coverage >= 0.90; family-B share (relations with residual > 5 mm) < 1 % after the fix; and on the
     re-instantiation-matched garments the set of seams with residual > 0.5 mm coincides with the interfaces for
     which pygarment emitted its own length-mismatch warning during the re-run (precision and recall of that
     coincidence >= 0.95). The 0.5 mm rate per type stays a reported number.
  5. Family A is written up as an observation with a per-garment-family table (FittedShirt side seams, waistband,
     cuffs ...) and the sentence that the program only warns; the released dataset ships stored geometry, harvested
     constraints and the per-constraint residual, with the projected geometry as an optional derived artefact.
- **Rationale**: the census gate's logic is that free-form generators add seam mismatch beyond what their training
  data contains; a relative gate measures exactly that whatever GCD's own noise is. Option b hides the finding.
  Option c as truth is circular; as a separate arm it is the method's first real-data result.
- **Affected**: `sewable/eval/protocols.py` (census gate rule, GT-projected arm), `sewable/harvest` (record
  pygarment warnings per interface in `harvest_index.jsonl`), `docs/eval.md`, `docs/harvest.md`, `reports/e0_spike.md`.
- **Verification**: GT-projected arm fail fraction 0 and displacement median at the family-A scale (about 1 mm);
  warning-coincidence >= 0.95 on the matched garments; relative gate recomputed on >= 2,000 GT patterns.

## D-008 Data split: official split de-leaked, random bodies follow their design
- **Date**: 2026-10-30. Answers Q2.
- **Decision**: option (b). Remove the 612 cross-split design ids from **both** training and test (they are
  contaminated for every published model trained on the official split, so they cannot serve as test for E1 either),
  keep the remaining official training / validation / test assignment, and put `random_body/<id>` in the split of
  its design. Body hygiene is reported (random bodies are per-garment measurement hashes, so body overlap should be
  0 by construction; the shared default body is exempt per CONVENTIONS §6). Option (a) stays available as a
  sensitivity split for one ablation if time allows, never as the main split.
- **Rationale**: E1 compares against released checkpoints trained on the official training split; any other test set
  risks their training data leaking into our test. The de-leaked official split is the only one that is both
  CONVENTIONS-§6-clean and comparable. The leak itself is reported in the paper's data section.
- **Affected**: `sewable/harvest/dataset.py` (`split_cfg.mode = official_deleaked`, leak list written to
  `splits.json.removed`), `docs/data_audit.md`, `configs/harvest.yaml`.
- **Verification**: `check_split_hygiene` reports design and body overlap 0; the removed list has exactly the 612
  ids; counts per split documented.

## D-009 Re-instantiation mismatch: keep topology-preserving garments with a flag, quarantine topology changes, cap the commit hunt at half a day
- **Date**: 2026-10-30. Answers Q3.
- **Decision**: the 49 garments whose re-run differs only in vertex positions (p95 6.5 mm) are **kept**: constraint
  labels are topological (edge identity resolved after assembly) and are evaluated on the stored geometry, so a
  shifted vertex does not change which edges are related. They carry `meta.reinstantiation = {match: false,
  vertex_dev_p95_mm}`. The 7 garments whose panel or edge counts differ are **quarantined** (excluded from shards,
  listed in `harvest_summary.json.quarantined`) because edge indices may be misaligned. Separating test before the
  full harvest: on the 49, the per-type residual distribution on stored geometry must not be worse than on the 144
  matched garments; if it is, labels are misaligned and the 49 join the quarantine. Spend at most half a day looking
  for the GarmentCode commit that generated GCD v2 (dataset README / `dataset_properties_*.yaml` / ETH archive);
  if found and the 200-garment match rate rises above 95 %, use it for the full harvest, otherwise stay on d449629.
  Option (b) is rejected (28 % loss, likely biased toward complex families).
- **Affected**: `sewable/harvest/reinstantiate.py`, `dataset.py`, `docs/harvest.md`.
- **Verification**: residual distributions of the 49 vs the 144 reported side by side; quarantine list and counts in
  the next report.

## D-010 Baselines for the E0 census: the lead downloads AIpparel; an internal geometry-only arm is trained regardless
- **Date**: 2026-10-30. Answers Q4.
- **Decision**: AIpparel first (public weights, GCD-MM inputs already on the server), then SewFormer, then
  SewingLDM; downloads are the project lead's action under the shared-disk rule and are requested in the user-facing
  summary. Independently of that, the **geometry-only base arm** (`base_geometry_only` in `configs/eval_e0.yaml`,
  a 4B LoRA trained on the same 10k pilot data with geometry targets only, no constraint tokens) is trained next
  to the D-002 pilot runs. If no external baseline output exists by 6 Nov, the E0 census gate is judged on this arm
  (it is a free-form generator by construction) and the external baselines move to E1 as planned in D-004.
- **Rationale**: the gate question is whether free-form generation without constraints produces seam mismatch; our
  own base arm answers it without external weights and is needed for E1 anyway (it is the "base" arm of the
  pre-registered McNemar).
- **Affected**: `configs/sft_qwen3vl_4b_pilot.yaml` (a `geometry_only` variant), `configs/eval_e0.yaml`.
- **Verification**: base arm outputs pass through `intent_transfer` like any baseline; D-003's three numbers reported.

## Priorities to 13 Nov (supervisor)
1. Family-B fix, rerun on the 200 and then on a 2,000-garment pilot (GT census at n >= 2,000 for the relative gate).
2. ML dependencies, SFT data on the 2,000 (or more) harvested garments, three 4B LoRA runs: clean geo2con,
   perturbed geo2con, geometry-only base. Report D-002 double gate, trivial floor, D-010 arm.
3. Full harvest (about 500 core-hours) in the background once family B is fixed and D-008/D-009 are in `dataset.py`.
4. The server XPBD tolerance failure (strain p95 0.1026) is logged for the pipeline owner; the tolerance is not
   loosened silently.
Next status report Friday 6 Nov.

---

# Review of the harvest 0.2.0 commits (supervisor, 2026-10-30, after 00b8e26)

D-007..D-010 landed as specified (relative gate, GT-projected arm, de-leaked split, quarantine machinery,
geometry-only target). Coverage 0.940 -> 1.000 by walking deep-copied panels, and the pre-rename GarmentCode commit
78243a8 was found within the half-day cap (D-009 done). Three findings in `docs/harvest.md` need rulings before the
full harvest runs.

## D-011 The 49 vertex-deviation garments are not yet proven mislabelled; quarantine them only on an edge-level test
- **Date**: 2026-10-30.
- **Problem**: `harvest.md` reports that the D-009 separating test "failed" because mirror relations > 0.5 mm are
  15.6 % in the 49 vs 1.9 % in the 144, and all 49 were quarantined (56/200 = 28 % lost, concentrated in sleeved
  garments). A mirror relation is evaluated on the stored geometry by reflecting panel_a onto panel_b with
  nearest-neighbour matching, so its residual does not depend on edge-index alignment. A left/right sleeve
  asymmetry in the stored data (the same non-determinism of the curve-projection optimiser that makes the re-run
  differ) would give exactly this signal while every edge-level label is correct. Mirror residual is therefore a
  family-A observation, not a label-misalignment test.
- **Decision**: (1) Run the separating test on the edge-level types only (`seam_equal`, `ease`, `gather`, `dart`,
  `dimension`): residual distributions of the 49 vs the 144 per type. If they agree (same median, p95 within
  0.5 mm), the 49 are **kept** with the D-009 flag and their mirror residuals are counted under family A ("stored
  left/right asymmetry"). If seam-type residuals are worse, quarantine stays. (2) For the mirror relations > 0.5 mm
  in the 49, check whether `panel_b == reflect(panel_a)` holds in the **re-run** geometry; if it holds there and
  not in the stored data, the program declares the mirror and the stored data breaks it (family A); if it fails in
  the re-run too, the mirror hook captured a non-exact copy and the relation needs `meta.mirror_inexact`. (3) The
  quarantine is reported stratified by garment family in every harvest summary. The 7 topology-changed garments stay
  quarantined.
- **Rationale**: 28 % loss biased toward sleeves is the outcome D-009 rejected as option (b); it is acceptable only
  if labels are actually wrong, and the test that was run cannot show that.
- **Affected**: `sewable/harvest/reinstantiate.py` (`QUARANTINE_VERTEX_DEV` gated on the edge-level test),
  `harvest_summary.json` (per-family quarantine table), `reports/e0_spike.md`.
- **Verification**: the two per-type tables (49 vs 144) in the 6 Nov report; mirror check (2) counts.

## D-012 Harvest outputs are keyed by batch and body folder, not by design id alone
- **Date**: 2026-10-30.
- **Problem**: `harvest.md` notes `n_dir_ambiguous`: a design id that exists in several batches (3,179 ids in
  batches 12/13) writes the same `<id>.pattern.json` into `harvest_out`, and the content is whichever batch was
  written last. The de-leaked split removes 612 of them, but the remaining duplicates still collide and the shard
  builder cannot tell which batch a file came from.
- **Decision**: output file stem = `<batch>__<body_folder>__<design_id>` (e.g.
  `garments_5000_12__default_body__<id>`); `harvest_index.jsonl` carries `batch`, `body_folder`, `design_id`,
  `body_id` as separate fields; `build_shards` uses the batch kept by `load_official_split`. Nothing is overwritten
  silently; a pre-existing file with the same stem is an error unless `--overwrite`.
- **Affected**: `sewable/harvest/reinstantiate.py` (`harvest_directory` naming), `dataset.py`, `docs/harvest.md` §API,
  `configs/harvest.yaml`.
- **Verification**: `n_dir_ambiguous == 0` after re-harvesting the pilot; a unit test with two batches sharing an id.

## D-013 Program-level interface mismatches: trace the generating design parameter, never relabel by measured ratio
- **Date**: 2026-10-30.
- **Problem**: `harvest.md` shows that most family-B residuals are **program mismatches**: pygarment's
  `StitchingRule` compares the two interfaces' projected lengths, only warns above 3 mm, and pairs edges by
  length fraction (SkirtLevels tiers reach −709 mm in the program itself). On matched garments only 2 of 3,793
  seam relations exceed 5 mm without a program mismatch > 3 mm. So family B is not a harvest resolution error but
  a seam the program sews proportionally without declaring a ruffle: a de facto gather whose ratio lives in design
  parameters (tier widths), not in the interface. Labelling it `seam_equal` and training on it would teach the
  generator to declare equality on a 700 mm mismatch, and the solver would then shrink the tier by 700 mm.
  Setting `gather(r)` from the measured ratio would break iron rule 1.
- **Decision**: for every seam relation with `|program_mismatch_mm| > 3 mm`: (1) harvest follows the
  `TrackedFloat` lineage of both interface lengths; if the ratio is explained by design parameters (e.g.
  `design.levels.*` widths, a declared tier ratio), emit `gather(r = expr)` or `ease(r_max = expr)` with provenance
  `harvested`, `meta.lineage` naming the parameters and `meta.declared_via = 'program_geometry'` (the relation is
  declared by the program's construction, not read off the stored geometry); (2) if no parameter lineage explains
  it, keep `seam_equal` (the program's literal declaration) with `meta.program_mismatch_mm` and
  `meta.intent_uncertain = True`, and `gen.data` **excludes** such relations from training targets (counted in the
  SFT stats) while SewCheck still evaluates them as declared; (3) the E0 taxonomy becomes A (stored geometry off
  the declaration by 0.5–3 mm), B1 (program-declared mismatch > 3 mm, resolved by lineage), B2 (harvest resolution
  error, now expected near zero), each with counts per family. Relation type is never chosen from the measured or
  the projected ratio alone.
- **Rationale**: the thesis is that the rules live in the program; when the program expresses a gather through tier
  widths instead of a ruffle coefficient, harvesting the width parameters is still harvesting the program. What the
  program does not express anywhere is not a label, and excluding it from targets is the only move that respects
  rule 1 without poisoning training.
- **Affected**: `sewable/harvest/hooks.py` (lineage on interface lengths), `reinstantiate.py`, `sewable/gen/data.py`
  (target filter), `docs/harvest.md`, `reports/e0_spike.md` (A / B1 / B2 table).
- **Verification**: SkirtLevels pilot garments get `gather` relations with lineage and residual < 0.5 mm on the stored
  geometry; the count of `intent_uncertain` relations and their share of training targets in the 6 Nov report;
  `grep` that no code path sets a relation type from a ratio.

---

# Review of the D-011..D-013 implementation (supervisor, 2026-10-30, after 45fe8cf)

D-012 and D-013 landed as specified (345 tests; B1 = 116 relations, 104 of them `design.levels-skirt.level_ruffle`,
98 % within 0.5 mm on stored geometry; lineage had to include ancestor components, and the FittedShirt 1.0194
factor shows why numeric matching without lineage is unsafe). Two corrections and one ruling follow.

## D-014 Uncertain-intent threshold is per pair at the T2 fail level; the 49 vertex-deviation garments are kept; inexact program mirrors are not constraints
- **Date**: 2026-10-30. Answers the executor's threshold question and re-reads the D-011 result.
- **Problem 1 (threshold)**: D-013 point (2) marked every relation on an interface with `|program_mismatch_mm| > 3 mm`
  as `intent_uncertain`. On the pilot that is 822 relations, 78 % from interfaces off by only 3–5 mm (waistband to
  torso, skirt to torso; median 3.36 mm on about 840 mm), and per pair 372 are within 0.5 mm, 208 within 0.5–3 mm,
  242 above 3 mm. Excluding them would remove most shirt waist and side seams from supervision although their
  declared intent (plain) is unambiguous.
- **Decision 1**: option (a). A relation is `intent_uncertain` only when its **per-pair residual on the stored
  geometry exceeds 3 mm** (the CONVENTIONS §4 plain fail level) **and** no program lineage explains the mismatch.
  Pairs within 3 mm keep their declared type as training targets and are counted as `ok` (≤ 0.5 mm) or family A
  (0.5–3 mm). `meta.program_mismatch_mm` stays on every relation for reporting. Framing for the paper: this is a
  **label-noise filter on supervision**, the relation type is never changed by it, SewCheck still evaluates the
  declared relation, and the filter's criterion is our own T2 fail threshold applied to the training data. Report
  the 242 (now `uncertain`) by garment family and seam role in the 6 Nov report; if a family dominates, look for the
  missing lineage (more B1) before accepting the exclusion. Target before the 20 Nov freeze: uncertain < 1 % of seam
  relations (now about 4 %). Also list what the 33 B2 (harvest resolution errors) are.
- **Problem 2 (D-011 reading)**: the executor kept the 49 quarantined because ease and gather distributions
  "differ". The reported numbers are the other way round: 49 garments ease p95 0.37 mm vs 15.75 mm in the 144,
  gather p95 8.8 mm vs 55.7 mm. The 49 are not worse on any edge-level type; the difference is composition (fewer
  gathered garments) and the 144's tails are program mismatches handled by D-013. D-011 said quarantine stays only
  if seam-type residuals are **worse**.
- **Decision 2**: the 49 are **kept** with `meta.reinstantiation = {match: false, vertex_dev_p95_mm}` (D-009), only
  the 7 topology-changed garments stay quarantined. `QUARANTINE_VERTEX_DEV` is set so that the test compares medians
  and p95 of the 49 against the 144 and quarantines only when the 49 are worse by more than 0.5 mm at p95 on
  `seam_equal`, `ease`, `gather`, `dart` or `dimension`. The 2,000-garment pilot already running is re-flagged
  post hoc (the executor confirmed flags can be recomputed from stored meta).
- **Problem 3 (inexact mirrors)**: the 27 mirror relations > 0.5 mm in the 49 fail in the re-run geometry too:
  the program mirrors the panel and then projects each side separately (sleeve caps). The final pattern is not
  declared symmetric by the program; a hard `mirror` constraint would make the solver "repair" ground truth by
  several millimetres.
- **Decision 3**: a harvested `mirror` whose residual in the **re-run** geometry exceeds 0.5 mm
  (`mirror_program_residual_mm`) is **removed from the relation set** (logged in `graph.meta.dropped_mirror_inexact`
  with the residual and the panels) in every garment, not only the 49; a mirror exact in the re-run but off in the
  stored data is kept and counted under family A. Compact-mirror mode leaves such panels explicit. The count of
  dropped mirrors per family goes into the harvest summary and the paper's dataset table.
- **Rationale**: (1) the intent of D-013 was to keep poisoned labels out of training, not to delete clear plain
  seams over a 0.4 % construction tolerance; (2) a separating test only justifies exclusion when it shows harm;
  (3) rules we harvest must be rules the program actually enforces on its output.
- **Affected**: `sewable/harvest/reinstantiate.py` (`intent_uncertain` criterion, `QUARANTINE_VERTEX_DEV`, mirror
  drop), `sewable/gen/data.py` (target filter unchanged in mechanism, new criterion), `docs/harvest.md`,
  `reports/e0_spike.md` taxonomy (ok / A / B1 / uncertain / B2 with the per-pair definition).
- **Verification**: pilot recount with the new criterion (expected uncertain ≈ 242); 49 garments present in shards
  with the flag; dropped-mirror count ≈ 27 on the 49 plus the 144's share; 2,000-garment pilot re-flagged before
  shards are built.
- **Correction (same day)**: the executor's table had its columns swapped; the 49 are in fact worse (after removing
  program-mismatch tails: seam_equal p95 1.70 vs 0.88 mm, ease 29.0 vs 0.33 mm, gather 4.12 vs 1.53 mm). Decision 2
  is **superseded by D-015**. Decisions 1 and 3 stand.

## D-015 Vertex-deviation garments are handled per relation, not quarantined as whole garments
- **Date**: 2026-10-30. Supersedes D-014 decision 2.
- **Problem**: with the corrected table the 49 vertex-deviation garments carry worse edge-level residuals on all
  three seam types, concentrated in `ease` (sleeve caps, where the re-run deviates). Two explanations remain:
  (i) the stored run's curve-projection optimiser converged elsewhere, so the stored sleeve violates the program's
  own declared ease by centimetres while every label points at the right edges; (ii) edge labels are misaligned.
  Topology is identical (panel names, edge counts, stitch set), and the damage is localised to the relation types
  touching the deviating panels, which fits (i). Quarantining whole garments discards their correct labels
  (`seam_equal` p95 1.70 mm, dart and dimension clean) and biases the dataset against sleeved garments (28 %).
- **Decision**: no garment-level quarantine for vertex deviation. These garments stay in the dataset with
  `meta.reinstantiation = {match: false, vertex_dev_p95_mm}`, and every relation goes through the **same per-pair
  filter as D-014 decision 1**: residual on stored geometry > 3 mm without lineage → `intent_uncertain`, excluded
  from training targets, still evaluated by SewCheck. The D-014 p95 comparison (49 vs 144, per type, with and
  without program-mismatch tails) stays in `harvest_summary.json` as a **diagnostic**, not a trigger. Separating
  test for (i) vs (ii), on the 200 and again on the 2,000: the `intent_uncertain` relations of the deviation
  garments must concentrate on relations incident to the deviating panels (sleeves and the panels stitched to them,
  identified by per-panel vertex deviation). If uncertain relations spread to seams between non-deviating panels,
  that is misalignment and those garments are quarantined (`reason: label_misaligned`). The 7 topology-changed
  garments stay quarantined.
- **Rationale**: one mechanism for one problem. Bad supervision is removed where it is, good supervision is kept,
  the garment remains usable ground truth for fidelity and for the GT-projected arm, and the uncertain share per
  family is the honest number for the paper.
- **Affected**: `sewable/harvest/reinstantiate.py` (`QUARANTINE_VERTEX_DEV` off; per-panel deviation recorded;
  misalignment test), `harvest_summary.json` (diagnostic table, uncertain-by-incidence counts), `docs/harvest.md`.
- **Verification**: on the 200, uncertain relations in the 49 listed by incidence (deviating-panel vs other);
  shards contain the 49; the 2,000-garment pilot reports the same split. Supervisor acknowledges that D-014
  decision 2 was built on the mislabelled table and should have been checked against the sleeve-deviation finding.
