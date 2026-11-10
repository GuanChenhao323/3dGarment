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
- **Outcome (2,000-garment pilot, same day)**: misalignment test negative (4.47 % vs 4.18 %, trigger 2×); 58
  quarantined, all topology changes; 692 inexact program mirrors removed; uncertain = 3.3 % of training targets.

## D-016 Random bodies are shared across designs: random-body garments train only, test and validation are neutral-body, plus a small body-held-out probe
- **Date**: 2026-10-30. Answers the executor's split question; amends the body assumption in D-008.
- **Problem**: GCD `random_body` garments draw their body from the 5,000-body archive, so one body serves about 11
  garments at full scale; the pilot shows `body_overlap = 19`. D-008 assumed per-garment bodies. CONVENTIONS §6
  requires splits by design id **and** body id. Splitting bodies as well (option a) leaves about 5 % of random-body
  garments in val/test; accepting the overlap (option c) breaks §6.
- **Decision**: option (b) as the main split, with one addition.
  1. **Main split**: validation and test contain `default_body` garments only (the neutral body is shared and
     exempt under §6, so body overlap is 0 by construction). `random_body` garments of a **training** design go to
     training; `random_body` garments of a validation or test design are **dropped** (never moved to training, that
     would be a design leak). Random-body designs absent from the official split file go to training only.
  2. **Body-held-out probe** (secondary, descriptive): map every random-body measurement yaml to its archive id
     (`00000`–`04999`, exact match on values; replaces the hash as `body_id`), pick 5 % of archive bodies by
     sha1(seed:body_id) as held out, remove every random-body garment with a held-out body from training, and keep
     those whose design is in validation or test as the `body_heldout` probe set (expected about 0.25 % of random-body
     garments, roughly 100–150 at full scale). It is reported in E1 as a body-generalisation probe with Wilson
     intervals, never as the primary endpoint.
  3. CONVENTIONS §6 gets one sentence: random-body garments appear in training only, except the body-held-out probe;
     test and validation are neutral-body, exactly as the official GCD split and every published baseline.
- **Rationale**: the official split lists `default_body` paths only, so AIpparel, SewingLDM, GarmentX and
  ChatGarment were all evaluated on neutral-body test garments; (b) is the only option that is §6-clean, keeps all
  random-body training data for design diversity, and matches the published protocol. The probe answers the body
  question honestly at the scale the data allows.
- **Affected**: `sewable/harvest/dataset.py` (`official_deleaked` body rule, `body_heldout` set, archive-id
  mapping), `docs/data_audit.md` §1 (body-id TODO closed), `CONVENTIONS.md` §6 (one sentence, via this entry),
  `docs/eval.md` E1 (probe row).
- **Verification**: `design_overlap = body_overlap = 0` on the main split; probe set size and body count reported;
  no random-body garment of a val/test design appears in any training shard (explicit check in
  `check_split_hygiene`).

## Note on the pilot training size (supervisor, 2026-10-30)
The three 4B runs now training use 1,461 geo2con samples (one batch, half of the random-body garments outside the
official split). This is a smoke signal, not the gate: the D-002 recall numbers for 13 Nov must come from the
planned 10k-garment data. Harvest 2–3 further complete batches now (about 20k garments, roughly 2 h on 24 cores),
rebuild the SFT data, retrain the three pilots. The full harvest (about 500 core-hours) waits for the lead's
announcement in the server group, which is a user action listed in the user-facing summary. The one garment that
errored out of 2,000 is to be diagnosed and reported.

---

# Review of the 2,000-garment E0 interim (supervisor, 2026-10-30, after a0940b0)

Body-archive mapping worked (1,000 random bodies hit unique archive ids at 4 decimals), so the D-016 probe is
feasible. Coverage 1.000. GT declared-intent fail fraction 0.038, so the relative census gate needs a free-form arm
at >= 0.114. Taxonomy on 61,400 relations: ok 83.4 %, A 10.6 %, B1 1.2 %, uncertain 4.3 %, B2 0.5 %. Two rulings
and one correction of the freeze criteria follow.

## D-017 Uncertain-intent filter keeps declarations the stored geometry still makes plausible; body-derived imprecision is family A, not ease; freeze criteria restated
- **Date**: 2026-10-30.
- **Problem**: 42 % of the 2,531 uncertain relations are shirt front/back side seams whose lengths the program
  builds from different body measurements, giving a constant mismatch of about 1.9 % (7–8 mm on a 400 mm seam). No
  design parameter explains it, so D-013/D-014 drop them from supervision. But the declared intent (plain) is the
  correct tailoring intent for a side seam; the geometry is off by construction imprecision, exactly the situation the
  method is built for (the VLM draws roughly and declares the rule, the solver owns the numbers). Dropping these
  teaches the generator nothing about the most common seam in the dataset. The executor's alternative, taking body
  measurements as lineage and emitting `ease(r_max ≈ 0.019)`, would turn an artefact into a declared intent.
- **Decision**:
  1. The filter asks whether the **declared relation is still plausible on the stored geometry**, using the
     CONVENTIONS §4 bands and no new constants: a declared `seam_equal` or `ease` stays a training target when
     long/short <= 1 + `EASE_LOOSE` (1.08); a declared `gather(r)` stays when |measured r − r| <= 0.05 (the T2 warn
     tolerance). Otherwise, and only when no program lineage explains the ratio, the relation is `intent_uncertain`.
     The relation type is never changed by this step; SewCheck evaluates the declaration as before. Framing: supervision
     keeps the program's declaration when the stored geometry is within the loose band of that declaration (plausible
     declaration, imprecise construction) and drops it when the geometry is beyond any plain/ease reading of the
     declaration and no program parameter explains it.
  2. Body-measurement-derived mismatches are **family A** ("construction imprecision from body-derived lengths"),
     reported per family and seam role in the dataset table. They are never emitted as `ease`.
  3. **Freeze criteria restated** (replace D-007 point 4): (i) harvested coverage >= 0.90 (met, 1.000);
     (ii) **B2** (harvest resolution error, program mismatch 0 but our residual > 3 mm) < 0.5 % of seam relations,
     currently 0.5 % and to be fixed (two-sided ruffle sections); (iii) warning coincidence computed at **matched
     thresholds**: our per-interface residual > 3 mm vs pygarment's own warning (which fires above 3 mm), precision
     and recall >= 0.95 after excluding B2 (the reported 0.54 precision at 0.5 mm compares unlike thresholds);
     (iv) uncertain < 1 % of seam relations after point 1 (expected: the 1,066 side seams and most skirt sides and
     cuff gathers return to supervision). Family-A share is a reported number with no threshold.
- **Rationale**: the filter exists to keep wrong intents out of training, not to remove correct intents over
  imprecise geometry; the §4 bands are already the project's definition of what a declaration can tolerate.
- **Affected**: `sewable/harvest/reinstantiate.py` (filter criterion), `sewable/gen/data.py` (unchanged mechanism),
  `sewable/eval/protocols.py` (freeze criteria block, matched-threshold coincidence), `docs/harvest.md`,
  `reports/e0_spike.md`.
- **Verification**: recount on the 2,000: uncertain < 1 %, the side seams listed under family A; coincidence
  precision/recall at 3 mm; B2 count after the ruffle-section fix.
- **Amendment (same day, B2 definition)**: the executor verified on rand_2OPP4EQLWG that the per-edge ruffle
  ratios equal the program's own pairing ratios to three decimals and that the B2 residuals (23.25 / 20.13 mm) equal
  the stored-run drift of `wb_front` / `wb_back`. So most B2 is stored-run drift on D-015 garments, not parsing.
  **B2 is redefined** as a relation with per-pair residual > 3 mm whose program mismatch is <= 3 mm **and** whose
  two edges have stored and re-run arc lengths agreeing within 0.5 mm each (edge-level, stricter than "no panel
  deviation": a matched garment can still drift a few millimetres on a long gathered edge). Only then is the label
  itself wrong. Residuals on edges that drifted between stored and re-run geometry are family A, subclass
  "stored-run drift", and pass through the D-017 plausibility filter like everything else. Both the old and the new
  B2 count are reported once; the freeze criterion (ii) uses the new one. The two-sided ruffle-section fix is
  dropped from the plan unless the new B2 still shows such cases.

## D-018 Loader extent upper bound raised to 5,000 mm
- **Date**: 2026-10-30. Answers the UnitError question (rand_BC8PYBM7KO, `skirt_front_4` 3,164 mm wide, a heavily
  gathered bottom tier of a SkirtLevels skirt).
- **Decision**: option (a), via `docs/CORE_CHANGE_REQUESTS.md`: upper bound 5,000 mm. In addition the loader gets a
  garment-level sanity check, median panel extent within 100–1,500 mm (configurable), because the per-panel
  bound alone never caught a ×10 error on a 300 mm panel (3,000 mm passes today); the median check does. Rejecting
  such garments (b) would systematically remove the widest tiered skirts, which are exactly the gather-rich cases.
- **Affected**: `sewable/core/pattern.py` (`UnitError` bounds, median check), CONVENTIONS §1 (numbers),
  `docs/pipeline.md` D1 (same check in `normalise`).
- **Verification**: the garment loads; the 2,000-garment GT census becomes 2,000/2,000; unit tests for ×10 and ×25.4
  on a synthetic garment still raise.

## Supervisor review of the batch 0–2 harvest (2026-10-30, 20,075 garments)
- Numbers: 39 errors (0.19 %) and 643 quarantined (3.2 %, pilot was 58/2,000 = 2.9 %) are consistent with the
  2,000-garment pilot. All 39 errors are the D-018 garment-median check, so the harvest itself produced no new
  failure family.
- Misalignment test (D-015), corrected 2026-10-30 (the report's pairs were unlabelled and read the wrong way round):
  the first figure of each pair is the MATCHED group, the second the vertex-deviation group, so the deviation group
  fails 0.35–0.6 pp LESS often in every batch (3.34 vs 3.93, 3.43 vs 3.78, 3.55 vs 4.01). There is no excess,
  "negative" is accurate, and D-015 holds. By type the deviation group is lower for seam_equal in all batches
  (1.97/2.29, 2.10/2.36, 1.88/2.31), lower or equal for gather, equal for ease in batches 0 and 1; the one exception
  is ease in batch 2 (13.6 vs 10.0 %, 361/2,661 vs 1,086/10,856), which the status report lists by garment family.

## D-019 Garment-median extent is a sanity bound, not a unit detector; unit detection moves to batch level
- **Date**: 2026-10-30. Answers the D-018 question: the median bound 100–1,500 mm rejects 39 real garments,
  25 with a median panel extent of 74–100 mm (many small panels) and 14 with 1,528–1,716 mm (long garments).
- **Problem**: the observed range of per-garment medians, 74–1,716 mm, spans a factor of 23. No per-garment bound can
  therefore separate a ×10 or ÷10 mistake from a real garment: a 74 mm garment read ×10 lands at 740 mm, a 1,700 mm
  garment read ÷10 lands at 170 mm, both inside any bound that admits the real data. The claim that a ×10 mistake
  always lands at ≥ 3,000 or ≤ 30 mm holds only for garments whose true median is above 300 mm, which is not the
  tail that triggered this question. The realistic unit failure is not per garment anyway: `units_in_meter` is a
  per-file field, so a mistake hits every garment of a source directory at once.
- **Options**: (a) widen the per-garment bound to 40–3,000 mm and keep calling it a unit check; (b) option (a) plus a
  batch-level check on the median of per-garment medians per input directory; (c) drop the garment-median check.
- **Decision**: option (b).
  1. `MIN_MEDIAN_EXTENT_MM = 40`, `MAX_MEDIAN_EXTENT_MM = 3000`. The docstring and CONVENTIONS §1 state that this
     is a sanity bound that catches gross corruption, not a unit detector.
  2. Harvest and `eval_e0` add a batch-level unit check: for each input directory (GCD batch) the median over
     garments of the per-garment median extent must lie in 200–1,000 mm, otherwise the whole directory is
     rejected with `UnitError`. The observed value is printed in the harvest summary. Expected value from the pilot
     is to be reported; a directory read ×10 lands at ≥ 2,000 mm, ÷10 at ≤ 100 mm, ×25.4 at ≥ 5,000 mm, all outside.
  3. Garments whose median lies outside the old 100–1,500 mm band are not rejected but carry an `extent_tail`
     flag in the harvest record, so the tail (expected about 0.2 %) can be reported and checked for type bias.
  4. The 39 directories are re-harvested and merged into the shards. If the 20k LoRA pilot has already started on
     shards without them, it continues, and the status report says so; the next shard rebuild includes them.
  5. Spot check for the report: list the panel extents of rand_07JYAR0G1P (79 mm) and rand_SUL9CEVVJM (1,712 mm)
     against pygarment's own panel objects, one line each, to confirm the medians are real and not a loader artefact.
- **Affected**: `sewable/core/pattern.py` (constants, docstring; CR-002 amendment, no interface change),
  `sewable/harvest` (batch-level check, `extent_tail` flag), `scripts/eval_e0.py` summary, CONVENTIONS §1,
  `docs/pipeline.md` D1 (same bounds in `normalise`).
- **Verification**: the 39 garments load; batches 0–2 pass the batch-level check with the observed value in the
  summary; a synthetic directory read ×10 and one read ×25.4 raise `UnitError` at batch level; unit tests for the
  per-garment ×10 and ×25.4 cases are rewritten against the new bounds (a 300 mm synthetic garment ×10 = 3,000 mm
  is now exactly at the bound, so the test garment must have a median ≥ 400 mm).

## Supervisor review of the D-019 implementation and the 20k shards (2026-10-30, commits 7d020b1, fa39033)
- Numbers are credible: batch medians 438.9 / 440.0 / 440.5 mm (p01–p99 about 180–1,090 mm) sit mid-band, the
  spot checks on rand_07JYAR0G1P and rand_SUL9CEVVJM agree with pygarment's own panels, the 39 tail garments are back
  with 0 errors. No decision needed; four follow-ups go into the 6 Nov report.
  1. The 39 were re-harvested as a selected tail directory whose own batch check fails at about 94 mm, and the shards
     use the index that was written before the `UnitError`. That is correct for a selected set but it is a silent
     bypass. The harvest gets an explicit `--selected-subset` flag that records `batch_unit_check: skipped
     (selected subset)` in the summary instead of raising, and the batch check otherwise stays fatal. The tail run
     is re-labelled that way.
  2. Accounting line from 20,075 harvested garments to 16,605 shard samples: errors (0 after re-harvest), 643
     quarantined, the D-016 drop of random-body garments whose design is in val or test, and anything else, each
     with a count that sums exactly. The same for SFT val 502 vs shard val 509 and test 482 vs 486.
  3. Uncertain relations are 21,842, about 3.5 % of all target constraints. D-017 (iv) expects uncertain < 1 % of
     seam relations after the plausibility filter. Report the uncertain share with the seam-relation denominator on
     the 20k, by relation type and by garment family, next to the 2,000-garment recount. If it is still above 1 %
     the recount decides whether the remaining cases are label noise or a filter gap, not a silent exclusion.
  4. Misalignment excess by relation type, as already planned.
- Iron rules: uncertain relations are excluded from training targets only and are still checked by SewCheck, so rule
  1 holds; the geometry-only base arm (D-010) trains on the same split.

## D-020 Credibility filter tests the declared factor, with an absolute tolerance; program mismatches without lineage become their own category and are never relabelled from measured ratios
- **Date**: 2026-10-30. Answers the 20k uncertain breakdown: 26,632 of 583,145 seam relations (4.57 %) carry
  `intent_uncertain`, against the D-017 (iv) target of < 1 %. By cause: 14,440 (2.48 pp) program interfaces that
  mismatch by > 3 mm with no design-parameter lineage; 4,401 (0.75 pp) stored-run drift, 3,980 of them gathers;
  7,791 (1.34 pp) residual where the program agrees and the edges kept their length.
- **Root cause of the residual, verified by the executor on batch 0**: a filter gap, not label noise.
  `declaration_credible` tests ease and seam_equal with a fixed band around 1 (long/short ≤ 1.08) and only gather
  against its declared factor. Ease declared at 1.085–1.094 with a stored ratio of 1.081–1.098 therefore fails
  although the declaration fits (1,103 cases, skirt or pants to waistband). Tiny edges (btorso|ftorso, median 3.5 mm;
  sleeve_b|ftorso, 6 mm) fail the ratio test with |ΔL| ≤ 3 mm (1,204 seam_equal, 272 gather).
- **Options**: (a) credible when |la − r·lb| ≤ 3 mm against the declared factor r, pygarment's own warning
  tolerance; (b) credible when the measured ratio lies within the band around the DECLARED factor; (c) both, either
  suffices.
- **Decision part 1**: option (c). For seam_equal r = 1, for ease and gather r is the declared factor. The band is
  the existing one per type (seam_equal 0.08 as D-017 fixed it for body-derived side seams, ease and gather
  ±0.05 around r, the D-017 gather tolerance). The absolute test is |la − r·lb| ≤ 3 mm. This tests whether the
  declaration fits the geometry; it never chooses r from the geometry, so rule 1 holds. Expected effect: the 1.34 pp
  residual goes to about zero.
- **Decision part 2, the 2.48 pp program mismatches without lineage**: they leave the `uncertain` bucket and become
  a named taxonomy category `program_mismatch_unexplained` (residual > 3 mm, re-run program mismatches by > 3 mm
  on its own interface objects, no lineage). They are a property of GarmentCodeData, not of our harvest: the program
  sews unequal edges without declaring a factor. They are reported as such in the GT census (they are GT fails),
  stay in SewCheck, and are excluded from training targets for the E0 pilot runs already running. The proposal to
  carry them as ease or gather with r equal to the projected ratio is rejected: that reads intent off a measured
  length ratio, which is exactly what rule 1 forbids, and a reviewer would see it. The admissible alternative is to
  carry them with the intent the program declared (seam_equal, or the declared ruffle) and let the solver project
  the geometry, which is the method's own story. Whether the generator trains on them is decided at the 20 Nov
  vocabulary freeze from one ablation (targets with and without this category, constraint P/R on val); the
  dataset config gets a switch `include_program_mismatch_unexplained`, default false until then.
- **Decision part 3, freeze criterion (iv) restated**: "uncertain (residual after D-020 part 1) < 1 % of seam
  relations". `program_mismatch_unexplained` and `drift` are reported as their own rows with no threshold; drift
  stays under family A in the paper table.
- **Affected**: `sewable/harvest/reinstantiate.py` (`declaration_credible`, taxonomy labels), `docs/harvest.md`,
  `configs/harvest.yaml` (switch), the 2,000 recount and the 20k uncertain table.
- **Verification**: re-flag the 20k harvest (idempotent filter) and report uncertain by cause again; residual < 1 %;
  the batch-0 examples (ease 1.089 at 1.085, btorso|ftorso 3.5 mm edges) pass; a declared ease 1.09 on edges
  measuring 1.20 still fails; unit tests for both tests and the category label.

## D-021 Default-body garments of designs absent from the official split file go to train
- **Date**: 2026-10-30. From the 20k accounting: 1,462 garments were dropped because their design id is in neither
  official list, while unlisted random-body designs already go to train (D-016).
- **Decision**: unlisted default-body designs are assigned to train as well, flagged `split_source: unlisted_design`,
  never to val or test. Leakage is impossible by construction because the official test list does not contain them,
  and val is carved from the official train list only. The executor reports why they are unlisted (one line, e.g.
  designs the GCD authors filtered after simulation) and their count by garment family, so the paper can state it.
- **Affected**: `sewable/harvest/dataset.py` (`not_official` branch), `docs/harvest.md`, shard manifest.
- **Verification**: shard count rises by about 1,462 minus any quarantined overlap; leak_check still empty; design and
  body overlap still 0.

- Open question for the report, no decision yet: 431 random-body garments of a held-out body were dropped while the
  probe split holds 52. State the rule that separates the two (presumably the probe keeps only held-out-body
  garments whose design is in train, so that body is the only novelty), and whether the 431 could instead be kept.

## Supervisor review of the D-020 recount (2026-10-30, commits 9531fd0, de8a24c)
- Numbers check: both taxonomy columns sum to 100 % within rounding; the garment accounting 20,075 − 654 − 931 − 431
  = 18,059 is exact; the four freeze criteria pass on the 2,000 and on the 20k with wide margin (B2 0.10–0.12 % vs
  0.5 %, residual uncertain 0.02–0.04 % vs 1 %, warning coincidence P 0.991–0.998, R ≥ 0.9999). The old D-013 B2 of
  about 4.8 % was almost entirely program mismatch and drift, which confirms the D-017 redefinition.
- Headline data property for the paper: 2.6 % of GarmentCodeData seam relations are sewn by the program itself with a
  > 3 mm mismatch and no declared factor, concentrated in pants (7–10 %) and many-panel skirts (13 %). This is the
  "even programmatic ground truth is not sewable by construction" point, and it must be stated with these numbers.
- For the report: one line reconciling the GT census (frac_fail_declared 3.82 %, plain > 3 mm 3.87 % on the 2,000)
  with the taxonomy classes above 3 mm (program_mismatch_unexplained 2.48 % + B2 0.12 % + residual 0.02 % + whatever
  else), so that the two headline numbers are seen to come from the same relations.
- Unlisted designs (D-021): 14.6 % of default-body garments are absent from the official lists, rising to 19–42 % for
  shirt-only and shirt + waistband designs, with complete output folders. The post-simulation filter is a plausible
  but unconfirmed explanation; the paper states only the fact (training uses GCD garments absent from the official
  lists, val and test are official-listed neutral-body garments) and the share by family.
- The three 4B pilots train on D-019 targets, which lack the about 1.3 pp of relations D-020 now accepts. They are
  not restarted. The E0 pilot recall is scored against the D-019 target definition the models were trained on
  (frozen SFT data), with the D-020 definition reported as a secondary number.
- Mirror-asymmetry count reads 0 because `relation_residual` skips mirrors; fixed before the report, as announced.

## D-022 Misalignment test: specific signal, pooled over batches, with a systematic-rate floor
- **Date**: 2026-10-30. Under the narrower D-020 definition the D-015 test flips in batch 0 only: residual non-fitting
  declarations 20/45,190 (0.044 %) in deviating garments vs 22/125,573 (0.018 %) in matched ones, ratio 2.5, 11
  garments quarantined; batches 1 and 2 give ratios 1.7 and 1.0. Pooled 70 observed vs 44.7 expected (Poisson
  p = 0.0003).
- **Analysis**: the residual class is the right quantity. It is the only class that means "the declaration fits
  neither the stored geometry nor any explanation", which is what a constraint attached to the wrong edges looks
  like. Program mismatch is a property of the program and drift is a property of the re-run, so testing on all
  non-fitting declarations (executor options b and c) dilutes the signal with a 2.6 % class in which the deviating
  group is lower, and would mask any real misalignment. The pooled excess is statistically real but it is 70
  relations in 134,000, every one of them already excluded per relation by D-015 and D-020. The purpose of the test
  is to detect systematic misalignment that the per-relation filter cannot catch, which would show as a residual
  rate of whole percents, not 0.04 %.
- **Decision**: the test runs on the residual class, pooled over all harvested batches, and triggers garment
  quarantine only when all three hold: ratio ≥ 2, Poisson p < 0.01, and residual rate in the deviating group
  ≥ 0.5 % of its seam relations. Under this rule nothing triggers now, the 11 garments return, and the report states
  the pooled excess (70 vs 44.7, p = 0.0003) as a small, significant, fully filtered effect. Per-batch numbers are
  still printed.
- **Affected**: `sewable/harvest/reinstantiate.py` (`misalignment_test`, constants), `docs/harvest.md`, shard count.
- **Verification**: 643 quarantined again on the 20k; a synthetic batch with a 1 % residual rate in deviating
  garments at ratio 3 triggers; the current data does not.

## D-023 Second body probe: held-out body with a seen design
- **Date**: 2026-10-30. 431 random-body garments of held-out bodies whose design is in train are currently dropped;
  the existing probe (52 garments) holds held-out bodies of val/test designs, so it confounds body and design.
- **Decision**: keep the 431 as `probe/body_heldout_seen_design`, report-only like the first probe, never a gate,
  never in train. The first probe is renamed `body_heldout_unseen_design` so the two names say what differs. Both
  are evaluated with the same protocol as test and reported as one table in E2.
- **Affected**: `sewable/harvest/dataset.py` (`build_shards`, two lines), CONVENTIONS §6 wording, `docs/eval.md`.
- **Verification**: shards 18,059 + 431 (+ the 11 from D-022) with leak_check empty and overlaps 0; no probe id in
  train.

## Supervisor review of the census reconciliation (2026-10-30)
- D-022 and D-023 are implemented as ruled; pooled test 70 vs 46.1 expected, ratio 1.52, p = 6.4e-4, deviating rate
  0.052 %, no trigger; 643 quarantined; shards 18,498 with two probes, leak_check empty. Accepted.
- The GT census fails (2,322 of 60,843 stitches, 3.82 %) decompose as A_body 1.75 pp, program_mismatch_unexplained
  1.41 pp, ok 0.48 pp, A_drift 0.10 pp, B1 0.04 pp, B2 0.015 pp, A 0.015 pp, residual 0.01 pp. The 0.48 pp of
  "ok" fails are a rule mismatch inside our own code, ruled below (D-024).

## D-024 The census grades every stitch against its declared relation in millimetres; the paper's GCD mismatch number is measured on the shipped pattern
- **Date**: 2026-10-30.
- **Problem 1**: the census (`sewable/eval/sewability.py`) fails an ease when the measured ratio exceeds the fixed
  textbook band 0.08 even if the declared r_max allows it or the excess is a fraction of a millimetre, and fails a
  gather when the ratio is below 1.10 regardless of the declared r, so a gather declared exactly 1.10 and measured
  1.0999 fails with a 0.05 mm residual. 293 stitches (0.48 pp) whose relation residual is within 0.5 mm therefore
  count as GT fails. SewCheck T2 already grades ease in millimetres against the declared bound, but grades gather in
  ratio units (0.05 of r), which on a 300 mm edge is 15 mm and far looser than the plain 3 mm.
- **Decision 1**: one grading rule for all three intents, in millimetres, on the declared relation. The residual is
  the relation residual already used by the taxonomy: plain |La − Lb|, ease max(0, La − (1 + r_max) Lb, Lb − La),
  gather |La − r Lb|. Pass, warn and fail at the plain thresholds of CONVENTIONS §4 (1 mm, 3 mm), not 0.5 mm as first written here. The census drops the
  ratio-based ease and gather statuses; SewCheck T2 grades gather by the same millimetre residual and keeps the ratio
  difference as an informational field (`gather_policy: mm`, default; the old ratio grading stays selectable for
  comparison). GATHER_MIN 1.10 remains a schema rule on the declaration (a gather below 1.10 is not a valid
  declaration), not a geometry test, and EASE_LOOSE 0.08 keeps exactly three roles: the T2 declaration warning, the
  D-020 seam_equal plausibility band and the 1.08–1.10 "unexplainable" statistic. The vocabulary boundary between
  ease and gather is thereby one constant across harvest, schema and check, confirmed for the 20 Nov freeze.
  Rule 1 is untouched: the intent and its parameter stay declared; only the pass/fail arithmetic changes.
- **Consequence**: the GT fail rate on the 2,000 drops to about 3.34 %, the D-003 relative gate for the free-form arm
  becomes about 10.0 % (3 × GT, floor 0.10), and the same rule applies to every arm. The report states the number
  before and after once.
- **Problem 2, the paper number**: "8.0 % of GCD seam relations are sewn with > 3 mm interface mismatch and no
  declared factor" adds all of A_body (5.38 %) to program_mismatch_unexplained (2.61 %). But only 1.75 of the 5.35 pp
  A_body relations fail at 3 mm on the stored pattern, while A_body is defined by a program-side mismatch > 3 mm.
  Those two facts are only compatible if `program_mismatch_mm` is measured on something other than the two edges of
  the relation (interface sums, multi-section ruffles) or the stored and re-run geometries differ by more than the
  drift tolerance. The executor states the definition of `program_mismatch_mm` and explains the 3.6 pp gap before any
  8 % figure is used anywhere.
- **Decision 2**: the paper measures GCD's own sewability on the shipped pattern, because that is what a user
  downloads: "x % of GarmentCodeData stitches have a declared relation residual above 3 mm on the published
  pattern, y pp of which with no declared factor in the program (A_body + program_mismatch_unexplained), z pp of
  which beyond the plausibility band of their declared intent (program_mismatch_unexplained)". On the 2,000 these are
  about 3.3 / 3.2 / 1.4; the 20k values go into the report. The program-side mismatch share is a footnote once its
  definition is clear, never the headline.
- **Affected**: `sewable/eval/sewability.py` (status rule), `sewable/check/t2_seams.py` and `check/config.py`
  (gather grading, policy field), `docs/check.md` §4, `docs/eval.md` E0/E3 census text, `reports/e0_spike.md`.
- **Verification**: the 293 "ok" fails become pass or warn; no stitch changes status in the other direction except
  gathers whose millimetre residual exceeds 3 mm (count reported); SewCheck unit tests updated for both gather
  policies; census and taxonomy fail counts agree on the same relations (same residual function).

## Supervisor review of the D-024 outcome (2026-10-30, commit 19bcaf6)
- The 1 mm pass threshold is confirmed (CONVENTIONS §4); the 0.5 mm in the first D-024 text was my error and is
  corrected in place. `frac_fail_declared` depends only on the 3 mm boundary.
- The GT fail rate on the 2,000 rose from 3.82 % to 4.83 % instead of falling: the 293 false fails left, but 915
  gathers whose |La − r Lb| exceeds 3 mm now fail, 692 of them program_mismatch_unexplained. Census and taxonomy
  now agree relation by relation (every B2 and residual relation fails, no ok relation fails).
- A_body gap explained and accepted: `program_mismatch_mm` is pygarment's interface-level check, the difference of
  the two interfaces' projected lengths (sum over the rule's edges of length / ruffle coefficient), copied onto every
  edge pair of the rule. A relation can sit on a mismatching interface while its own pair stays within 3 mm; 2,159 of
  the 2,161 such A_body relations are in multi-pair rules. Footnote wording as proposed; the 8 % figure is dropped.

## D-025 Seam relations are graded on the sewn seam line; ease is credible as an interval
- **Date**: 2026-10-30.
- **Problem 1**: `relation_residual` measures gather as |La − r Lb| in units of the long (gathered) edge. The seam is
  sewn at the short side after gathering, and pygarment's own check projects each edge by its ruffle coefficient
  before comparing. A 6 mm excess on a 450 mm edge gathered 1.5× is a 4 mm mismatch at the needle, not 6 mm.
  Measuring in long-side units inflates gather residuals by the factor r (1.1 to 3) relative to plain seams and to
  pygarment's 3 mm tolerance, which is the main reason gathers went from 218 to 1,038 fails under D-024.
- **Decision 1**: every seam relation is graded by its residual on the seam line, the length both sides have once the
  declared relation is applied: plain |La − Lb|; ease max(0, La / (1 + r_max) − Lb, Lb − La); gather |La / r − Lb|.
  Thresholds stay 1 mm pass, 3 mm warn, above 3 mm fail. The same function serves the census, the taxonomy and
  SewCheck T2 (`gather_policy: mm` means this), so D-024's "one rule" now also means one unit. The constraint
  semantics in core are unchanged (gather is still len(long) = r len(short) and the solver still drives it to 0.1 mm);
  only the evaluation unit moves to where the seam is sewn. The D-020 absolute test uses the same seam-line residual.
- **Problem 2**: ease is an interval, len(short) ≤ len(long) ≤ (1 + r_max) len(short), but the D-020 credibility test
  uses the point r = 1 + r_max, so 33 eases with zero inequality residual are classed program_mismatch_unexplained.
- **Decision 2**: for ease the credibility test is the interval test: credible when the seam-line inequality residual
  is ≤ 3 mm, or when La / Lb lies in [1 − 0.05, 1 + r_max + 0.05]. Gather keeps the point test around r, seam_equal
  the 0.08 band. The 33 move to ok or A_body according to their residual.
- **Consequences**: taxonomy, freeze criteria, GT fail rate and the D-003 free-form requirement are recomputed once
  more on the 2,000 and the 20k (minutes, re-flag plus census). The report shows the three states, D-017 rule,
  D-024 long-side, D-025 seam-line, in one table, then uses D-025 everywhere. The pilot GT definitions (frozen
  D-019 targets primary, D-020 secondary) are unaffected because they are target sets, not gradings.
- **Affected**: `sewable/eval/sewability.py` (`relation_residual`, census), `sewable/harvest/reinstantiate.py`
  (`declaration_credible`, absolute test and ease interval), `sewable/check/t2_seams.py` (gather and ease residual
  units), CONVENTIONS §4 wording, `docs/check.md`, `docs/eval.md`.
- **Verification**: a gather with La = 456, Lb = 300, r = 1.5 has residual 4 mm (warn → fail boundary case as
  intended), not 6; plain residuals unchanged; the 33 eases leave program_mismatch_unexplained; census and taxonomy
  still agree relation by relation; unit tests for all three residuals in both orientations.

## Supervisor acceptance of the D-025 recount (2026-10-30, code b1b78ba)
- Both taxonomy columns sum to 100 % within rounding; x = 2,715 / 60,843 = 4.46 % and 27,384 / 577,273 = 4.74 %
  reproduce; the D-003 requirements 13.4 % and 14.2 % are 3x. Census and taxonomy agree stitch by stitch (every
  program_mismatch_unexplained, B2 and residual relation fails, no ok relation fails, plain unchanged at 1,774).
  All four freeze criteria hold under D-017, D-024 and D-025 on both sets. D-025 is the grading for everything from
  here on, and the three-state table is kept in the report as the record of how the numbers moved.
- Final data-line numbers for the 6 Nov report (20k, D-025): ok 83.90 %, A 6.22 %, A_body 5.16 %, A_drift 0.97 %,
  B1 1.27 %, program_mismatch_unexplained 2.44 %, uncertain 0.030 %, B2 0.023 %; GT stitches with a seam-line
  residual > 3 mm 4.74 %, of which 4.29 pp with no declared factor and 2.46 pp beyond the plausibility band; free-form
  census requirement 14.2 %. Pooled misalignment 61 vs 36.3 expected, ratio 1.68, p = 1.2e-4, below the 0.5 % floor.
- The 33-ease check against D-024 is not required; the drop of 111 program_mismatch_unexplained relations is the
  combined unit and interval effect and the remaining 73 eases all fail, which is consistent.
- Naming: the secondary pilot GT is the D-020 target set re-flagged under D-025, so it is called `gt_d025` in the E0
  outputs and the report, not `gt_d020`.

## Supervisor review of the step-250 diagnostics and step-500 evals (2026-10-31, code 5240e7f, worklog 3c6b880 / 5935566)
- Numbers credible: recall is on all 128 val records, unclean outputs are complete (0 hits of 4,096 tokens, max 2,756),
  the clean-subset P/R differs from the full set by at most 0.05, so there is no selection effect in the reported
  recall. Step 500 perturbed: micro R 0.846, macro5 R 0.760, both above the D-002 lines on val; the gate itself is
  measured on the 486 test garments after training.
- Gather (R 0.24, unchanged from step 250 to 500) is a ratio failure, not a detection failure: predicted count about
  equals GT count, 223 / 418 misses are type-correct with |Δr| beyond 0.10, |Δr| p50 0.37, p90 0.73. Ease misses are
  dominated by a type substitution (59 / 106 clean, 100 / 140 perturbed, type not yet split).
- Iron rule 2 reminder: the dominant unclean cause (a stitch with no seam relation, 37 and 41 of 128) and "edge
  already in another relation" are schema violations. They are correctly scored as misses in P/R, but any sewability
  or census figure computed on constrained predictions must count such a pattern as rejected, reported as a rejection
  rate beside the graded rate, never graded as if plain. D-026 below fixes this.

## D-026 Constrained predictions with a schema violation are rejected in sewability counts; gather and ease diagnostics before E0
- **Problem**: the E0 pilot now shows that a third of constrained predictions carry a stitch without a seam relation
  or an edge in two relations. P/R handles this (misses), but a sewability or census number on these predictions
  could silently grade the offending stitch as plain, which is exactly what iron rule 2 forbids.
- **Options**: (a) grade the pattern anyway with the unrelated stitch treated as plain; (b) reject the pattern at
  schema level and report the rejection rate separately; (c) drop the pattern from the denominator.
- **Decision**: (b). Wherever a sewability, census or SewCheck figure is computed on model output, a pattern with a
  stitch lacking a relation or an edge in two seam relations is a schema rejection. The report gives the rejection
  rate and the graded rate side by side with the same denominator. (a) violates iron rule 2, (c) hides the failure.
  Constraint P/R is unchanged.
- **Reason**: the paper's sewability claim rests on every stitch carrying one declared relation; a grading path that
  tolerates a missing declaration would make the metric unfalsifiable at exactly the place the method is weakest.
- **Diagnostics before E0, report only, no change to the running pilots or their configs**:
  1. ease d-category split by predicted type (expected: gather), and for those misses the fraction whose GT length
     ratio La/Lb lies in [1.10, 1 + r_max], i.e. is geometrically consistent with both declarations. If most are, the
     confusion is the underdetermination iron rule 1 describes, and the fix is context (panel role, garment family),
     not more training on geometry.
  2. gather ratio: scatter or binned table of predicted r against GT r on the 128; sign and size of the error as a
     function of GT r; whether predicted r collapses onto a few values; how r is serialised in the SFT targets
     (decimals, format); and the histogram of GT gather r in the training targets (number of distinct values, share of
     the top ten). If GT r is concentrated on a small set of design-parameter values, a quantised r vocabulary is a
     candidate for the 20 Nov vocabulary freeze and will be decided there, not now.
  3. the step-750 and final evals keep the per-type table and the clean-parse rate.
- **Affected**: `sewable/eval` (schema rejection path for predictions, if not already present), `sewable/gen/train.py`
  evaluation reporting; CONVENTIONS §4 gains one sentence on rejection versus grading for model output.
- **Verification**: a predicted pattern with one unrelated stitch counts as rejected and not as a plain pass; the
  rejection and graded rates share one denominator in the E0 outputs; the two diagnostics appear in the worklog
  before the E0 numbers are read.

## Supervisor review of the step-500 val diagnostics and the finished pilots (2026-10-31, worklog c2d378e)
- Numbers credible: the ease substitutions are all gather (31/31, 35/35) on pairs whose GT La/Lb (p50 1.045) lies
  where GT ease lies and far below GT gather (p10 1.132), so this is a type error of the model, not geometric
  ambiguity; the ease against seam_equal ambiguity I expected does not occur. Gather r is regressed towards the mean
  (corr 0.44 / 0.50, signed error −0.18 at r 1.5–1.75, −0.32 at 1.75–2.0, below −0.68 at r ≥ 2) and predicted r is
  coarser than GT (80 vs 165 distinct values). GT r equals the measured La/Lb within 0.003, which is expected: the
  program built the geometry from the declared coefficient, so on GCD the factor is recoverable from the geometry.
- Step 750, val: clean P/R 0.876/0.878, perturbed 0.863/0.862, gather R 0.37–0.40 (up from 0.24 at step 500), ease
  0.65–0.68, clean parse 0.773 both; geomonly 1/128 unparseable. All three pilots finished three epochs; test
  inference on 486 garments started 12:35 EDT, E0 expected 18:00–19:00 EDT.

## D-027 Gather r stays a declared, generated quantity; E0 unchanged; r error reported in seam-line mm; sub-floor gathers are D-026 rejections
- **Problem**: the model recovers the gather type but regresses r. Because GT r equals La/Lb on GCD, the executor asks
  whether r should be computed from the geometry at decode time (type-only declaration) instead of generated.
- **Options**: (a) keep r generated, tolerance 0.10 unchanged; (b) declare only the type and set r = La/Lb from the
  geometry at decode time; (c) keep (a) for E0 and report (b) as a secondary analysis, decide at 20 Nov.
- **Decision**: (a) for E0 and as the method. (b) is not admissible as a method, not even as a secondary analysis under
  the name "gather recall": a factor read from the geometry it is later graded against has zero residual by
  construction, so the gather relation stops constraining anything (the solver has nothing to drive, the census
  cannot fail a gather on free-form geometry) and the sewability claim becomes unfalsifiable for gathers. It is the
  magnitude form of what iron rule 1 forbids for the type. What (b) measures legitimately is type recall for gather,
  and that is reported as such, next to full gather recall, with no r assigned.
- **E0 is not changed after the fact**: tolerance 0.10 absolute, matching on ordered pairs, as frozen before training.
- **Report the r error in the paper's unit**: for every type-correct gather prediction, the seam-line residual on the
  GT geometry, |La / r_pred − Lb| in mm, with the fraction ≤ 3 mm (CONVENTIONS §4) beside the fraction within 0.10 in
  r. An r error of 0.3 at r = 2 on a 600 mm edge is about 50 mm at the needle, which is why the tolerance is not
  relaxed and a relative tolerance is not adopted.
- **Sub-floor gathers**: the model writes gather on pairs with La/Lb about 1.045. A gather with r < 1 + GATHER_MIN is a
  ConstraintError in core and the decoder drops it; the stitch is then without a relation and the pattern is a D-026
  rejection. The executor confirms this path on the val predictions and reports the r values written in the ease →
  gather cases (below or above the floor), and the rejection census counts the "gather below floor" reason
  separately so it is visible.
- **For the 20 Nov vocabulary freeze, candidates to be decided there with the ablation already planned**: (i) edge
  lengths of the two edges given to the model as text in the prompt, so r becomes a short arithmetic step rather than
  a perceptual estimate (input design, the declaration remains the model's output and is graded independently);
  (ii) r serialised as a separate token field after the type, so type and magnitude are decoded in two steps;
  (iii) the quantised r vocabulary, weakly supported by the near-continuous GT histogram. None of these touch E0.
- **Affected**: `docs/eval.md` and the 6 Nov report (type recall vs full recall for gather, r error in mm, sub-floor
  reason in the rejection census); no code interface change; `sewable/eval/sewability.py` rejection reasons gain one
  label if the floor is not already a distinct reason.
- **Verification**: a gather prediction with r = 1.05 on a val pair yields a rejected pattern with reason "gather below
  floor", not a graded plain stitch; the 6 Nov table shows gather type recall ≥ full gather recall on every eval; the
  seam-line mm column exists for gather r error.

## Supervisor review of the E0 results on the test split (2026-10-31, worklog 04ffbbd, outputs e0_pilot_d019 / e0_pilot_d025b)
- Numbers credible: final adapters, 482 test records (4 dropped at SFT build, to be stated with the reason), primary
  frozen D-019 targets. Micro R 0.879, macro5 R 0.789 (ease 0.592, gather 0.382, mirror 1.0, dart 1.0, dimension
  0.973), perturbed micro 0.872 / macro 0.787, trivial floor 0.583, harvest coverage 1.00, freeze criteria met.
  Secondary D-025 targets after the GT serialisation fix: micro 0.869, macro 0.780. Geometry-only census arm:
  transferred-intent fail fraction 0.174 over matched seams against the requirement 0.142 (20k GT) or 0.132
  (3 × 0.044 on the 2,430 census GT patterns, the D-007 definition); unverifiable share 0.306.
- Iron rules: the secondary GT was first compared as raw harvest graphs (names and rounding never match the
  serialised targets, dimension recall 0.0); rebuilt through the same serialisation as the predictions. This is an
  evaluation-pipeline bug, no method change, no DECISIONS entry beyond this line; the executor confirms that the
  D-025 GT on the 482 garments is a superset of the D-019 GT (adds 108 seam_equal, 66 gather, 82 ease, removes none).
- Gap to gate: D-002 double gate passed in the perturbed condition with margin (0.872 vs 0.80, 0.787 vs 0.60);
  D-010 geometry-only arm passes the relative census gate; no external baseline available (D-004 allows one arm).
  E0 verdict: GO, subject to D-028 below being applied in the report.
- Root causes separated: the constrained arm's weaknesses are (1) D-026 schema rejection 0.299 clean / 0.268
  perturbed of patterns, 0.037 / 0.035 of stitches, about four bare stitches per rejected pattern, no gather below
  floor; (2) gather full recall 0.38 with type recall 0.77, r error p50 9.9 mm at the needle, 0.27 within 3 mm;
  (3) ease recall 0.59, mostly written as gather. All three are reported, none is a gate.

## D-028 E0 report rules: perturbed-arm census is labelled by the geometry it grades on; the free-form census gate denominator is the matched seams, the unverifiable share is reported with both bounds
- **Problem 1**: the perturbed arm's census grades the declared relations on the perturbed input geometry (graded
  pass 0.004, plain > 3 mm 0.573), so it measures the injected noise, not the declarations.
- **Decision 1**: the E0 census gate is defined on the free-form arm only (D-003, D-007); the perturbed constrained
  arm's census is not a gate. The report shows (a) the census on the perturbed geometry, labelled as the sewability
  of the perturbed input pattern as shipped, and beside it (b) the same declared relations graded on the clean GT
  geometry, labelled as declaration agreement with the design geometry. (b) is the diagnostic of the declarations
  and is what the gather mm residual (point 4) uses for the perturbed arm. (c), grading after solver projection, is
  the solver v1 result of 4 Dec and is not computed at E0. Neither (a) nor (b) is called "the census" without its
  label. P/R is unaffected.
- **Problem 2**: the geometry-only arm has 30.6 % of seams with no matched GT seam. Counting them as non-failing
  would give about 0.12, below the requirement.
- **Decision 2**: D-003 already fixes the denominator: the gate uses number (2), the fail fraction over seams that
  match a GT seam and carry its declared relation; number (1), the unverifiable share, is reported beside it. An
  unmatched seam carries no declaration, so under iron rule 1 it cannot be graded and cannot be counted as a pass;
  counting it as non-failing would be inferring sewability from nothing. The gate stands at 0.174 ≥ 0.142. The
  report gives, in the same table, the unverifiable share 0.306 and the two bounds on the all-seam fail fraction
  (all unverifiable pass: about 0.12; all fail: about 0.43), and states that a 30.6 % unmatched share is itself a
  finding about the free-form arm: a third of its seams do not correspond to any seam of the design.
- **Accounting required in the report**: why 486 → 482 test records and 482 → 453 geometry-only records (which
  garments, by what rule at SFT build, whether the drop is length-related and therefore not random); how the 2,430
  census GT patterns are composed (2,000 sample plus which test garments); one-line definition of the trivial floor.
- **Affected**: `docs/eval.md` (census labels, bounds), `sewable/eval/protocols.py` (second grading geometry for a
  constrained arm, if not already a flag), the 6 Nov report.
- **Verification**: the perturbed arm appears twice with the two labels and identical P/R; the geometry-only row shows
  fail over matched, unverifiable share and both bounds; the three accountings reconcile to the shard counts.

## Supervisor acceptance of the 6 Nov report (2026-10-31, report fcf3adf)
- Like-for-like census check: GT fail fraction on the 452 garments the geometry-only arm covers is 0.0437, 3× = 0.131,
  below the arm's 0.174; the GO stands on the same set as well as on the 2,430 GT patterns (0.132) and the 20k
  requirement (0.142).
- D-002 judges GO on the clean condition (micro 0.879, macro5 0.789); the perturbed macro5 0.787 is above the 0.40
  weak-go line, so this is a full go and no perturbed-input curriculum is imposed on the 8B stage by this gate. The
  report adds that sentence.
- The report is the E0 record for the 13 Nov go/no-go. Open for 20 Nov: F1 gather r representation, F2 largest
  garments beyond the 4,000-token cap, F3 schema rejection rate (fixed stitch order or grammar-forced relations, both
  to be graded as declared and compared by ablation). Open on the lead's side: external baseline weights (AIpparel
  first), the full-harvest announcement.

## D-029 Training targets must satisfy iron rule 2; the schema-rejection rate is first treated as a data defect
- **Date**: 2026-11-01. Raised by the executor while drafting the F1–F3 plan; the full harvest is running (started
  01:42 EDT, code b091234, 33 batches, projection about 860 core-hours against the 500 estimate, lead informed).
- **Problem**: the D-019 SFT build dropped 21,842 seam relations (3.5 % of 622,810 target constraints) as
  intent_uncertain, and under the current switch default it drops program_mismatch_unexplained as well, while the
  stitch itself stays in the input. The training targets therefore contain stitches with no seam relation, although
  the system prompt and CONVENTIONS §8 say every stitch carries exactly one. The model's 3.7 % bare-stitch rate on
  test is of the same size as the excluded share, so the D-026 rejections (0.299 / 0.268 of patterns) are probably
  learned from the targets, not a decoding failure. The frozen evaluation targets have the same bare stitches, so a
  prediction that declares a relation there is scored as a false positive and the reported precision is slightly low.
- **Decision**: (1) from the 20 Nov freeze on, an SFT target that leaves a stitch without a seam relation is a build
  error, exactly as it is a schema rejection for model output (D-026); the builder refuses it instead of emitting it.
  (2) How to reach a complete target is decided by ablation, not now, between two admissible variants: (i) exclude
  the whole garment from training when any of its stitches has an excluded relation; (ii) keep the garment and carry
  the DECLARED relation for those stitches, with its taxonomy label as a provenance flag (the D-020 admissible
  alternative; the declaration is the program's, never inferred from a ratio, so iron rule 1 holds). Inferring a
  relation for the bare stitch, or deleting the stitch from the input, are not options. (3) F3 is restructured: its
  first arm is the data fix, (i) against (ii), measured by D-026 rejection rate and per-type P/R on val; grammar-forced
  relations and fixed stitch order are a second arm only if a complete target still leaves bare stitches in the
  output. (4) E0 is unchanged: the GO was measured on the frozen targets as reported, and the report gains one
  sentence that the bare stitches in the targets are a data-line defect found after E0 and fixed at the freeze.
- **Diagnostic that settles the cause** (executor, running): bare stitches in the targets by count and share; the
  overlap between predicted bare stitches on test and target bare stitches; if the overlap is high the cause is the
  targets, if low the decoder.
- **Affected**: `sewable/gen/data.py` (build refuses incomplete targets; variant (i)/(ii) switches), `docs/gen.md`,
  CONVENTIONS §8 one sentence, the 20 Nov ablation plan, the 6 Nov report (one sentence).
- **Verification**: after the freeze no target record has a stitch without a relation (unit test); the F3 data-arm
  table shows rejection rate and P/R for (i) and (ii) against the E0 baseline on the same val set.

## D-030 Ablation arms and order for the 20 Nov freeze
- **Date**: 2026-11-01. Rules on `docs/ablation_plan_20nov.md` (1d6d5f5).
- **Evidence**: bare stitches in the frozen D-019 targets are 4.52 % of train stitches (35.6 % of train records),
  3.79 % of val and 3.93 % of test; 59.3 % of the clean model's bare stitches on test are bare in the target too
  (chance about 4 %), so the D-026 rejections are mainly learned from the targets; the remaining 41 % (208 of 511)
  are the model's own omissions. Variant (i) of the data fix would remove 35.6 % of training garments, unevenly
  (Pants 0.55, SkirtManyPanels 0.54, FittedShirt 0.47; worst families above 0.7), shifting the mix towards simpler
  garments.
- **Decision**:
  1. §2 data arm: run both variants, (i) exclude and (ii) carry declared, each one seed, plus the second seed of the
     control, in parallel, with the control's generation regraded under both GT views. (ii) is the candidate for the
     freeze; (i) is the clean-label control that shows whether carrying declared relations on mismatched geometry
     costs P/R on the credible relations. (i) is read with its mix shift stated per family; it is adopted only if
     (ii) fails the pass criterion and (i) passes it. The pass criterion is as written in the plan, with the 1 pp and
     2 pp floors replaced by the larger of that value and the seed-to-seed difference of the control on the same
     metric.
  2. §4 F1 runs after §2 on the winning data variant, as written, with the ratio-shortcut guard and the
     GT-disagrees subset as part of the pass criterion.
  3. §3(a) grammar-forced relations is expected to be needed, since 41 % of the bare stitches are not explained by the
     targets; prepare it now (xgrammar through the allowed proxy, per-record grammar in `sewable/gen/infer.py`,
     unit test on a synthetic record) so it can run the day the §2 winner is known, but run it only if the winner's
     val bare-stitch share is above 0.5 %. §3(b) fixed order only if (a) fails the half-correct-type criterion.
  4. §5 F2 deferred to the full-harvest shards; the paper carries the scope sentence.
  5. The freeze build on 20 Nov applies the winning variant to the D-025 labels (program_mismatch_unexplained,
     uncertain, B2 all treated the same way) on the full-harvest shards if they exist by then, else on the 18,498
     set, and the builder refuses any target with a bare stitch (D-029).
- **Budget**: about 60 GPU-h without §3(a), about 65 with it, on the four allowed GPUs; the CPU harvest does not
  compete. Every number is reported on the 502-record val set with the paired bootstrap; test is untouched until the
  freeze.
- **Affected**: `sewable/gen/data.py` (three new build switches, default off, plus the D-029 refusal), `sewable/gen/
  infer.py` (per-record grammar), configs for the arms, the plan file, the 20 Nov report.
- **Verification**: the plan's §1 table is in the 20 Nov report; each arm's row shows rejection rate, bare share,
  P/R and per-type recall on both views with the bootstrap CI and the control seed difference; the freeze build's
  unit test asserts no bare stitch in any written record.

## D-031 Ablation control is a legacy build on the D-025 shards; E0 adapter becomes a reference row
- **Date**: 2026-11-01.
- **Problem**: the frozen E0 SFT sets were built from the D-019-state shards, which no longer exist; every new build
  is on D-025 labels (excluded at build: program_mismatch_unexplained 13,164, intent_uncertain 1,955). The data arms
  would differ from the E0 adapter in label state and completeness at once. GPU throughput is also down to two
  trainable cards at 136–177 s per step (other users' jobs), about 35 h per arm.
- **Options**: (A) legacy control on the D-025 shards, seeds 0 and 1, E0 adapter kept as a reference row; (B) keep the
  E0 adapter as control and accept the confound; (C) recreate the D-019 shards.
- **Decision**: (A). The control is `target_completeness: legacy` on the current D-025 shards, seed 0, with seed 1 for
  the noise floor; the E0 adapter's val generation stays in the table as the reference that ties the ablation to the
  6 Nov numbers, but no arm-minus-control difference is taken against it. (B) would mix the label change into every
  difference; (C) spends CPU on a label state the freeze will not use. Order on the two usable GPUs: GPU 3 runs (ii)
  then (i); GPU 1 runs legacy seed 0 then legacy seed 1; the D-019 seed-1 run started at 02:21 is stopped. F1 follows
  on the §2 winner. About 70 h wall for the four trainings, then about 35 h for F1; fits before 20 Nov.
- **Note**: variant (ii) on D-025 labels carries program_mismatch_unexplained relations as declared, which is the
  D-020 admissible alternative and exactly what the freeze build would do; (i) now refuses 21 % of training garments
  instead of 36 %.
- **Lead item**: GPU 0 is held by a 75 GB process at 0 % utilisation from another user; asking in the server group
  for it to be released would double our throughput. That request is the lead's.
- **Affected**: ablation configs (legacy control seeds 0/1 on D-025 shards), the plan file §0 and §6.
- **Verification**: the control rows name the shard build and label state; the plan's §0 says which adapter is the
  control and which is the reference.

## Supervisor acceptance of the full-harvest shard rebuild (2026-11-02, worklog cbdae28, shards_full)
- Numbers checked: the accounting closes exactly (231,153 + 10,869 + 83 + 8,892 + 2,390 + 5,187 = 258,574 = 258,535 + the
  39 fix39 garments counted twice); the five splits sum to the shard count (213,636 + 5,762 + 5,787 + 591 + 5,377 =
  231,153); split shares match the 20k build (train 92.4 % vs 92.0 %, val 2.5 % vs 2.8 %, test 2.5 % vs 2.6 %); held-out
  bodies 5.1 % vs 5.2 %. Leak check empty, design and body overlap 0/0. All 18,498 old samples are in shards_full in the
  same split, so the E0 test (486), the ablation val set (509/502) and the 218 old held-out bodies are unchanged subsets.
- Pooled D-022: ratio 1.15 with rate 0.00033 against the 0.005 floor, not misaligned, no quarantine ids. The p-value
  2.4e-4 is reported but does not trigger by design (the floor rule). Pooled taxonomy is stable against the 20k build
  (ok 0.894 both, pmu 0.0258 to 0.0261, B2 0.00024 to 0.00036, B_unres 0.00031 to 0.00033), all inside the freeze
  criteria. The 36 per-batch freeze and unit checks are met.
- Two things to state in the freeze report, not decisions: (1) the pooled taxonomy uses the batch_tax denominator, which
  differs from the D-025 20k table (ok 83.90 % there); the report says once which denominator each table uses. (2)
  Consistency all-pass fell from 0.290 to 0.276 while gather per garment rose from 5.12 to 5.39; one sentence saying
  whether the drop follows the gather count, with the per-batch values, so a reviewer cannot read it as drift.
- The two new drop rows (cross-split designs 2,390, duplicate-batch designs 5,187) are the same build_shards rule on a
  larger slice of the official split file; accepted as such.

## D-032 shards_full is the freeze data base; the 5,000 mm per-panel bound stays, the 44 long-tier skirts are a stated loss
- **Date**: 2026-11-02.
- **Problem**: 44 of 258,535 harvested garments (0.017 %), all SkirtLevels, fail the per-panel extent bound
  [20, 5000] mm with a tier panel 5,018–6,448 mm long and 50–506 mm wide. They look like real gathered tier strips, not
  unit mistakes. Raising the bound is a core change (D-018, CR-002 set it at 5,000 after a 3.2 m tier) and a
  re-harvest plus rebuild. Nothing is built on shards_full until the question is settled.
- **Options**: (a) leave them out and report the loss; (b) raise the bound to 8,000 mm with a spot check, re-harvest
  the 44, rebuild; (c) as (b), after the 20 Nov freeze.
- **Decision**: shards_full is accepted as the data base for the 20 Nov freeze build and everything after it. (a)
  for the freeze. The 5,000 mm bound is kept and written into the data card as a dataset filter with its count (44
  garments, all SkirtLevels, upper tail of tier length), not left as an error. (c) is opened only if F2 or a paper
  figure needs tiered skirts at the long end; it is then a CR amendment, judged on its own.
- **Reason**: a core bound change inside the freeze window buys 0.017 % of garments and breaks the one-to-one
  comparability of the 20k and full builds (same filters, same code). The loss is a tail truncation inside one garment
  family, not the removal of a family: SkirtLevels garments with tiers up to 5 m are in the shards. 44 garments against
  about 1.25 M gather relations cannot move any reported number. The ids are kept so (c) costs only the re-harvest.
- **Rules for use of shards_full**: the running ablation stays on shards_b012 and is graded there; the F3 winner is
  applied to the D-025 labels on shards_full for the freeze build; the full test (5,787) and the probes (591/5,377)
  are the paper's evaluation sets from the freeze on, and the E0 numbers on the 486 subset are reported as the pilot,
  never compared row by row with numbers on the 5,787 set.
- **Lead item**: training on 213,636 records is about 12.5× the pilot; at the pilot's 17 s per step on a free card
  three epochs are about 95 h, one epoch about 32 h. (Corrected 2026-11-04, worklog 6d69103: no run ever
  trained faster than 34 s per step on an unshared card; the real pace is 35–39 s per step, one epoch 64–72 h.) The executor adds a training-budget line (steps, s/step, epochs)
  to the freeze plan; the number of epochs for generator v1 (18 Dec) and the GPU booking are the lead's call.
- **Affected**: data card / freeze report (filter line, denominator line, consistency sentence); the 44 ids kept in a
  file beside the error log; sewable/core/pattern.py unchanged.
- **Verification**: the freeze report's data table matches the worklog cbdae28 table; the 44 ids file exists and lists
  44 ids with batch and garment type; the data card names the per-panel bound as a filter with the count.

## D-033 Multi-edge seams stay per-stitch relations; a seam-level all-correct view is reported as a diagnostic
- **Date**: 2026-11-02 (worklog cb36ca8).
- **Problem**: GarmentCode subdivides both sides of a multi-edge interface so that the edge counts match, so one
  program rule (one seam in a pattern-maker's sense) becomes several stitches, each with its own relation from its
  own per-section ruffle. Over the 20k build, 102,938 of 355,380 rules (29 %) become 2 or more stitches (297,703
  stitches, 54 %), and 14,291 of those rules mix types (ease + seam_equal 9,175, gather + seam_equal 5,116). The GT
  has no edge in two stitches, no stitch with two relations and no bare stitch. A reviewer could ask whether grading
  split seams per stitch is too lenient, as AutoSew's GSP grades whole garments.
- **Options**: (a) keep per-stitch relations as the definition and report the split statistics on the data card;
  (b) add a seam-level (rule-level) grading view, correct only if every stitch of the rule is correct, diagnostic
  only; (c) merge each rule into one relation over the summed arc length.
- **Decision**: (a) is the definition, (b) is reported once in the freeze report and from then on beside the
  stitch-level numbers in every evaluation table; (c) is rejected. Per-section ruffle is declared by the program, so
  mixed-type rules are declared intent under rule 1, and (c) could not express them at all while also breaking the
  one-to-one stitch mapping that rule 2 and D-026 rely on.
- **Definition of (b)**: denominator = rules in the GT view being graded; a rule is correct iff every one of its
  stitches is present, has the declared type and, for ease and gather, a factor inside the D-027 tolerance; reported
  as seam-level recall overall and by rule size (2, 3, 4–9, ≥10 stitches; sizes run to 23, 749 rules above 10), in both GT views, with the stitch-level
  numbers in the same table. Paper wording: "seam (program rule)" so a reader does not confuse it with the stitch.
- **Scope sentence for the paper**: split vertices are placed by GarmentCode at length fractions and are part of the
  pattern geometry; geo2con receives them in the input, img2pat has to produce them. Stated in the task definition
  and on the data card, not hidden in a footnote.
- **Order**: after the graded F3 table and the F1 start; about 1 h in ablation_grade, no target change, no job
  touched.
- **Affected**: ablation_grade (seam-level view), data card (split statistics: 29 % of rules, 54 % of stitches,
  mixed-type counts), freeze report, paper task definition.
- **Verification**: the freeze report's table has stitch-level and seam-level rows side by side with the same GT
  view and denominator stated; the data card lists the four numbers above.

## D-034 F3 data arm: carry_declared (ii) is the freeze target builder; precision cost recorded as a criterion miss, not a veto
- **Date**: 2026-11-04 (report reports/ablation_f3_val.md, 0eb6e7a; worklog 88b1539, 5b342ad, 0eb6e7a).
- **Numbers checked**: per-arm values and paired differences agree (f3ii − s0: P −1.2, R +0.3, reject −12.3 pp;
  f3i − s0: P −3.0, R −2.1, gather −10.8 pp); seed floor s1 − s0 is P −0.67, R −0.79, gather −3.02 pp, so the
  D-030 floors stay at 1 pp (P/R) and 2 pp (per type). All arms graded on the same 502 prompts in both views.
- **Criteria, f3ii against the control (seed 0, view b)**: schema rejection −12.35 pp [−15.34, −9.56], passes the
  10 pp criterion on the point estimate (the interval's near end is 9.56 pp; stated, not hidden); recall +0.25 pp
  [−0.60, +1.09], passes; precision −1.24 pp [−2.07, −0.41], misses the 1 pp floor by 0.24 pp against seed 0 and
  passes against seed 1 (−0.57 pp [−1.40, +0.27]); gather full recall −1.45 pp with an interval that contains 0,
  passes the 2 pp per-type floor. The other per-type recalls (ease, seam_equal, mirror, dimension, dart) are not in
  the report and must be added. f3i misses P, R and gather against both seeds beyond the floor, and loses to f3ii on
  every metric with intervals excluding 0.
- **Decision**: (ii) carry_declared is the target builder for the 20 Nov freeze build. Reasons in order: D-029 makes
  the legacy build ineligible (targets must satisfy iron rule 2), so the choice is between (i) and (ii), and (ii)
  dominates (i) on every metric; (ii) removes schema rejections (12.5 % to 0.2 %) and bare stitches (2 % to 0.02 %),
  which is the defect D-029 named; recall is level. The precision miss of 0.24 pp beyond the floor against seed 0 is
  recorded here as a criterion miss and goes into the report as a cost (view b 0.6–1.2 pp, view a 1.9 pp because
  view a lacks the carried relations). It is not a veto because the criterion was set to size the cost of a change
  that D-029 already requires, and the cost is of the order of the seed gap. §3(a) forced completion and §3(b) fixed
  order are not triggered (bare share 0.02 % < 0.5 %).
- **Required additions to the report before it is cited**: the per-type recall table for all six types in both
  views, with the same paired intervals; one sentence that view b grades f3ii on its own target definition and view
  a is the conservative view; the criterion miss on precision stated in §3.
- **Order from here**: F1 (stitch_lengths_in_input with the ratio-shortcut guard, D-030 §4) trains on f3ii targets
  now; D-033 (b) seam-level view in ablation_grade in parallel on CPU; the freeze SFT sets on shards_full are built
  with (ii) on the D-025 labels as soon as F1 is launched. The full-data generator v1 training (64–72 h per epoch
  on a free card, corrected 2026-11-04) starts only after the lead decides epochs and GPU booking (D-032 lead item); the executor states a
  default recommendation with the freeze-set build.
- **Cleanup B**: approved now that the taxonomy work is done: stop sched3, delete ~/cache/tax_*.started and
  ~/cache/claims; keep sched3.out beside shards_full.log as the run record (or move it there).
- **Affected**: configs for the freeze build (target_completeness: carry_declared), ablation_f3_val.md (additions),
  plan §2 (winner), §3 (not triggered), §6 (order).
- **Verification**: the freeze build's config names carry_declared and the D-025 shard build; the builder refuses
  bare-stitch targets; ablation_f3_val.md has the per-type table and the precision sentence; the F1 run's config
  names f3ii as its base targets.

## D-035 F1 is judged on two guard rows; the seam-level view adds a size ≥2 aggregate (D-033 amendment)
- **Date**: 2026-11-04 (report §2c, 2f86dbe; F1 running on GPU 1 since 03:36 EST).
- **Numbers checked**: the ease miss of f3ii sits in the original relations (0.597 vs 0.619 on 1,128), not in the 15
  carried ease relations, so it stays a cost as D-034 recorded it. Seam-level all-correct: f3ii is level with the
  controls (view b +0.13 pp vs seed 0, +0.55 vs seed 1; view a −0.40 [−0.81, +0.01]); f3i −0.9 to −1.1 pp. 72 % of
  val rules have one stitch, so the "all" share is dominated by them.
- **Problem 1**: the plan §4 guard uses the 1.08 threshold. Because ease r_max ≤ 0.10 in the GT, the
  GT-disagrees subset is the narrow band (1.08, 1.10] plus carried relations: 149/161 ease, 3/50 gather. A model
  that follows the ratio with a 1.10 cut would pass that guard while still being a ratio shortcut.
- **Decision 1**: F1 is judged on two guard rows, both against f3ii as the reference, criterion "not more than 5 pp
  lower" on each: (a) the plan's row, ease recall on the GT-disagrees-with-1.08 subset (n 149 / 161), gather on that
  subset reported with n but not a criterion (n 3 in view a); (b) recall on the carried relations by type in view b
  (gather n 162, f3ii 0.327; ease n 15, descriptive only), which are the declarations the geometry contradicts and
  the direct test of whether the model follows the declaration or the ratio. The agree share is reported beside; a
  rise toward 1.0 is the warning sign, not a criterion. The other F1 criteria (residual ≤ 3 mm share +10 pp, gather
  type recall, overall P/R) are unchanged from plan §4.
- **Decision 2 (D-033 amendment)**: the seam-level table reports "all", "size ≥2" and then the buckets 2 / 3 / 4–9 /
  ≥10; the paper's headline pair is "all" and "size ≥2", since the D-033 point is about split seams.
- **Freeze build**: the CPU build on shards_full with carry_declared, no limit, F1 off, 4,000 token cap, probes as a
  separate run, is as ruled (D-032, D-034). If F1 passes, the freeze sets are rebuilt with the lengths switch (input
  only, targets unchanged), which is a rebuild not a decision.
- **Affected**: ablation_grade (≥2 aggregate; guard row (b) from recall_by_provenance), plan §4 (two guard rows),
  F1 report.
- **Verification**: the F1 report shows both guard rows with n, f3ii beside F1, and the ≥2 column in the seam table.

## D-036 Generator v1 full-data training approved: 1 epoch on an exclusively booked card, start after the F1 ruling
- **Date**: 2026-11-04 (lead's approval 4 Nov, Pacific morning: "同意，我去公告"; pace corrected in c9d238a).
- **Problem**: the full-data SFT on sft/freeze (211,374 train records, config `configs/sft_qwen3vl_4b_freeze.yaml`)
  needs 6,606 steps at 35–39 s per step, 64–72 h for one epoch plus 3–4 h for the 500-record val generation, so
  about 3.5 days of one unshared A800. A shared card runs 130–177 s per step and would not finish before 18 Dec.
  The lead had to decide the booking (D-032 lead item); the supervisor decides how the run is set up.
- **Options**: (i) 1 epoch now on an exclusively booked GPU 2, about 3.5 days; (ii) 2 epochs, about 6.5 days;
  (iii) wait for the F1 result before booking at all.
- **Decision**: (i). The lead approved 1 epoch on GPU 2 and announces the booking in the server group (the lead's
  action; the executor never contacts other users). Setup rules:
  1. Cosine schedule over the whole epoch (6,606 steps, warmup 3 %), as the config already states; epochs stays 1.
  2. The training command is issued only after the F1 ruling (val numbers expected around 18:00 EST 4 Nov), so the
     freeze config is final when the run starts: if F1 passes, the freeze sets are first rebuilt with the lengths
     switch (about 1.5 h CPU) and the run trains on the rebuilt sets; if F1 fails, the run starts on the sets as
     built. The few hours this costs are cheaper than a second 3.5-day run. If GPU 2 is released before the ruling,
     the executor confirms it is free and idle but does not start.
  3. Before starting, the executor checks with nvidia-smi that the booked card carries no other process, and never
     stops anything that is not ours. The run is launched with CUDA_VISIBLE_DEVICES set to the booked card only.
  4. A second epoch is not part of this approval. It may be proposed only as a stated continuation from the
     final checkpoint (short warmup, lower peak LR, say 1/4 of the first), and only if the final checkpoint's overall
     recall on the 500-record val subset exceeds the checkpoint 1,000 steps earlier by more than 1 pp. For that
     comparison the checkpoint nearest 1,000 steps before the end must survive: raise save_total_limit or copy that
     checkpoint aside before the final save overwrites it. The second epoch would need its own booking.
  5. The executor records in the worklog the exact start time (EST), the card, and the expected end, so the lead's
     announcement can state the window; any pause or restart is logged with its cause.
- **Reason**: the 18 Dec generator v1 gate needs a full-data model, and one epoch at the measured pace fits the
  calendar with slack for one restart. Starting after the F1 ruling removes the only known reason the run would have
  to be repeated. The second-epoch rule keeps the decision evidence-based rather than budget-based.
- **Affected**: configs/sft_qwen3vl_4b_freeze.yaml (save_total_limit for rule 4), scripts order (F1 ruling →
  optional rebuild → training), worklog, D-032 lead item (closed by this entry).
- **Verification**: worklog entry with start time, card, nvidia-smi check, and the F1 ruling reference; the run's
  first logged steps at 35–39 s per step on the unshared card; the kept checkpoint from about 1,000 steps before
  the end present beside `final` when the run ends.

## D-037 F1 passes the criteria as written; adoption for the freeze waits for a perturbed-input check (D-036 rule 2 amended)
- **Date**: 2026-11-04 (report reports/ablation_f1_val.md, 261b6de; val graded 19:57 EST).
- **Numbers checked**: the report's rows agree with each other (carried gather 152 + 10 = 132 + 28 + 2 = 162; carried
  ease 13 + 2 = 9 + 6 = 15) and with the f3ii rows of the F3 report. F1 − f3ii, view b: P +9.36, R +9.42, gather
  ≤ 3 mm share +63.29, guard (a) +29.81 (n 161), guard (b) carried gather recall 0.327 → 0.340 (n 162), schema
  rejection 2 vs 1 of 502. Every plan §4 criterion and both D-035 rows pass as written. One seed, gains far above the
  seed floor.
- **Problem**: the clean val cannot tell a model that declares intent from a model that reads the ratio.
  1. In the clean GT the type of an original relation is a function of the two lengths: equal is seam_equal, up to
     1.10 is ease, from 1.10 is gather (D-027, GT ease r_max ≤ 0.10). A reader of the shown lengths with the GT's own
     cut would score the same gains (ease 0.589 → 0.923, gather 0.451 → 0.937, split seams 0.758 → 0.970). Guard (a)
     only excludes a 1.08 cut, which D-035 problem 1 already said.
  2. On the carried gathers, where declaration and geometry disagree, the type alone moved toward the ratio:
     gather→gather 152 → 132 of 162 (0.938 → 0.815, −12.3 pp), gather→ease 10 → 28. Guard (b) as the supervisor
     worded it in D-035 is full recall (type and factor), which stayed level because the factor is right more often;
     that wording hid the type movement. The pass stands as written; the movement is the pull the guard was built for.
  3. Why it matters for the method: the solver and the sewability metric need the declaration to survive geometry
     error. If the declared type follows the lengths shown, a seam that should be equal and is 5 mm off is declared
     ease, passes the check, and the solver has nothing to correct. That is iron rule 1 broken through a learned
     proxy, and it would only show on inputs whose lengths are not exact (generated geometry, D-002 perturbed input).
     No F1 criterion so far tests that; f3ii and the E0 adapter never saw lengths, so E0's perturbed control does not
     cover F1.
- **Options**: (i) adopt F1 now and start the 3.5-day run; (ii) drop F1 and train on the sets as built; (iii) test
  F1 on perturbed input first (inference only, about 4.5 h per adapter), and hedge with a perturbed-training arm.
- **Decision**: (iii). D-036 rule 2 is amended: the training command waits for the ruling on this check (D-038).
  1. **Perturbed check**. The 502 val ids, D-002 parameters as in E0 (seam error 2–10 mm, p_stitch 0.5, vertex noise
     3 mm uniform, seed 0), targets unchanged, built with lengths for F1 and without for f3ii; the lengths come from
     the perturbed geometry (data.py builds them from `geo_pat`, checked). Both adapters generate, graded paired
     F1 − f3ii, view b. Criteria: (P1) seam_equal recall not more than 2 pp lower; (P2) overall precision and recall
     each not more than 1 pp lower. Reported with n, no criterion: per-type recall; share of GT seam_equal stitches
     predicted ease or gather, split by stitches with and without an injected seam error (meta.perturb_geometry),
     both arms; schema rejection.
  2. **Rule baseline (CPU only)**. Type from the shown lengths alone (equal within the 1 mm pass tolerance is
     seam_equal, ratio up to 1.10 is ease, above is gather with r the ratio), graded by the same grader on the clean
     and the perturbed val, original and carried relations separately. A reference row, never a system component
     (iron rule 1); it bounds how much of F1 a ratio reader gets, and the paper needs it beside the model rows.
  3. **Hedge arm F1p**, started without waiting for the check when a card is free: F1 with half of the 9,891 train
     records perturbed (same parameters, targets unchanged, lengths from the perturbed geometry, the half chosen by
     a hash of the id), seed 0, 930 steps. Judged on the perturbed val against f3ii by P1 and P2, and on the clean
     val by overall precision and recall above f3ii; F1p − F1 on the clean val is reported.
  4. **Outcomes**. F1 passes P1 and P2: F1 is adopted, the freeze sets are rebuilt with lengths, generator v1 trains.
     F1 fails and F1p passes: the freeze train set is rebuilt with lengths and half perturbed, generator v1 trains
     on that. Both fail: generator v1 trains with lengths off on the sets as built. Each step needs the supervisor's
     go after the report.
  5. **Report wording**. The sentence in §6 "where GT and the length threshold disagree, F1 follows GT 85 % of the
     time" is replaced: the 85 % is against a 1.08 cut while the GT's own cut is 1.10, and the carried-gather type
     numbers (0.938 → 0.815) go in the criteria table beside guard (b).
  6. **Cards**. F1 on the perturbed val runs first (it is the deciding number); f3ii on the perturbed val and the
     F1p training take the next free cards. GPU 2 is used for these inside the lead's booking once nvidia-smi shows
     it free; the rules of D-036 3 and 5 apply to every job.
- **Reason**: the check costs 5 to 20 hours against a 3.5-day run whose model would otherwise have to be retrained
  if the solver stage finds the declaration follows the geometry. The 18 Dec gate has the slack. The result is also
  a paper result either way: declaration robustness under geometry error is the evidence that declared intent
  carries information the geometry does not.
- **Lead item**: generator v1 starts 5 to 20 hours later than announced, and GPU 2 is in use for the check and F1p
  in the meantime, so the booked window ends later by the same amount; the announcement is the lead's to update.
- **Affected**: D-036 rule 2, reports/ablation_f1_val.md (§1 row, §6 sentence), a perturbed val build for the two
  arms, ablation_grade (perturbed split rows, rule baseline), plan §4 (perturbed criteria P1, P2), worklog.
- **Verification**: a report with P1 and P2 rows with n and paired intervals for F1 − f3ii on the perturbed val, the
  seam_equal→ease shares by injected and not injected, the rule-baseline rows on both vals, and later the F1p rows;
  the worklog shows no generator v1 command before D-038.
- **Correction and additions (2026-11-04, rule baseline in reports/ablation_f1_perturbed.md, 69c34a0)**:
  1. Problem 1 above overstated the case. The type is not a full function of the shown lengths in the clean GT: the
     rule scores P = R 0.913, seam_equal 0.889, ease 0.843, gather 0.920, split seams 0.784, and 11 % of GT
     seam_equal relations differ by more than 1 mm in clean geometry (the known GT census rate, 0.142 on 20k). So a
     ratio reader gets most of F1's ease and gather gain but not all of F1: F1 is above the rule on seam_equal
     (0.999 vs 0.889) and on carried relations, which a reader of lengths cannot do. The decision is unchanged,
     because the rule falls to 0.424 (seam_equal 0.171) on the perturbed val and only the perturbed run shows where
     F1 sits between the rule and f3ii.
  2. Accepted as built: sets f1_pert / f3ii_pert, the injected split by rendering each stitch alone (columns read
     "injected" and "not injected, noise and neighbour moves only"), the rule's ease r_max = ratio − 1 (a reference
     row choice, stated in the report), F1p half by sha1 of the id (4,948 of 9,891), the card table.
  3. The freeze sets with lengths may be built now as a separate output (CPU only, sft/freeze untouched), since two
     of the three outcomes need them; this is preparation, not adoption.
  4. New item, separate from F1: arc edges lose length in the geometry text (clean p99 3.6 mm, max 14.9 mm, 28 of
     1,748 arc edges above 3 mm; lines, quads and cubics stay within 1.3 mm). The geometry text is also what a
     generated pattern is decoded from, so a 3 mm seam check on decoded arcs is not reliable until this is fixed or
     bounded. Before the 20 Nov freeze the executor reports the cause, the share of freeze garments with an arc edge
     above 1 mm and above 3 mm, and options with their cost in tokens; the supervisor rules then. The F1 report's
     sentence that the lengths add no information is reworded: the shown lengths are exact to 0.1 mm while the
     vertex text is rounded to 1 mm and arcs lose more.

## D-038 F1 as trained is rejected; the F1p recipe (lengths shown, half of train perturbed) becomes the freeze build if its clean val holds
- **Date**: 2026-11-05 (reports/ablation_f1_perturbed.md §5, 807a19d; graded 11:55 EST; F1p clean val due 15:35 EST).
- **Numbers checked**: perturbed val, 502 records, view b, paired against f3ii. Rule / f3ii / F1 / F1p:
  seam_equal recall 0.171 / 0.966 / 0.866 / 0.996 (n 10,685); precision 0.424 / 0.845 / 0.813 / 0.954; recall
  0.424 / 0.721 / 0.723 / 0.956; ease 0.323 / 0.570 / 0.293 / 0.683; gather 0.729 / 0.392 / 0.663 / 0.872; split
  seams 0.199 / 0.709 / 0.673 / 0.918; schema rejection 0 / 2.6 % / 37.9 % / 0.8 %. GT seam_equal turned into ease on
  injected stitches: rule 0.715, f3ii 0.007, F1 0.101, F1p 0.004. The rows are consistent with the clean F1 report
  and with the rule baseline of 69c34a0. The mirror and dimension rows (f3ii 0.114 / 0.300, F1p 0.997 / 0.968) need
  no leak to explain: the dimension tolerance is max(10 mm, 5 %), wider than the noise, so f3ii loses them by not
  declaring them once exact symmetry and round values are gone, and F1p learned to declare them under noise.
- **Problem**: which input recipe the freeze build and generator v1 use, given that F1 followed the shown lengths.
- **Decision**:
  1. **F1 as trained is not adopted.** It fails P1 (−10.05 [−11.60, −8.52] pp) and P2 precision (−3.20 [−4.97,
     −1.46]), and 38 % of its perturbed outputs are schema rejections. Shown lengths without perturbed training make
     the declaration follow the geometry, which is iron rule 1 broken through a learned proxy.
  2. **F1p passes P1 and P2** (seam_equal +2.96 [+2.31, +3.64], precision +10.97, recall +23.55 against f3ii). Its
     overall gains are inflated by mirror and dimension, where f3ii collapses under noise; the seam rows are the
     comparison that counts (seam_equal +2.96, ease +11.37, gather +47.96, split seams +20.86 pp).
  3. **Clean criterion, set before the numbers**: on the clean val, view b, F1p overall precision and recall each
     above f3ii (0.891 / 0.891), seam_equal recall not more than 1 pp below f3ii (0.985), schema rejection not above
     2 %. F1p − F1 clean is reported, no criterion.
  4. **Conditional go (amends D-037 outcome rule 4)**: if every item of 3 holds, the recipe is adopted without a
     further message from the supervisor: freeze train set = lengths shown, half of the records perturbed with the
     D-002 parameters (half by sha1 of the id as in F1p, targets unchanged, lengths from the perturbed geometry),
     clean val for the loss; generator v1 trains on it on the booked card under D-036 rules 1, 3, 4, 5, and the
     executor reports the numbers and the start. If any item fails, nothing starts and the supervisor rules. Reason
     for the conditional form: the app restart cost 12 hours of an idle booked card last night; the criteria are
     numeric and fixed here.
  5. **Preparation now, CPU only**: the perturbed freeze build with lengths and the half mix, as separate outputs
     (sft/freeze and sft/freeze_len untouched); perturbed builds with lengths of val, test and both probe sets, same
     ids and targets, for evaluation.
  6. **Evaluation of generator v1**: the 500-record val subset on clean and on perturbed input; from the freeze on,
     test and probe numbers are reported on both. The data card states the perturbation parameters and the half.
  7. **Diagnostics, not blocking, on a free card after the clean val**: (a) gather factor error against the GT
     factor, in mm on the clean short side, for all arms on the perturbed val; the existing "gather ≤ 3 mm share" is
     measured against the shown geometry, where copying the shown ratio scores 0.988 by construction, so on perturbed
     input it is relabelled and not read as quality; (b) the carried-gather type row for F1p, clean and perturbed;
     (c) one out-of-distribution noise setting for F1p and f3ii (gaussian vertex noise, bound 5 mm, seam error
     10–20 mm), since F1p was tested on the noise it was trained on; (d) one line on whether f3ii's mirror and
     dimension losses are relations not emitted or wrong values.
- **Reason**: the perturbed val orders the four readers as the method predicts: a ratio rule loses the declaration
  (0.171), lengths alone pull the model toward the rule (0.866), no lengths keeps it (0.966), lengths with perturbed
  training keeps it and gains on ease, gather and split seams (0.996). This is the evidence that the declared
  intent carries information the geometry does not, and it is a paper result (rule row, F1 row and F1p row
  together), not only an ablation outcome.
- **Lead item**: generator v1 starts about 20 hours later than first announced (earliest about 16:00–17:00 EST
  5 Nov), runs 64–72 h, then two val generations of 3–4 h; the booked card is in use until about the evening of
  8 Nov Pacific. The announcement is the lead's to update.
- **Affected**: freeze SFT build and its config, docs/data_card_freeze.md, plan §4 (F1 closed, F1p adopted or not),
  reports/ablation_f1_perturbed.md (clean rows, relabelled gather row), worklog, D-037 outcome rule.
- **Verification**: the report shows the four clean rows of 3 with paired intervals; the worklog shows the half-mix
  build counts (ids and targets identical to sft/freeze), the nvidia-smi check, the start time and the first steps
  at 35–39 s; no generator v1 command exists if any clean row fails.

## D-039 Generator v1 keeps running; F1p's carried-gather miss on clean input is recorded, and a sparse-injection test decides whether the mix must change
- **Date**: 2026-11-05 (reports/ablation_f1_perturbed.md §6–7, 86a78c0; generator v1 started 15:41 EST on physical
  GPU 2).
- **Numbers checked**: the four D-038 conditions hold on the clean val (P 0.981, R 0.982 against 0.891; seam_equal
  1.000 against 0.985; rejection 7 of 502). The start followed D-036 rules (card empty, one card, config as ruled;
  mix 105,748 perturbed and 105,626 clean of 211,374, ids and targets checked). Carried gather, clean, n 162: type
  kept f3ii 152, F1 132, F1p 108 (gather→ease 10 / 28 / 52); full recall 0.327 / 0.340 / 0.210. Perturbed: F1p keeps
  121. Gather factor against the GT factor on perturbed input: F1p median 2.9 mm, the rule 5.3 mm.
- **Problem**:
  1. By the D-035 guard (b) threshold F1p reads −11.7 pp against f3ii on clean input. The supervisor did not carry
     that guard into the four D-038 conditions and asked for the row only as a diagnostic; that omission is the
     supervisor's. The executor started correctly under D-038 as written and reported the signal.
  2. What the signal says: F1p follows the declaration when the input looks noisy and follows the shown ratio when
     the input looks exact (121 kept on perturbed, 108 on clean). The perturbed val perturbs every vertex, so it
     cannot test the case the sewability metric exists for: geometry that is exact except for a few wrong seams.
     There a model in "exact input" mode could declare the wrong seam as ease and hide the defect.
- **Options**: (i) stop the run now and redesign the mix; (ii) keep the run, test the sparse case on the F1p
  adapter, and stop only if it fails; (iii) accept the miss as a cost without a test.
- **Decision**: (ii).
  1. Generator v1 keeps running. Until the test result the cost of running is card hours inside the booking; a stop
     now would lose the same hours if the test passes.
  2. **Sparse-injection test** on physical GPU 1, F1p first, then f3ii, then F1: the 502 val ids, vertex noise 0,
     seam error 2–10 mm on each stitch with probability 0.1 (at least one), seed 0, targets unchanged, lengths from
     the injected geometry. Criterion (S1): on the injected GT seam_equal stitches, the share predicted ease or
     gather by F1p is not more than 5 pp above f3ii's. Reported with n: the same share by error size (2–5 mm,
     5–10 mm) and for the neighbour edges that moved; per-type recall; schema rejection; the rule's row.
  3. The guard (b) miss is a recorded cost of the F1p recipe: on clean input about a third of the carried gathers
     (52 of 162, 2.2 % of val gathers) are declared ease. It is not a veto by itself, because carried relations are
     the dataset's own declared-versus-measured disagreements and f3ii, the alternative, loses 9 pp overall and 48 pp
     of gather recall. It goes into the report's criteria table as a miss, with this entry cited.
  4. If S1 fails, the supervisor rules on stopping the run and on a mix with a third part (clean geometry with
     sparse injected errors); to make that fast, the executor may build now, CPU only and as a separate output, the
     freeze train set with lengths under the sparse setting of 2. No stop and no remix without the ruling.
  5. Order on GPU 1: the sparse test before diagnostic (c). Diagnostic (b) is delivered by §6. The F1p number is
     sent as soon as it is graded, before f3ii finishes.
- **Reason**: the paper's metric claim is about patterns with isolated sewing defects, so the declaration has to
  hold on mostly exact geometry, not only on uniformly noisy geometry. The test costs about 4.5 h of a free card
  and decides whether a 3.5-day run produces the model the solver stage needs.
- **Lead item**: none new if S1 passes. If S1 fails the run restarts on a new mix and the booked card stays in use
  about a day longer; the supervisor reports it then.
- **Affected**: reports/ablation_f1_perturbed.md (guard (b) row marked as a miss, sparse rows), plan §4 (S1), worklog,
  possibly the freeze mix and docs/data_card_freeze.md.
- **Verification**: S1 row with n and a paired interval for F1p − f3ii on the injected seam_equal stitches; the
  worklog shows the run untouched until the ruling.

## D-040 S1 passes: generator v1 continues on freeze_mix, no third part; sparse injection becomes the third evaluation condition
- **Date**: 2026-11-05 (executor's sparse-test numbers, 21:52 EST; formal paired row due when f3ii finishes).
- **Numbers checked**: sparse val, 502 records, 1,440 injected stitches, 1,066 of them GT seam_equal. F1p predicts
  ease or gather on 8 of 1,066 (0.75 %; 2–5 mm 0.54 %, 5–10 mm 0.86 %), neighbour edges 0.36 %, untouched 0.10 %; the
  rule 86.9 % on injected. Since f3ii's share cannot be below 0, F1p − f3ii is at most +0.75 pp, so S1 (not more
  than +5 pp) holds whatever f3ii shows. F1p on this set: P 0.977, R 0.978, seam_equal 0.998, ease 0.882, gather
  0.914, split seams 0.952, rejection 6 of 502. Carried gather on this set: kept 110, gather→ease 50, the same as
  clean (108 / 52).
- **Decision**:
  1. S1 passes. Generator v1 continues on sft/freeze_mix as started; no stop, no third part. The formal paired row
     goes into the report when f3ii and F1 finish, as a record.
  2. The carried-gather cost of D-039 stands unchanged and is now located: it follows the geometry of the carried
     stitch itself and does not spread to seams with injected errors. It stays a stated cost in the report and the
     paper (2.2 % of gathers declared ease on exact input).
  3. From the freeze on, generator numbers are reported on three input conditions with the same ids and targets:
     clean, perturbed (D-002 parameters), sparse injection (D-039 parameters). Generator v1's 500-record val subset
     is generated on all three after training; test and probes likewise at the 22 Jan numbers.
  4. The sparse train split of sft/freeze_sparse was built for a remix that is not needed; after the formal S1 row
     is committed and a reference check, the executor may delete that train split only. Its val, test and probe
     splits are kept as evaluation sets. sft/freeze, freeze_len and freeze_pert stay until the 20 Nov build is
     verified.
  5. While generator v1 trains, CPU builds must not slow it (steps near 250 ran at up to 95 s during the builds):
     heavy CPU jobs run with reduced priority or core count, the executor's choice of means.
  6. Claim boundary noted for the paper: the declaration holds under uniform noise and under isolated seam errors
     within GarmentCode's design space; the unseen-design probes are the first test outside the training designs,
     and nothing here speaks for patterns from other sources.
- **Reason**: the test that could have forced a retrain is passed with a margin that does not depend on the
  reference arm. The four readers are now ordered on three conditions, which is the paper's evidence for declared
  intent.
- **Lead item**: the run ends about 8 Nov 18:00–19:00 EST (15:00–16:00 Pacific), later than first estimated because
  of the slowed steps; with the three val generations the booked card is in use until about the morning of 9 Nov
  Pacific.
- **Affected**: reports/ablation_f1_perturbed.md §8, plan §4 (S1 closed), docs/data_card_freeze.md (three conditions),
  worklog.
- **Verification**: the S1 paired row with n and interval in §8; the worklog shows the run untouched and the three
  val generations after training.

## D-041 Large-noise diagnostic is a boundary row, not a reason to widen the training noise; the robustness claim is stated for the trained noise band
- **Date**: 2026-11-06 (executor's diagnostic (c) numbers, graded 7 Nov 02:15 EST, commit 6315744).
- **Numbers checked**: Gaussian vertex noise sigma 2.5 mm bounded at 5 mm, seam error 10–20 mm on each stitch with
  p 0.5, same 502 ids and targets. F1p − f3ii paired, view b: P +8.18 [+6.85, +9.63], R +20.98, seam_equal +0.87
  [−0.17, +1.84] (was +2.96 on the D-002 perturbed val), ease −1.84 [−7.44, +3.59], gather +35.46, mirror 0.988 vs
  0.069, dimension 0.948 vs 0.207, split seams +14.32, rejection +0.60 [−1.00, +2.19]. Injected GT seam_equal
  predicted ease or gather: F1p 3.0 % (0.4 % at 2–10 mm), f3ii 3.4 %. Carried gather kept 127 of 162 (f3ii 146).
  No criterion was set for (c); nothing in these rows is below f3ii with an interval clear of zero.
- **Problem**: at about twice the training noise the seam advantage of the perturbed training is no longer separable
  from the no-lengths arm, while the gather, mirror and dimension gains hold. The question is whether this changes
  the freeze recipe or only the wording of the claim.
- **Options**: (a) widen the perturbation band in the freeze_mix recipe before 20 Nov; (b) keep the recipe and
  state the robustness claim for the trained band, reporting (c) as a boundary row; (c) add (c) as a fourth
  standing evaluation condition.
- **Decision**:
  1. (b). The freeze recipe stays as D-038 fixed it (seam error 2–10 mm, vertex noise 3 mm, half of train). No
     retrain and no change to the generator v1 run. Widening the band would be a new recipe decided on one
     diagnostic without a criterion, and the run on the booked card is already past its midpoint.
  2. Claim wording for the paper and the data card: declared intent survives seam errors of 2–10 mm and vertex
     noise up to 3 mm, uniform or isolated, within GarmentCode's design space. At 10–20 mm the declaration is still
     not worse than the no-lengths arm on any seam row and keeps the gather, mirror and dimension gains, but the
     seam margin is not separable from zero. The paper states the band it was trained for and shows (c) as one
     boundary row in the ablation appendix. No sentence claims robustness beyond that band.
  3. The three evaluation conditions of D-040 item 3 remain the standing set; (c) is not added as a fourth. It may
     be re-run on the generator v1 checkpoint only if the 22 Jan numbers section has room for it, the executor's
     call, and then on the same 500-record subset.
  4. The data card §4 known-costs paragraph gets one sentence on the (c) result with the two injected-seam shares
     (3.0 % vs 3.4 %) and the seam_equal interval, so the band is recorded where the freeze set is described.
  5. Physical GPU 1 needs nothing further from us before the generator ends. The next deliverable is the arc-length
     report of D-037 (cause, share of freeze garments with an arc edge off by more than 1 mm and more than 3 mm,
     options with their token cost), CPU only, nice 19. No encoding change before the ruling on it.
- **Reason**: the diagnostic answers the question it was built for, where the declaration stops helping, and the
  answer is a boundary, not a defect. Changing the recipe now would trade a known, measured band for an untested one
  nine days before the freeze.
- **Lead item**: the generator v1 end estimate moved to 8 Nov 22:00–24:00 EST (19:00–21:00 Pacific) at 43 s per
  step; with the three val generations (about 4.5 h each) the booked card is in use until about midday 9 Nov
  Pacific, later than the morning given in D-040. The group announcement may need its window extended.
- **Affected**: reports/ablation_f1_perturbed.md §5 (c) (record), docs/data_card_freeze.md §4 (one sentence), paper
  claim wording, worklog.
- **Verification**: the data card sentence cites the (c) shares and interval; no config under configs/ changes its
  perturbation band before 20 Nov; the worklog shows GPU 1 idle after 12:43 EST 6 Nov with no job of ours started.

## D-042 Arc edges change to a signed sagitta at 0.1 mm before the 20 Nov freeze; generator v1 finishes on the current encoding as the reference, the freeze generator retrains
- **Date**: 2026-11-06 (executor's arc-length report, reports/arc_length.md, commit 156acdf).
- **Numbers checked**: census over all 225,185 shards_full garments, 1,378,648 arc edges, 777,344 on a stitch,
  checked against the real geometry_text → text_to_pattern round trip. Current encoding: garments with any arc
  edge decoded more than 1 mm off 30.8 %, more than 3 mm off 10.5 %; stitched arc edges 10.8 % and 3.0 %, edge p99
  9.7 mm, max 93.1 mm. Cause: with the radius fixed the length is ill-conditioned in the chord near a half circle,
  dL/dc = 1/√(1 − (c/2r)²); 43 % of arcs with c/2r ≥ 0.99 are over 3 mm. Finer radius (A) does not help (9.2 %
  over 3 mm), because endpoint rounding alone is as ill-conditioned. Signed sagitta at 1 mm (B): max 2.0 mm, 10.6 %
  of garments over 1 mm, none over 3 mm, −5.3 tokens per arc. Signed sagitta at 0.1 mm (C): max 1.30 mm, 0.19 %
  over 1 mm, none over 3 mm, −3.5 tokens per arc. Lines, quads and cubics are within 1.3 mm (endpoint floor).
- **Problem**: the ground truth as written in the text fails the project's own 3 mm seam check on 10.5 % of
  garments and the 1 mm pass level on 30.8 %, from the encoding alone. A pattern that is sewable by construction
  must decode to one the sewability metric passes; with the radius form it does not, so the metric on arcs is
  unreliable (D-037) and a reviewer can show the GT failing the paper's own check. The 20 Nov freeze is the last
  point at which the vocabulary can change.
- **Options**: (a) keep the radius form and state the arc error as a known cost; (b) sagitta at 1 mm; (c) sagitta
  at 0.1 mm; (d) three-point arc, costed as larger than (c) with the same bound.
- **Decision**:
  1. (c). The arc item becomes `["arc", s]`, s the signed sagitta at 0.1 mm, |s| > c/2 meaning the large arc,
     sign by the side of the bulge; mirrored panels flip the sign. Endpoints stay at 1 mm. This bounds every edge
     type at the same 1.3 mm floor and costs fewer tokens than now. (b) is rejected because it leaves 10.6 % of
     garments over the 1 mm pass level, the level the metric reports on. (a) is rejected because the cost is in the
     GT, not in a model.
  2. Order of work, each step gated on the one before:
     (i) schema change in sewable/gen/schema.py (`_edge_tokens`, `_decode_edge`, JSON schema, EBNF,
     `_reflect_edge`), with tests: round trip over all 225,185 garments with max decoded length error ≤ 1.3 mm
     on every edge type, a mirror test on arcs in reflected panels, GT schema rejection 0 on the full census;
     vocabulary named v2 in the data card with the v1 item kept for reference.
     (ii) 10K ablation of the F1p recipe on the new encoding, same ids, seed 0, 930 steps, on the shared card,
     paired on the 502 clean val against F1p: P and R not more than 1 pp below F1p (0.981 / 0.982), seam_equal
     ≥ 0.975, schema rejection ≤ 2 %, plus one new row with the decoded arc-length error distribution of the
     predictions. Perturbed and sparse val of the same ablation reported as records.
     (iii) if (ii) passes, rebuild the freeze sets in v2 (train mix, val, test, probes on the three conditions of
     D-040); that build is the 20 Nov freeze. If (ii) fails, stop and report; the fallback is a freeze on the
     current encoding with the arc error stated as a known cost, not option (b).
  3. Generator v1 is not stopped and not retrained on the booked card. It finishes, its 500-record val subset is
     generated on the three conditions as D-040 says, and those numbers are kept as the encoding-v1 reference and
     as the full-data pace and recipe check. The paper's generator numbers come from a retrain on the v2 freeze
     (generator v2), which needs a second exclusive booking, a lead item below.
  4. CPU during the v1 run: the schema work, tests and 10K builds run now at nice 19 and one thread; the full
     225K rebuild waits until the v1 val generations finish (about 9 Nov) unless the step pace stays within 10 % of
     43 s with it running. The census slowed v1 to 51 s/step for 30 min, which is the limit of what is accepted.
  5. The sewability metric computes arc lengths from the decoded geometry once v2 is in; until then the D-037
     caveat on arcs stands and F1's shown lengths, which are exact, are not affected by any of this.
  6. sft/freeze, freeze_len, freeze_pert, freeze_mix and the freeze_sparse evaluation splits stay until the v2 build
     is verified and the v1 three-condition eval is done; then the cleanup C re-proposal of D-040 covers them.
- **Reason**: the error is a conditioning fault of the representation, measured on the whole corpus and
  reproduced through the real round trip; the fix is cheaper in tokens and leaves one floor for all edge types.
  Doing it after the freeze would freeze a GT that fails the metric the paper rests on.
- **Lead items**: (1) a second exclusive booking of physical GPU 2 for generator v2, about 64–72 h of training plus
  about 13 h of three-condition val generation, to start once the v2 freeze build is verified, expected between 15
  and 20 Nov; the 18 Dec generator gate holds if training starts by 24 Nov. (2) The group announcement for the
  current booking may need extending to about midday 9 Nov Pacific (D-041).
- **Affected**: sewable/gen/schema.py and its tests, every SFT build from v2 on, docs/data_card_freeze.md
  (vocabulary v2, arc item), reports/arc_length.md (ruling noted), the ablation report (new 10K arm), plan §4,
  worklog, paper claim text (arc lengths bounded at the endpoint floor).
- **Verification**: round-trip test output over 225,185 garments with max error ≤ 1.3 mm committed with the schema
  change; the 10K ablation paired row with n and interval; the data card names the vocabulary version of every set.
- **Note (2026-11-07, executor's (i) interim, 1,000-garment pilot)**: the 1.3 mm figure in item 2 (i) came from the
  502-record val; on the full set the existing cubic item reaches 1.37 mm, unchanged by this decision. The bound is
  restated as the endpoint floor: two endpoints rounded to 1 mm can move a length by at most √2 ≈ 1.41 mm, so the
  (i) test passes when every edge type's max decoded length error over the 225,185 garments is ≤ 1.5 mm, arcs
  included, with each type's full-set max stated in the data card. Anything above 1.5 mm on any type is reported
  before (ii) starts. Near-flat arcs (|s| < 0.05 mm) decoding as lines is accepted; the encoder writes them as lines
  too, so that encode(decode(text)) reproduces the text, and the count is recorded. Incident recorded: a unit-test
  run at 02:54 EST loaded a kernel on physical GPU 1 (shared card, not the booked one) for a few seconds; no process
  stayed; later runs set CUDA_VISIBLE_DEVICES empty. Test suites run without GPU access from now on. The one failing
  test, test_pipeline_xpbd drape strain 0.1026 against < 0.1, fails on the unchanged checkout as well; it is the
  simulator path, not a primary-metric dependency, and is left as a recorded pre-existing failure, not fixed now.
- **Note (2026-11-08, (i) passed, commit ec70f0c)**: full round trip over 225,185 garments, max (p99) mm: arc 1.30
  (0.92), line 1.31 (0.83), quad 1.41 (0.89), cubic 1.43 (0.91), all within 1.5; near-flat arcs written as lines
  2,434; non-idempotent texts 0; GT schema rejections 0; 4,503 of 4,503 sampled texts conform to the grammar; mirror
  tests pass. (ii) builds started 8 Nov 00:17 EST from a detached worktree at ec70f0c; the v1 checkout stays
  unpulled until v1 ends. Card note: the executor reports the lead's instruction, given in its own session, that any
  free card of the four may be used; physical GPU 1 holds other users' processes, so (ii) trains on physical GPU 5
  (visible 2), shared, same seed and recipe. The exclusive rule of D-036 still applies to GPU 2 only. The (ii) gate
  result is now expected 8 Nov about 18:00 EST after a 17 h outage of the executor session; v1 at step 4,631 of 6,606
  at 00:15 EST, 47 s/step, end about 9 Nov 05:00 EST, three-condition val done about 9 Nov 18:00 EST, so (iii)
  starts then and 20 Nov holds.
- **Note (2026-11-08, (ii) gate passed, commit 803371a)**: f1p_v2 on the 502 clean val, view b, paired against F1p
  in v1: P 0.9814 (+0.05 [−0.20, +0.30]), R 0.9827 (+0.11 [−0.13, +0.35]), seam_equal 1.000, rejection 0.2 % (−1.20
  [−2.39, −0.40]); ease +1.31 [−1.03, +3.94], gather −0.21 [−1.31, +0.88]; carried gathers kept 116 of 162 (v1 108).
  All four conditions of item 2 (ii) are met and no row is worse beyond its interval. Decoded arc-length error on the
  same 502 garments, v1 then v2: all arcs p99 12.7 / 0.94 mm, max 38.2 / 1.03, over 3 mm 164 / 0; stitched arcs over
  3 mm 28 / 0. Perturbed val, paired against F1p: P +0.15, R +0.07, seam_equal +0.05, rejection +0.20, all within
  noise. Rulings: (1) (ii) passes and vocabulary v2 is the freeze vocabulary. (2) (iii), the v2 freeze rebuild, may
  start as soon as generator v1's training ends, without waiting for its val generations, at nice 19 with a thread
  count of the executor's choice that keeps the val generation pace within 10 %; it is not gated on the sparse row,
  which is a record. (3) One row is unexplained, the perturbed gather ≤ 3 mm share +12.5 pp [+8.0, +16.7] (0.586
  against 0.461). It is not counted as a gain. The executor reports whether it comes from the model, from the grader's
  reference geometry, or from the perturbed arcs themselves being less distorted in v2 (with the radius form a
  perturbed chord moves the arc length several times over, with the sagitta it does not); the (iii) build is not
  declared verified before that answer is in the report. (4) If the answer is the third cause, the perturbed
  condition in v1 and in v2 are not the same input on arcs, and v1 and v2 numbers on perturbed input are not
  compared row against row in the paper; the generator v1 reference is then read on clean only for cross-encoding
  comparison.
- **Note (2026-11-08, item (3) of the gate note answered, commit a12bf4a)**: the +12.5 pp row was the grader's
  reference geometry, an executor error: the first v2 perturbed grade measured residuals against the clean view
  instead of the perturbed one. Regraded on the perturbed view: gather ≤ 3 mm share 0.445 against 0.461, −1.65
  [−3.45, +0.11], within noise; P, R, recall and rejection do not use geometry and were unaffected. The third cause
  exists but is small: shown stitch lengths are identical in v1 and v2 (28,100 stitched edges, none differ), while
  the length decoded from the text is off by up to 47.2 mm on stitched arc edges in v1 perturbed and at most 1.03 mm
  in v2; changing the reference moves the whole gather row by 0.6 to 0.9 pp. Rulings: (1) the answer is accepted and
  the (iii) build is no longer held on it. (2) The executor's narrower comparison rule replaces item (4) of the gate
  note: geometry-free rows (P, R, per-type recall, rejection) compare row against row across encodings on every
  input; geometry-measured rows (gather residual, ratio guard) only with the reference named, and the generator v1
  reference for those rows is read on clean. (3) From the freeze on, the default reference for geometry-measured
  rows is the geometry shown to the model in the same input condition, decoded in v2. (4) The grader gets a check
  that the view set's input condition and vocabulary match the prediction set's, failing loudly otherwise, before
  any generator v1 or v2 number is graded; the wrongly graded file is deleted at the next cleanup. (5) The
  vocabulary stamp meta.vocab = "sgsl-2" on every record and stats file (faf6159) is accepted as the verification
  means of item 2 (i).

## D-043 The server GPUs need no booking: the exclusive-booking conditions of D-036 and the lead items on announcements are withdrawn
- **Date**: 2026-11-08 (the lead, in the supervisor session: "这里的gpu不需要预约，有空的就能用，四张都可以").
- **Problem**: D-036 tied generator training to an exclusively booked physical GPU 2 with a group announcement, and
  D-040 to D-042 carried lead items on extending that window and on a second booking for generator v2. The lead
  states that none of the four cards needs booking and any free card may be used.
- **Options**: (a) keep the booking rules; (b) withdraw them and keep only the rules that protect other users and
  the runs.
- **Decision**:
  1. (b). No booking, no announcement and no lead approval is needed to use a card. The lead items of D-040, D-041
     and D-042 on the announcement window and on the second booking are closed.
  2. Still in force: never stop or disturb another user's process; a job of ours takes a card that is free when it
     starts and pins it with CUDA_VISIBLE_DEVICES; shared datasets stay read-only; heavy CPU jobs run at reduced
     priority while a training of ours is running (D-040 item 5); the worklog records card, start, expected end.
  3. Independent jobs may run in parallel on free cards at the executor's choice, including generator v1's three
     val generations and the records of the v2 ablation. Parallel jobs must not share a card with a training run of
     ours.
  4. Generator v2 starts on any free card as soon as the v2 freeze build is verified and the grader check of the
     D-042 note is in; no further ruling is needed to start it. Config as generator v1 (D-036 rule 1, D-038), on
     the v2 train mix, with checkpoint-5500 kept; the second-epoch rule of D-036 rule 4 stands and now needs only
     a ruling, not a booking.
  5. Preference when several cards are free: one with no other process, since a shared card slows a 64 to 72 h run.
- **Reason**: the booking rule was the supervisor's assumption, not the server's rule; it would have left a card
  idle between v1 and v2 and held work that can run in parallel.
- **Affected**: D-036 rules 2 to 3 (booking parts), lead items of D-040 to D-042, worklog, the executor's schedule.
- **Verification**: the worklog shows each job's card and that no other user's process was on it at start or was
  touched.

## D-044 Generator v1 is accepted as the encoding-v1 full-data reference; its convergence is read from checkpoint-5500 before any second epoch of v2 is considered
- **Date**: 2026-11-09 (executor's status of 07:30 EST, commit e74d6e2).
- **Numbers checked**: generator v1 ended 9 Nov 00:03:58 EST at step 6,606, eval loss 0.00327 (0.0101 at step 500,
  0.0049 at 2,936, 0.0038 at 4,631, 0.0033 at 6,402), final adapter and checkpoints 5,500 to 6,606 on disk. 500
  records of the full freeze val, v1 encoding, grader view check on, view = the prediction's own records:
  clean P 0.9884, R 0.9887, rejection 0.4 %, seam_equal 1.000, ease 0.927, gather 0.951, mirror 0.998, dimension
  1.000, split seams 0.975; perturbed P 0.9748, R 0.9761, rejection 0.0 %, seam_equal 0.999, ease 0.798, gather
  0.921, mirror 0.998, split seams 0.946; sparse P 0.9844, R 0.9838, rejection 0.6 %, seam_equal 1.000, ease 0.885,
  gather 0.938, mirror 0.992, split seams 0.964. Not paired with the 10K arms (different 500 records); against the
  10K F1p numbers the reading is clean about +0.7 pp, perturbed about +2 pp on P and R, ease on perturbed 0.683 →
  0.798. f1p_v2 sparse record, paired against F1p v1: ΔP +0.15 [−0.16, +0.49], ΔR +0.18 [−0.12, +0.51], S1 share
  0.47 % against 0.75 %, −0.28 pp [−0.87, +0.20]; all intervals contain 0. v2 freeze build: sparse main and the six
  probe sets written and checked (same ids, targets, perturbation record, vocab stamp; probe round trip max 1.37 mm,
  idempotency failures 0, GT rejections 0); the len and pert main builds were killed by the 128 GiB memory cap of
  our user slice with three main builds at once, an executor error, rerun one at a time from 07:17 EST.
- **Problem**: what generator v1 is used for now that the freeze vocabulary is v2, whether its result changes the
  plan for v2, and how the D-036 second-epoch rule is read.
- **Decision**:
  1. Generator v1 is accepted as the encoding-v1 full-data reference. Full data gives the expected gain over the
     10K arm, largest on perturbed input, and schema rejection stays under 1 % on all three conditions. Nothing in
     it argues against the recipe, so generator v2 starts as ruled in D-043 with no change: one epoch, same config,
     v2 train mix.
  2. D-036 rule 4 reading for v1: checkpoint-5500 is generated on the same 500 records, clean and perturbed, on
     free cards other than v2's, and compared with the final adapter. This does not gate v2's start. It answers
     whether the last 1,100 steps still moved P or R by more than 1 pp; if not on either condition, a second epoch
     for v2 is not planned and checkpoints of v2 before 5,500 need not be kept beyond save_total_limit.
  3. The S1 row for v1 on the freeze sparse val (injected GT seam_equal predicted ease or gather, with the
     neighbour and untouched rows) is computed as a record.
  4. The three v1 rows are written into one generator report (reports/generator_v1.md) with the conditions, n, the
     encoding, the grader commit and the cross-encoding rule of D-042; geometry-measured rows are stated with their
     reference and read on clean only when set beside v2.
  5. Builds check their memory against the 128 GiB cap of our user slice before running in parallel; the cap goes
     into the data card's build notes.
  6. After the v2 freeze check passes and item 2's generations are done, the executor proposes the cleanup list for
     the encoding-v1 sets (sft/freeze, freeze_len, freeze_pert, freeze_mix, freeze_sparse evaluation splits, the
     wrongly graded file, 10K ablation sets no report cites as reproducible input). The 500-record v1 val subsets,
     all predictions, grades and the v1 adapters stay. Nothing is deleted before my approval of the list.
- **Reason**: v1 has done what D-036 and D-042 asked of it, a full-data check of pace and recipe and a reference
  across encodings; the remaining question it can answer cheaply is whether the run had converged.
- **Affected**: reports/generator_v1.md (new), worklog, data card build notes, the cleanup proposal.
- **Verification**: the report holds the three condition rows and the checkpoint-5500 against final rows with n;
  the worklog shows the cards used and that v2's card was not shared.

## D-045 The v2 freeze check passes on a structural criterion, generator v2 starts with one epoch; no second epoch is planned from the checkpoint-5500 rows
- **Date**: 2026-11-09 (executor's message of 20:20 EST; rebuild finished 10:22 EST).
- **Numbers checked**: every v2 set has the same ids, targets and perturbation record as its v1 twin and
  meta.vocab sgsl-2 on every record. Records that differ from the v1 twin once arc items are masked: len train
  1,535 of 211,374 (0.73 %), pert train 1,366 (0.65 %), val 36 to 45 of 5,722, test 30 to 39 of 5,732, probe_seen
  41 to 44 of 5,337 (at most 0.82 %), probe_unseen 6 of 584 (1.03 %) in all three conditions. With arc and line
  items both masked, 0 records differ in any set. freeze_v2_mix train 211,374 records, 105,748 perturbed, same
  sha1 half as freeze_mix. Builds one at a time, 97.1 and 98.4 GB peak. checkpoint-5500 minus final on the same 500
  records, paired 95 % intervals: clean P −0.01 pp, R −0.03 pp, rejection 0, ease −0.26 [−1.14, +0.43], gather
  −0.09; perturbed P −0.04 pp [−0.27, +0.18], R −0.05 pp [−0.27, +0.18], rejection 0, ease −2.29 pp [−5.40, +0.56]
  (0.775 → 0.798), gather +0.77 pp [0.00, +1.72]. Generator v1 S1 on the 500 sparse records: injected 1 of 1,062
  (0.09 %), neighbours 0 of 555, untouched 1 of 9,038.
- **Problem**: the check script's own bar (under 1 % of records differing outside arc items) fails on probe_unseen
  by one record, so the waiter did not start generator v2 and about ten hours passed; whether the checkpoint-5500
  rows call for a second epoch of v2.
- **Options**: (a) hold v2 until the bar is met, which cannot happen since the differences are by design; (b)
  replace the count bar by a structural criterion and start; (c) drop the near-flat rule so that no arc becomes a
  line.
- **Decision**:
  1. (b). A count of differing records was the wrong kind of criterion. Near-flat arcs (|s| < 0.05 mm) written as
     lines were ruled in the D-042 note of step (i), so records differing in line items are expected, and their
     share depends on how many near-flat arcs a set happens to hold. The criterion is now: outside arc items, the
     only differences from the v1 twin are edges that are an arc in v1 and a line in v2. The masked comparison
     shows this at record level and is accepted as passing. Generator v2 starts now on visible 1 with the config of
     a63284c unchanged, one epoch.
  2. One confirmation at edge level is recorded while v2 trains, at nice 19, not gating the start: in every
     differing record each edge is either the identical item or (arc in v1, line in v2, same endpoints, |s| below
     0.05 mm in the geometry of that condition), and the count of such edges per set is written into the data card
     §5. If any edge falls outside these two cases, v2 is stopped and I am told at once.
  3. The check script takes the structural criterion in place of the 1 % bar, so that a rerun exits 0 for the
     right reason.
  4. No second epoch is planned for v2. The rule of D-044 item 2 is on P and R, and neither moved by more than
     0.05 pp on either condition; eval loss was flat over the same steps. The per-type rows are a record: on
     perturbed input ease rose 2.3 pp and gather fell 0.8 pp over the last 1,106 steps with P and R unchanged,
     which reads as movement along the ease and gather boundary on the smallest classes, not as a model still
     learning. The ease interval contains 0.
  5. To see whether that row repeats, generator v2's checkpoint-5500 is compared with its final adapter on the
     perturbed 500 records only, on a free card after v2 ends. A continuation of v2 comes back to me only if ease
     on perturbed moves by more than 1 pp in the same direction with its own interval excluding 0, or the mean of
     the v1 and v2 differences over the same 500 records does. Otherwise the question is closed.
  6. The v1 S1 row is accepted as the encoding-v1 full-data record (0.09 % injected), unpaired with the 10K arms.
  7. A failed check that holds a multi-day job is reported to me when it is seen, with the failing row, without
     waiting for the next status.
  8. The v2 sets are the freeze candidate. The freeze is declared when item 2 is recorded and the data card lists
     each file with its record count and sha256.
- **Reason**: the check verified what matters (ids, targets, perturbation record, vocabulary stamp, and that all
  differences are the ruled arc-to-line rewrite); holding a 3.5-day run for a threshold that the design itself
  crosses buys nothing. A second epoch costs 3.5 days and the evidence for it is one small-class row whose interval
  contains 0 against a second row moving the other way.
- **Affected**: check script, data card §5 and file list, reports/generator_v1.md §4 wording (the rule is on P and
  R; per-type rows are a record), worklog, generator v2 run.
- **Verification**: the worklog gives v2's card, start time and expected end; the data card holds the edge-level
  counts and file hashes; the check script exits 0 on the v2 sets under the new criterion.
- **Note, 9 Nov 21:00 EST (generator v2 running; edge check tolerance; cleanup list)**: generator v2 started 9 Nov
  20:35 EST on visible 1 (physical GPU 2), checkout a63284c, one epoch, 6,606 steps, expected end 13 Nov 05:00 to
  09:00 EST; D-045 committed in d0dbfbf.
  1. Edge check tolerance. The sagitta recomputed from the v1 text carries the 1 mm rounding of endpoints and
     radius, so it cannot reproduce the exact value the builder used. An arc-to-line edge passes when the smallest
     sagitta consistent with that rounding is below 0.05 mm, as the executor proposes, with a hard limit added: a
     recomputed |s| of 0.1 mm or more (one quantum of the v2 item) is a failure whatever the rounding allows. The
     data card gives, per set, the count of arc-to-line edges, how many passed only within rounding, and the
     largest recomputed |s|. For scale, a line in place of an arc of sagitta s on chord c is short by about
     8s²/3c, under 0.003 mm at s = 0.1 mm and c = 10 mm.
  2. Cleanup approved, to run after the edge check and the structural recheck have finished: sft/freeze (all
     splits), freeze_len train, freeze_pert train, freeze_mix train, and grade_v2_cleanview_WRONG.json (its number
     and cause are in reports/arc_length.md §9). About 11.5 GB.
  3. Kept, beyond the executor's list: every encoding-v1 evaluation split, that is the val and test files of
     freeze_len, freeze_pert and freeze_sparse and all encoding-v1 probe sets (about 750 MB together). An
     encoding-v1 row on test or on the unseen-design probe may be wanted beside generator v2 in the encoding
     ablation, and the cost of keeping them is small. All predictions, grades, v1 adapters and every 10K ablation
     set stay as proposed.
  4. Before deleting, the worklog or the data card records for each deleted file its path, record count and
     sha256, and the commit and command that rebuild it. After deleting, the executor confirms generator v2 is
     still stepping and lists what remains under sft/.

## D-046 Data and vocabulary freeze declared on 9 Nov 2026 (the 20 Nov gate), on the sixteen vocabulary-v2 files of data card §7
- **Date**: 2026-11-09 (executor's message of 21:05 EST, commit f465e9b).
- **Numbers checked**: edge-level check over 14 set pairs, 0 failures; every changed edge is a v1 arc written as a
  line on identical endpoints, with names, vertices and everything outside the edge lists identical; largest
  recomputed |s| 0.054 mm (len and pert train), under the 0.1 mm limit; edges passing only within rounding 64, 64,
  2, 4, 2, 2 and 0 elsewhere; arcs written as lines 4,598 in len train and 4,226 in pert train, 26 in each unseen
  probe. Structural recheck passed 20:57 EST with other differences 0 in every set; the mix rebuilt to a temporary
  copy is byte-identical to the file generator v2 reads. Data card §7 lists 16 files with record counts and sha256:
  train 211,374, val 5,722, test 5,732, probe seen 5,337, probe unseen 584 in each of the three conditions, and
  freeze_v2_mix train 211,374 (105,748 from pert, 105,626 from len). Cleanup done 21:01 EST as approved, with
  path, count, sha256 and rebuild command of each deleted file in data card §8; generator v2 still stepping after
  it (step 37 at 41.6 s/step).
- **Problem**: the conditions of D-045 item 8 are met; what exactly is frozen and what the freeze forbids.
- **Decision**:
  1. The freeze is declared. Frozen are: the geometry-text vocabulary sgsl-2 and the constraint-graph schema as
     built at faf6159; the source filter and the split assignment of ids; the three input conditions with their
     settings (D-002, D-039) and the mix rule (sha1 half); the sixteen files of data card §7, identified by their
     sha256.
  2. From now on a change to any of these is a decision in this log, not a rebuild. A rebuild for any other
     reason must reproduce the recorded sha256 or stop and report.
  3. Model choices (recipe, checkpoint, epochs, decoding settings) are made on val only. Test and the unseen
     probe are read for reported rows after those choices are fixed, and no choice is revisited on their numbers.
     The 500-record val subset stays the standing generator check.
  4. Not frozen: training configs, the solver, the grader and reports. A grader change that moves any reported
     row requires regrading every row set beside it, with the grader commit named.
  5. A defect in the frozen data found while generator v2 trains comes to me at once with its size, since a
     corrected freeze costs a 3.5-day retrain and the earlier it is known the cheaper.
- **Reason**: the v2 build matches its v1 twin in everything but the ruled encoding change, the files are
  identified by hash, and the paper generator is already training on them; declaring now, eleven days ahead of the
  gate, makes that state binding instead of leaving a window in which the sets could drift.
- **Affected**: data card (status line: frozen 9 Nov 2026, D-046), worklog, all later reports cite the freeze by
  D-046 and the sha256 list.
- **Verification**: the data card states the freeze and its date; sha256 of the files on the server match §7 at
  the next check the executor runs before grading generator v2.
