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
