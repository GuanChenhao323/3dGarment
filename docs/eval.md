# Evaluation (R5): `sewable/eval`

Metrics, baseline converters, the E0–E5 harnesses, the simulation-success (SSR) reliability statistics and the
layered manufacturability index (direction-3 "index and re-evaluation" layer). Protocol text: proposal v5 §4.8
(`docs/proposal/FYP-2026-038_Proposal_v5_EN.pdf`); gates: `docs/METHOD.md`, `docs/PLAN.md`.

```
python scripts/eval_e0.py --config configs/eval_e0.yaml          # E0 spike (go/no-go)
python scripts/eval_e1.py --config configs/eval_e1.yaml          # E1 main comparison
python scripts/eval_e2.py ... eval_e5.py                          # E2 editing, E3 solver, E4 SSR reliability, E5 forms
python scripts/seam_census.py --loader aipparel --inputs DIR --out OUT
python scripts/eval_e0.py --synthetic --out /tmp/e0              # offline smoke test (any protocol), never a result
```
Every harness is a thin orchestrator: other packages (`harvest`, `solver`, `check`, `compile`, `pipeline`, `gen`)
are imported late; a missing package or data path is recorded in `summary.md` → "Messages" and the dependent step
is skipped, never silently replaced. Outputs: CSV/JSON + `summary.md` + `result.json` in `out_dir`.
When `sewable.check` is unavailable, E1/E2/E3 fall back to a **seam-length T2 proxy** (labelled `t2_proxy` in every
row; SPR is then not computed).

## 1. Protocols

| | what | inputs (server) | outputs | needs |
|---|---|---|---|---|
| **E0** spike, weeks 1–2 | harvest 200 GCD samples: per-type counts, seam coverage, 0.5 mm self-consistency; Qwen3-VL-4B pilot (10k images) constraint P/R; seam census on 5,000 GT and 500 outputs each of AIpparel, SewingLDM, SewFormer, geometry-only base | harvest output dir, pilot predictions, GCD spec tree, baseline output dirs | `constraint_stats.json`, `pilot_pr.csv`, `seam_census.csv`, `census_summary.json`, `gates.json`, `gt_projected.csv`, `family_a_table.csv` | harvest (or its output), gen pilot predictions |
| **E1** main comparison | arms: ChatGarment; AIpparel, SewingLDM, SewFormer, base (geometry only); base + projection repair; ours; ± compact mirror. Axes: fidelity (Hungarian 2D IoU/CD, stitch F1, 3D Chamfer after draping), sewability (SPR, T2, CAD seam-length check n ≥ 600/arm), coverage. Primary endpoint: paired exact McNemar on T2 pass, ours vs base, n = 2,000 | test shards, per-arm prediction dirs, draped vertices, coverage JSON | `per_sample.csv`, `arms.csv`, `primary_mcnemar.json`, `pareto.png`, `strata_*.csv` | check (else proxy); pipeline output for 3D Chamfer |
| **E2** editing | 50 edits on 20 harvested GT designs via `solver.edit.apply_edit`; success = all constraints preserved (≤ 0.1 mm, converged, no unsolvable set) ∧ SPR; geometric change; runtime; vs regeneration (ChatGarment, AIpparel editing prompts) | shards, precomputed regeneration outputs | `edits.csv`, `regeneration.csv` | solver, check |
| **E3** solver | B0 unmodified, B1 iterated independent rules, B2 global optimisation, B3 dependency-neighbourhood solver; matched budgets; joint pass, introduced defects, deviation, runtime, unsolvable-set rate | shards (+ injected seam defects 2/5/10 mm) | `solver_runs.csv`, `solver_summary.csv` | solver |
| **E4** SSR reliability (pre-registered) | 1,000 fixed patterns, same bodies/placement; Sim A (GCD Warp fork) × 3 seeds + offline threshold sweeps, Sim B (C-IPC subset), Sim C (our XPBD); test–retest, cross-simulator κ/PABAK/McNemar/CIs; SSR vs SPR association; 200-pattern expert triage | per-run diagnostics JSONL per simulator/seed, SPR per pattern | `ssr_sweep.csv`, `reliability.json`, `triage_form.csv` (+ sealed key), `preregistration.md` | pipeline (Sim C), GCD fork (Sim A), C-IPC (Sim B) |
| **E5** verifier validity + physical sewing | 3 pattern makers × ≥ 150 stratified patterns (defect localisation, P/R/κ per check); 4 designs × {base, ours}, identical compile profile, 8 knife-cut garments, 2 tailors × 4 garments in randomised order, ≥ 150 seams coded by a third person; mixed-effects logistic regression (garment random intercepts) | designs' patterns (optional) | `randomisation.csv`, `blinding_key_SEALED.json`, `blinding_log.csv`, `crf_seams.csv`, `seam_predictions_SEALED.csv`, `expert_form.csv`, `expert_key_SEALED.json`, `codebook.md`, `analyse_e5.py` | physical study |

**E0 go criteria** (`configs/eval_e0.yaml: gates`): harvested constraints cover ≥ 90 % of seams; pilot constraint
recall ≥ 0.8; **relative seam census (D-007)**: some free-form arm's transferred-intent fail fraction
(`frac_fail_transferred`, D-003) is ≥ `freeform_plain_gt3_min` (0.10) **and** ≥ `freeform_vs_gt_ratio` (3.0) × the
GT fail fraction at the same CONVENTIONS §4 rule among GT seams judged by their declared (harvested) intent
(`census_summary.frac_fail_declared`). With fewer than `gt_min_patterns` (2,000) GT patterns the census gate is
`unknown` (the 200-garment pilot reports `unknown`); a spec-tree GT without graphs has no declared intent and is
`unknown` too. GT plain > 3 mm against `gt_plain_gt3_max` (0.02) is still reported (`gt_plain_gt3_reported`,
`gt_exceeds_reported_max`) but is a finding about GCD, never a no-go. Census rows and `n_patterns` are keyed by the
sample id (the design id stays in column `design`), so default- and random-body garments of one design count
separately. A criterion without data is `unknown` (overall `incomplete`), never `no-go`; the rule text is in
`gates.json`.

**E0 reported-only blocks (D-007).** *GT-projected arm* (`gt_projected: {enabled, limit: 2000}`, also run in
`--synthetic`): every GT item with a harvested graph is solved with `SolverConfig(move_budget='report')`;
`gt_projected.csv` per pattern, and under `census_summary.json["gt_projected"]` / `result.json`: n, acceptance rate
(`solver.accepted`), fail fraction of the projected seams under the same census rules (expected 0) and the
`displacement_stats(result, original=pattern)` distribution (median of per-pattern medians, p95 of per-pattern p95,
max). Never ground truth, never a gate. *Harvest freeze* (`constraint_stats.json["freeze_criteria"]`, non-gating block
`harvest_freeze` in `gates.json`): (a) harvested coverage ≥ 0.90; (b) family-B share = seam relations with residual
> `freeze_family_b_mm` (5 mm) on stored geometry, < 1 %; (c) on `meta.reinstantiation.match` garments, seam relations
with residual > 0.5 mm vs those with |`meta.program_mismatch_mm`| > warn_tol (reported for `freeze_warn_tols_mm`
[0.5, 3.0] and for `meta.program_warning`, judged at `freeze_warn_tol_mm`): precision and recall ≥ 0.95; relations
without program info are counted in `n_without_program_info`. The per-type 0.5 mm pass rate and `family_a_table.csv`
(design `upper / wb / bottom` × seam panel family: relations, count > 0.5 mm and > 5 mm, median residual) are
reported alongside.

**E5 design.** Each tailor sews every design once and two garments per arm; arms alternate across designs and are
swapped between tailors; order per tailor randomised with a recorded seed. Garments carry opaque codes. The predicted
mismatch and declared intent per seam are kept in a sealed sheet and copied into the CRF only after the outcome
columns of a garment are complete, so the coder is not cued to the arm (ours predicts ≈ 0 mm). Outcome:
`needs_intervention = intervention_code ≥ 2` (codebook). Model: `logit P(y) ~ arm + predicted mismatch + tailor +
(1 | garment)` with statsmodels `BinomialBayesMixedGLM`; without statsmodels the documented fallback is a logistic
GLM with **design** fixed effects + tailor (garment fixed effects would absorb the arm, a garment-level factor) and
a garment-cluster bootstrap CI for the arm coefficient (`protocols.analyse_e5`).

## 2. Metric definitions (`sewable/eval/metrics.py`)
All 2D comparisons are made after **centroid alignment** of each panel outline (panel frames are arbitrary across
formats).
- **Panel matching**: Hungarian assignment on C[i,j] = centroid-aligned symmetric Chamfer between boundary samples
  (every 2 mm of arc length). Names and order are ignored.
- **2D IoU**: per matched pair, exact even–odd scanline rasterisation on a common 2 mm grid (no shapely; robust to
  non-convex panels). `iou_mean` averages over **gt** panels with unmatched = 0; `iou_matched_mean` over pairs.
- **2D Chamfer (mm)**: ½ (mean_a min_b ‖a−b‖ + mean_b min_a ‖a−b‖) per matched pair, averaged.
- **Panel count accuracy**: 1 if #panels equal (AIpparel "#Panel Accuracy"). **Edge count accuracy**: matched pairs
  with equal edge count / #gt panels (stricter than AIpparel's per-correct-panel definition; the per-pair rate is
  `edge_count_acc_matched`).
- **Stitch P/R/F1**: edges of matched panels matched by Hungarian on centroid-aligned edge Chamfer; a predicted
  stitch is a TP if it maps onto a gt stitch (unordered edge pair, flip ignored).
- **3D Chamfer**: symmetric mean NN distance (cKDTree); `reduction='sum'` gives the sum convention.
- **Coverage**: fraction of out-of-template designs a method can represent (and that are valid), Wilson CI.
- **SPR**: no T1 or T2 `fail` (CONVENTIONS §8.4). A T0 fail (T1/T2 skipped) counts as an SPR fail.
  **T2 pass** (primary endpoint): no T2 fail, and T2 actually evaluated.
- **Seam census**: per stitch both sew-line arc lengths, |ΔL|, declared intent (graph relation, else `stitch.type`,
  else `plain` flagged `intent_missing`; never inferred from the measured ratio), status under CONVENTIONS §4;
  summary = distribution of plain-seam |ΔL|, fractions > 1 mm and > 3 mm. Each row carries `intent_source` =
  `declared | gt_match | unmatched`. **Free-form baselines (D-003)**: `sewability.intent_transfer` maps each
  predicted stitch onto a GT stitch with the stitch-F1 matching (Hungarian panels + edges, centroid-aligned
  Chamfer) and borrows the GT's declared relation (provenance `derived`, `meta.source='gt_match'`; the ease/gather
  long side follows the edge map, never the measured lengths); unmatched stitches stay `seam_equal` with
  `intent_missing`. `transfer_census_summary` reports per arm `frac_unverifiable` (no declared intent, no GT match),
  **`frac_fail_transferred`** (main number: §4 fail share among GT-matched seams; gate `freeform_plain_gt3_min`)
  and `frac_unexplainable` (share with 1.08 < long/short < 1.10, a lower bound no intent explains; never sets intent).

## 3. Manufacturability index (`index.py`)
A layered **diagnostic, not a scalar**: `format` (T0 hard, T3 hard when evaluated, compiled provenance census),
`sewability` (T1, T2 hard; T2g and warnings soft; worst seam), `solvability` (converged and no unsolvable set; hard
when evaluated), `nesting` (T4 utilisation, soft), `simulation` (T5 / pipeline outcome, seam-alignment error,
penetrations; soft, never a hard fail because of E4). Status `fail` if any hard layer fails, `incomplete` if a hard
layer is not evaluated, else `pass`. Layers are not commensurable, so no weighted sum is provided.

## 4. Simulation success: six definitions (motivation of E4)
From `docs/PRIOR_WORK.md` §2 item 3 and proposal §3.3. `stats.SSR_DEFINITIONS` recomputes the ones with a predicate
from stored per-frame diagnostics (`threshold_sweep`); the others are listed in `stats.NON_COMPUTABLE_SSR`.

| source | definition of success | recomputable here |
|---|---|---|
| GarmentCodeData [2] | fewer than 1.5 % of vertices moving, bounded body/self collision counts, within 2,400 frames (threshold triple) | yes (`gcd_threshold_triple`; motion threshold and collision bounds to VERIFY against the GCD sim config) |
| Design2GarmentCode [8] | ratio of "successfully simulated garments" | no predicate |
| GarmentWeaver [13] | "successfully simulated" | no predicate |
| GarmageNet [14] | draping "without observable self-collision, body-collision, sliding errors" (observational) | no |
| Garment Particles [17] | "completing the draping simulation without errors" | yes (`particles_completes` = not crashed) |
| PatternGSL [15] | passes a fixed Warp protocol (sim_fps 60, substeps 10, max_sim_steps 2400) | yes (`patterngsl_fixed_warp`) |
| ChatGarment [7] | "stitching failure rate" | no predicate |
| ours (pipeline D3) | < 1.5 % of vertices move > 0.3 mm per frame within 2,400 frames | yes (`ours_xpbd`) |

Same method, different numbers across papers (different definitions and test sets): AIpparel 73.9 % (GarmentWeaver)
vs ~80 % (Garment Particles); SewingLDM 61.4 % (GarmentWeaver) vs 0 % failure (own paper [10]); SewFormer 76.3 %
failure (GarmentX [55]) vs 4.3 % (ChatGarment [7]) vs 81.2 % success, i.e. 18.8 % failure (PatternGSL [15]).

Diagnostics record (one simulation run): `{"id", "sim", "seed", "crashed", "motion_grid_mm": [...],
"moving_frac": [[fraction of vertices moving more than m_k at frame t]], "body_collisions": [...] | int,
"self_collisions": [...] | int, "n_frames", "completed"}`. Storing the fraction over a small motion grid per frame
(instead of per-vertex displacements) makes offline sweeps cheap; values between grid columns are interpolated,
which keeps SSR monotone in the threshold.

## 5. Statistics, sample sizes and power (`stats.py`)
Cohen's κ, PABAK, Fleiss' κ; McNemar exact (two-sided binomial), mid-p, χ² with/without continuity correction;
Wilson and percentile bootstrap intervals (paired / cluster resampling); test–retest across seeds; cross-simulator
matrix; association (φ, κ, the "sim success but SPR fail" cell, Spearman / point-biserial vs worst |ΔL|);
Connor (1987) McNemar power; IRLS logistic regression; `write_prereg(cfg, path)`.

- **E1 primary** (paired McNemar, α = 0.05 two-sided). Discordant probabilities p10 (ours pass, base fail) / p01:
  0.15 / 0.03 → n = 96 for 80 % power; 0.10 / 0.03 → 206; 0.06 / 0.03 → 783; 0.05 / 0.03 → 1,568 (power 0.89 at
  n = 2,000). n = 2,000 therefore detects a 2-point net difference with small discordance; n ≥ 600 per arm for the
  CAD check gives power 0.69 at 0.06 / 0.03 (secondary, reported with CIs).
- **Proportions**: Wilson half-width at p = 0.5 is ±7.9 points for n = 150, ±4.0 for 600, ±3.1 for 1,000, ±2.2 for
  2,000 (±4.8 / 2.4 / 1.9 / 1.3 at p = 0.9). E4's 1,000 patterns give SSR to ±3 points per definition.
- **E5**: ≥ 150 seams in 8 garments are clustered; the effective sample size is closer to the garment count for
  garment-level effects. The arm effect is reported with a garment-cluster interval and interpreted as an estimate,
  not as a confirmatory test; the seam-level relation between predicted and walked mismatch is the validity result.
  Expert calibration: 150 patterns × 3 raters gives per-check P/R to about ±8 points at 0.5.

## 6. Baselines (`baselines.py`)
Loaders read **published output files**, convert to mm, CCW loops (CW reversed, stitch refs remapped), take stitch
pairs from the output and leave intent undeclared (`type='unknown'`, `meta['label']='plain'`); `baseline_graph`
makes them `seam_equal` (provenance `derived`). Missing fields → `meta['loader_report']['unknown']`; invalid refs →
`dropped`; no stitches → `policy='reject'` (`strict=True` raises). Assumptions sit in one dict per loader
(`*_ASSUMPTIONS`, each marked "VERIFY against released code"):

| loader | file layout | assumptions to verify |
|---|---|---|
| `load_chatgarment`, `load_garmentx`, `load_garmentgpt` | GarmentCode `<name>/<name>_specification.json` decoded from the predicted config / parameters | file naming; cm units; that GarmentGPT's decoder writes this format |
| `load_aipparel` | (A) GCD spec JSON; (B) token JSON `{panels: [{name, rotation, translation, edges: [{cmd, end, params, tag}]}]}` | cm; `end` absolute with v₁ = 0; command names; relative controls; arc params `[radius_rel, large_arc, right]`; stitch = shared `<tN>` |
| `load_sewformer` | (A) GCD spec JSON; (B) NeuralTailor tensors `outlines (N_p,N_e,4)`, `rotations` quaternion, `translations`, `stitch_tags`, `free_edges_mask` | cm, de-standardised; `(dx, dy, cx, cy)`; zero rows = padding; quaternion xyzw; mask True = free; tag threshold 1.0 |
| `load_sewingldm` | 29-D edge vectors (N_p, N_i, 29) | column layout (edge 2, quad 2, cubic 4, circle 4, type 2, tag 3, mask 1, reversal 1, attach 3, rot 4, transl 3); type code; circle radius absolute; reversal flag not interpreted |
| `load_patterngsl` | `{meta: {scale σ}, panels: [{id, vertices, edges: [{type, params, samples}]}], stitches}` | v_local = v/σ in cm; translation not normalised; relative params and samples; cubic fit for sample-only curves |

`register_baseline(name, loader)` adds a method. `fixtures.py` writes a `Pattern` in every assumed format (used for
round-trip tests); `tests/fixtures/eval/` holds hand-written tiny files per format.

## 7. Server vs physical study
- **Server (automatic)**: E0 harvest/census, E0 pilot (GPU), E1 all axes except the CAD seam-length check, E2, E3,
  E4 (Sim A/C on GPU, Sim B on a C-IPC subset), the index.
- **Manual / licence**: CAD import and CLO seam-length check on a stratified sample (n ≥ 600 per arm, educational
  licence); coverage judgements for out-of-template designs (precomputed JSON).
- **Physical**: E4's 200-pattern expert triage, E5 expert calibration (3 pattern makers) and the sewing study
  (knife-cut garments, 2 tailors, coder). The harness only writes and reads the forms.
