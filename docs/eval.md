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

## 8. E0 result (2026-10-31, `reports/status_2026-11-06.md`)
Numbers only; definitions are in §1–§2 and `docs/DECISIONS.md` (D-002, D-003, D-007, D-025 to D-028). Code 875f6fe
(D-026/D-027 decoding and census), training 5240e7f, report fcf3adf / f9ba126, acceptance b091234. Test split: 486
garments, 482 constrained records (4 `too_long` at `max_target_tokens` 4,000), 453 geometry-only records (33
`too_long`). Server outputs: `~/sim_outputs/e0_pilot_d019/`, `e0_pilot_d025b/`, `pilot4b/`.

**Gates (primary: frozen D-019 targets).**

| criterion | value | threshold | n | verdict |
|---|---|---|---|---|
| harvest seam coverage | 1.000 | 0.90 | 2,000 pilot garments | go |
| constraint recall, clean (precision 0.879) | 0.879 | 0.80 | 482 | go |
| five-type macro recall, clean (D-002) | 0.789 | 0.60 | 482 | go |
| five-type macro recall, perturbed (overall recall 0.872) | 0.787 | weak-go line 0.40 | 482 | full go |
| trivial floor recall (all stitches seam_equal) | 0.583 | reported | 482 | |
| census, geometry-only `frac_fail_transferred` | 0.174 | 0.132 (3 × 0.044, 2,430 GT); 0.142 (20k) | 452 parsed | go |
| harvest freeze | met | | | |

Per-type recall, clean / perturbed: ease 0.592 / 0.624, gather 0.382 / 0.363, mirror 1.000 / 0.998, dart 1.000 /
1.000, dimension 0.973 / 0.948; seam_equal 0.983 (not in the five-type macro). Secondary (D-025 targets,
`e0_pilot_d025b`): recall 0.869, macro 0.780 (ease 0.553, gather 0.375, mirror 1.000, dart 1.000, dimension 0.973),
perturbed macro 0.778, floor 0.580, go.

**Census (D-003, D-007; free-form arms only, D-028).** Census GT 2,430 patterns = 2,000 pilot + 430 test garments
not in the pilot (56 overlap).

| quantity | value |
|---|---|
| geometry-only fail over matched seams (gate value) | 0.174 |
| geometry-only unverifiable share (no GT match) | 0.306 |
| fail over all seams, bounds (unverifiable all pass / all fail) | ≈ 0.12 / ≈ 0.43 |
| GT fail fraction, 2,430 patterns; 3× | 0.0443; 0.132 |
| GT fail fraction, the 452 garments the geometry-only arm covers; 3× | 0.0437; 0.131 |
| GT fail fraction, 20k harvest (D-025); 3× | 4.74 %; 0.142 |
| external baselines (AIpparel, SewFormer, SewingLDM) | not run (no weights or outputs) |

**Schema rejection (D-026, denominator 482 per arm).**

| arm | rejected | graded pass | graded fail | reasons | stitches without seam relation |
|---|---|---|---|---|---|
| clean | 0.299 (144) | 0.253 | 0.448 | stitch_without_relation 144 | 511 / 13,687 = 0.037 |
| perturbed | 0.268 (129) | 0.004 | 0.728 | stitch_without_relation 128, edge_in_two_relations 3 | 476 / 13,687 = 0.035 |

Bare stitches per rejected pattern: p50 4, p90 6, max 14. gather_below_floor (D-027): 0. Clean parse (no decoder
problem record): clean 0.664, perturbed 0.680 on test; val (128, step 750) clean 0.773.

**Perturbed arm, two labelled rows (D-028).** Same predictions, identical P/R.

| label | graded pass | plain > 3 mm | declared fail fraction |
|---|---|---|---|
| sewability of the perturbed input pattern as shipped | 0.004 | 0.573 | 0.600 |
| declaration agreement with the design geometry (clean GT geometry) | 0.276 | 0.067 | 0.171 |
| clean arm, for reference | 0.253 | 0.061 | 0.177 |

Solver projection is solver v1 (4 Dec), not computed at E0.

**Gather (D-027, 2,279 GT gathers on test; residual |La / r_pred − Lb| on GT geometry).**

| arm | full recall | type recall | type-correct | residual p50 / p90 mm | ≤ 3 mm | |Δr| ≤ 0.10 |
|---|---|---|---|---|---|---|
| clean | 0.382 | 0.765 | 1,744 | 9.9 / 54.3 | 0.271 | 0.518 |
| perturbed (clean geometry) | 0.363 | 0.688 | 1,568 | 10.1 / 67.6 | 0.318 | 0.538 |

Training-target r: 42,188 gathers in 9,925 records, 1,237 distinct values, top ten 10.6 %, mode 1.1 (the floor), 179
values at 0.01 rounding.

**Val curve (128 val records).**

| step | clean P / R | clean parse | clean gather R | perturbed R | perturbed gather R |
|---|---|---|---|---|---|
| 250 | 0.861 / 0.848 | 0.672 | 0.283 | 0.820 | 0.242 |
| 500 | 0.871 / 0.869 | 0.719 | 0.240 | 0.846 | 0.244 |
| 750 | 0.876 / 0.878 | 0.773 | 0.370 | 0.862 | 0.396 |

**Scope.** The `too_long` drops are the largest garments: constrained arms 4 of 486 (median 24 panels / 72 stitches),
geometry-only 33 (median 24 panels / 68 stitches, smallest 18 / 55). Training build: 86 of 10,995 garments dropped
(constrained), 646 (geometry-only).

### Frozen v2 source agreement and hidden length damage

Use the same 500 designs and the intact unrounded harvest for all four generation arms. The source audit checks each garment's full-match counts against the pinned grader. It measures the declared relation on the unrounded outline, its encoded clean counterpart, and the supplied input. The geometry baseline uses the deployed 1 mm equality band and 1.10 gather threshold.

```bash
root="$HOME/sim_outputs/gen_v2_val"
data="$HOME/sim_outputs/sft"
out="$root/frozen_source_fidelity"
mkdir -p "$out"
for arm in clean pert sparse ckpt5250_pert; do
    test -f "$root/$arm/complete" || continue
    python scripts/score_frozen_source_fidelity.py \
        --arm "$root/$arm" --clean "$root/clean" \
        --rules "$root/val_rules/selected.jsonl" --out "$out/$arm.json"
done
for view in len sparse pert; do
    for method in attributed own; do
        prefix=shape
        if [ "$method" = own ]; then prefix=own; fi
        python scripts/measure_oracle_damage_visibility.py \
            --clean "$data/freeze_v2_len/sft.val.jsonl" \
            --view "$data/freeze_v2_$view/sft.val.jsonl" \
            --clean-audit "$out/clean.json" --shape-method "$method" \
            --prior "$root/panel_shape_prior/clean16000.npz" \
            --pairs "$root/panel_shape_prior/sewn_partner/pairs.npz" \
            --out "$out/${prefix}_visibility_$view.json"
    done
done
```

Length damage means at least one side differs from its own clean encoded length by more than 3 mm. The consistency stratum requires both native and encoded clean seam-line residuals within 3 mm. The declaration is available only to the evaluator. Each shape proposal uses input panel geometry and visible stitch topology. Sample each of the two edges at five parameters including the endpoints. Shared geometric points count once per occurrence, so report these as seam samples. A restored length meets the 3 mm tolerance on both sides.

For the independent validation, register the first 500 distinct neutral designs after excluding the first 500, the registered 128, and the first 16,000 training rows. This confirmation uses the clean encoded geometry as its reference. Run `register_shape_holdout.py --train <clean-train> --valid <clean-val> --previous <replication128/clean.jsonl> --out <roster.json>`. Fit `paired_panel_prior.py fit --partner opposite --train <clean-train> --validation <clean-val> --out <opposite.npz>`. Use the visibility command above with `--roster <roster.json>` in place of `--clean-audit`, and add `--trace-hidden`. Run it once with the existing sewn neighbor, once with `--opposite <opposite.npz>`, and once with that file and `--shuffled-opposite`. The latter controls for the support and topology of the alternative model. `compare_hidden_repairs.py --baseline <sewn.json> --challenger <opposite.json> --out <paired.json>` pairs seam identities and bootstraps whole garments.

### Correcting repeated predicted gather factors

Run `pool_gather_factors.py --records <view.jsonl> --predictions <raw.jsonl> --policy localized --out <run>` on each completed arm. The `majority` control uses the 3 mm sewing-line tolerance without the isolated-segment test. The localized policy requires a strict majority within 1 mm of the median observed factor and at least one segment within 1 mm of the original prediction that deviates by over 3 mm from the median. All segments share the predicted directed panel pair and factor, each edge participates once, and each stitch has one declaration. The policy uses visible lengths only.

For the native edit intervention, run `solve_transferred_gather_edits.py` with the original cohort arguments, the localized predictions, a new output directory and `--baseline-predictions <original-raw.jsonl>`. This verifies the factor intervention against the original predictions and reuses the archived single-dimension parity checks on every unchanged arm. `audit_alternative_edit_checks.py --study <alternatives> --fields <field-results> --clean <clean-val> --sparse <sparse-val> --out <checks.json>` rechecks both exported drafts and each inferred outline against the original program. The checks on inferred outlines must reproduce their in-memory status. The fixed-body drape comparison reuses the independent A/B references and any candidate with the same geometry checksum from the baseline simulation study.

### Two native alternatives and simulation repeats

Use the same clean training prefix, fixed feasibility cohort, disjoint donor list and canonical vertex order throughout. The original study uses the frozen v1 sparse predictions. Compare the following on matching garment IDs.

1. Replay the archived peer correction with `pool_gather_factors.py --policy leave_one_out`, using the same records and predictions as the localized policy. For the edit comparison pass `--factor-policy leave_one_out --baseline-predictions <original-raw.jsonl>` to the transferred solver. Verify decoded predictions against the archived peer run and audit each exported geometry.
2. Fit `fit_parallel_panel_edits.py --train <clean-train> --valid <clean-val> --holdout <independent500.json> --out <regular.json>`. Run `solve_transferred_gather_edits.py` with its original source, queries, priors and predictions, adding `--primary-response --regular-panels <regular.json>`. Compare `regular_only_ease`, `anchored_secondary_ease` and `joint_response_ease` using `audit_alternative_edit_checks.py --policy <policy>`. Each includes the matched length graph. For an input-selected confirmation, supply the original exclusion rosters and `--regular-receivers <regular.json>` to `prepare_routed_edit_drapes.py`. Evaluate all eligible receivers without truncating at twelve, replay their fixed-fullness CAD edits and select the largest feasible native alternative pair under the existing protocol.
3. Run `bound_ambiguous_edits.py --source <paired-exports> --fixed <native-replays> --fields <solver-output> --policy <policy> --out <bounds>`. The reference vectors exclude both primary seam edges and the secondary measured edge. Report the maximum absolute error over A and B, the error in their difference, and half the native separation. Omitting the fields argument scores the original exported solver outputs.
4. Simulate with `drape_ambiguous_program_edits.py simulate` using the same body, native simulation configuration and texture. For a new solver use `--baseline-study <paired-exports> --baseline-results <previous-drapes> --field-study <solver-output> --field-policy <policy>`. Reuse requires an identical geometry and simulation protocol. Run its `score` action after all arms finish. Use `trace_alternative_material_edges.py --source <paired-exports> --study <drapes> --config <simulation-yaml> --donor-fields <solver-output> --fixed <native-replays> --intersections --out <material-metrics>`. Keep reference A1, A2, B1 and B2 distinct. Use the material positions, 15 long chords and rest-length-normalized chords. Record repeat ranges and the exact self-intersection counts near the measured edge. For draped bounds add `--drapes <drapes> --config <simulation-yaml> --donor-fields <solver-output>` to step 3.
5. Use `run_alternative_drape_crossover.py --help` for the matched-initialization experiment. Register all eight combinations of four source states and two target drafts for each garment, and retain matched cold controls and simulator quality checks.

For a diagnostic on a misclassified requested seam, repeat the joint solver with `--oracle-requested-seam repair`, `edit` or `both` into separate directories. Check that the recorded substitution matches the single targeted edge pair, recheck all constraints on the exported alternatives, and compare worst-target and response errors with the untouched predictions. The substituted declaration uses the program label and is excluded from deployable scores.

### Estimating a damaged seam from other pattern edges

Use `evaluate_contextual_seam_lengths.py --train <clean-train> --view <name> <input-jsonl> <prediction-jsonl> --out <new-directory>`. Repeat the view argument for clean, sparse and broad inputs. The original model comparison uses the v1 generator and the previously localized v1 sparse predictions. For a geometric control, pass the literal `length` in the prediction slot. For the disjoint 500 garments, add `--roster <opposite_panel/holdout/roster.json>`. For 128 preselected input records set `--limit 128`. Candidate pairs have an observed long/short ratio from 1.05 to 1.15. The model masks both observed seam lengths. Exact panel and stitch topology determines support. Fit on at least 32 clean training designs and calibrate on at least 12 other designs, partitioned by design hash.

Compare the default ridge estimate with `--robust-context`, which retains 99 percent of standardized training variance and fits latent coordinates using a Huber loss on the supplied edges. Add `--outline-context` to include the endpoint chords of unstitched edges. The replacement rule requires an edge-specific 95th-percentile calibration error of at most 3 mm and observed disagreement above the greater of that error and 1 mm. Add `--prior <panel.npz> --pairs <sewn-neighbor.npz>` to require a proposed movement on the same edge exceeding 1 mm in the same direction. Add one or more `--calibrate-source <perturbed-train-jsonl>` arguments to include the reconstruction errors of matched corrupted training views against their clean twins. Paired summaries resample 500 whole garment IDs when running the 500-garment studies. Report the change against the specific model or rule supplied for that arm.

For the two-dimension CAD comparison use the existing joint solver with `--edit-length-evidence <view>_edits.json`. This holds repair fixed and applies the indexed proposal only to the requested seam. Run the same bounds and independent export checks. For a single-dimension test of every candidate, run `trace_contextual_edit_failures.py --view <input-jsonl> --clean <clean-val> --predictions <generator-jsonl> --prior <panel.npz> --pairs <sewn-neighbor.npz> --bands <nominal.json> --proposals <ungated-edits.json> --corroborated <shape-gated-edits.json> --out <results.json>`. Compare solver acceptance, achieved dimension and original-program checks at zero and +5 mm on the same repaired input. A rejected step keeps the starting geometry.

To register independent v2 confirmation, supply the geometry-only, shape-corroborated proposals to `register_contextual_promotions.py register --roster <independent500.json> --records <view> --evidence <view>_edits.json --out <study>`. Only candidates that retain the geometric long-side direction can change under this policy. Generate the registered inputs with the frozen final adapter and its original chunked inference protocol. Use `register_contextual_promotions.py score --out <study> --raw <candidate-predictions.jsonl>`. Every candidate, including an abstention when the generator already predicts a gather, belongs in the result. There is no full-graph scoring claim for ungenerated garments. The registered rule has zero effect on all other seams by construction.

For the 3D test on the changed gather itself, run `compare_primary_gather_neighborhood.py --study inferred <original-drapes> --study corrected <corrected-drapes> --fixed <native-replays> --config <simulation-yaml> --out <scores>`. The two studies must share identical independent reference states and the unchanged length-graph controls. The program resolves the native stitch from the two requested panel edges and verifies the rebuilt simulation mesh. At 32 short-edge arclength positions, follow each side of the join 5, 15 and 30 mm into the cloth. Compare each simulation with both correct reference repeats, using the intersection of valid material locations across all arms. Report their repeat discrepancy and RMS discrepancy for each target separately.

For the single-dimension comparison, supply `--dataset <shared-GCD-directory> --export <study>` to `trace_contextual_edit_failures.py`. All candidates enter the flat-pattern audit. Export for draping only when the original, promoted and clean program solvers all accept zero and +5 mm with dimension error at most 0.1 mm, and the two clean program edits also pass all three structural and sewing check levels. The positive or negative change in the candidate's program checks does not enter eligibility. The reference solves the original program on the clean encoded paper using the same numerical requests as the two candidates. Run `run_paired_drape.py --contextual-edit-study` and then `--edit-reference-only` in a separate repeat directory. Use `trace_panel_edit_neighborhood.py --methods original promotion` for the registered primary seam.
