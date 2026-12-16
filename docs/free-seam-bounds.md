# Which generated drawings can the endpoint solver repair?

We return to the 500 [paired development images](paired8-results.md). Both adapters generated their own panels and stitch addresses. We keep each adapter's original geometric matching. This is a **privileged diagnosis** on the complete subset. A complete drawing matches every stitch in both directions. We substitute the independent construction declarations at all matched addresses. The 500-image analysis overlaps the 388-image development ablation. Counts across adapters describe outputs and may include the same image twice.

## What the budget rules out

| Model | Inputs | Rejected | Complete | Raw miss | Single-step miss | Excluded by bound | Recovered in six steps or fewer | Unresolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry | 500 | 26 | 141 | 82 | 39 | 37 | 2 | 0 |
| Program | 500 | 32 | 126 | 68 | 33 | 32 | 0 | 1 |

A miss means at least one directed residual exceeds 3 mm on the original correspondence. These counts do not include failures of cutting geometry, T2 or subsequent rematching as separate criteria. The [one-step counts](../reports/paired8_failures.csv) agree with the earlier declaration exchange. The last three columns partition these misses. No design satisfying all directed requests in one step lost that status under iterative refinement. [Machine-readable counts](../reports/free_bound_scores.csv).

The [length bound](activate-ease.md#bound-and-scope) relaxes shared endpoints. A single excluded pair suffices to rule out simultaneous satisfaction. Across the two runs, the 154 excluded pairs contain 111 gather, 19 ease and 24 equal-length requests. These are counts among excluded pairs. They do not estimate the risk of exclusion given a particular relation type.

The solver fixes circular arcs and interior controls and allows 10 mm L1 travel per vertex. A certificate says nothing about changing a pairing, editing a control point, reallocating boundary edges, or drawing a different pattern. Matching itself can be ambiguous. We make no global claim about a source design's manufacturability.

## Reproduction

Use the archived image prediction, validation declaration and address-table directories described in [the development study](draft-edge-transfer.md). The head directory is a private study output under the user's home. Run in the research checkout with the project and scripts on PYTHONPATH. No shared images are read by these diagnostics.

```bash
twice() {
  python -B "$@" --first && python -B "$@"
}
twice scripts/bound_free_seams.py "$validation" "$refs" "$lookup" "$head"
cmp "$head/seam_bounds/all/scores.csv" reports/free_bound_scores.csv
```

## Source check and model warnings

For each excluded pair we checked the same declared request on the original reference vertices. Eight of 82 Geometry pairs and eight of 72 Program pairs also failed there. Even restricting to complete outputs where **every** reference request passed at 3 mm leaves 27 of 114 Geometry drawings and 26 of 101 Program drawings excluded. At least one excluded pair has a passing source in 35 and 30 outputs respectively. Some source seams are inconsistent, so the full counts cannot all be attributed to generation error.

We ran the same bound on the model's requested relations without reading the independent declarations. The [warning table](../reports/free_alert_scores.csv) compares alerts to reference-based exclusions on complete drawings. The comparator uses an outer bound. An output without a certificate might still fail.

| Drawing and requests | Complete | Reference exclusion | Model alert | Both | Same offending seam | Flagged excluded pairs |
|---|---:|---:|---:|---:|---:|---:|
| Geometry, Procedure | 141 | 37 | 27 | 24 | 21 | 49 / 82 |
| Program, Procedure | 126 | 32 | 26 | 21 | 20 | 45 / 72 |
| Program, Emitted | 126 | 32 | 25 | 22 | 19 | 48 / 72 |

Only 16 of the 72 excluded Program pairs had an emitted instruction that passed the independent type, donor and amount test. A warning can locate an inconsistent edge while proposing the wrong remedy. The complete subset itself requires references to identify. A usable selector must run on every input and preserve failures.

```bash
twice scripts/check_bound_signals.py "$validation" "$refs" "$draw" "$lookup" "$head"
cmp "$head/bound_alerts/all/scores.csv" reports/free_alert_scores.csv
```

## Selecting between two drawings

A warning could be useful even when it cannot supply the repair. We replayed the same two candidates for all 500 images. Native is Program executing its own instructions. Table is Geometry executing Procedure. Both use the original one-step solver. This requires both adapters and their decoding costs. Native wins ties. The fallback chooses Table when Native fails and Table is available. All other policies use this fallback first. They retain a failed Native output if both fail. With both available, the bound switches only if Native is flagged and Table is clear. The equal-bound control temporarily treats every stitch as plain for selection. Maximum compares the largest pre-solve seam residual under each candidate's own requests. Post compares the number of unsatisfied own requests after solving. We saved each choice before reading the outcome files. These are exploratory replays of known development images.

| Selector | Table chosen | T2 | Verified | Joint | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Native only | 0 | 108 | 76 | 64 | .6712 | .6105 |
| Table only | 500 | 109 | 76 | 63 | .6802 | .6267 |
| Fallback | 22 | 109 | 76 | 64 | .7014 | .6331 |
| Equal bound | 44 | 118 | 79 | 67 | .7012 | .6388 |
| Own bound | 59 | 122 | 82 | 69 | .7011 | .6388 |
| Post | 167 | 122 | 82 | 69 | .6999 | .6445 |
| Maximum | 225 | 124 | 84 | 69 | .7015 | .6547 |

[Counts](../reports/free_choice_scores.csv) and [paired comparisons](../reports/free_choice_pairs.csv) include ten double rejections. Against Fallback the bound gains six verified designs and loses zero. Post verifies exactly the same designs as the bound. Against Maximum the bound gains three and loses five.

A [follow-up control](../reports/free_max_scores.csv) fixes the two final outputs and varies only the requests used to compute the maximum. Under plain equality on both candidates, 83 verify. Using Procedure on both candidates gives 85. Native and Table using their own requests give 84, gaining three and losing two against equality and gaining two and losing three against Procedure. The [paired intervals](../reports/free_max_pairs.csv) for both differences include zero. Choice can improve on failure handling alone, but these data do not isolate an advantage for the emitted semantics. We keep the single-model comparison for the main experiment.

```bash
twice scripts/choose_free_drawing.py "$validation" "$draw" "$head"
twice scripts/score_free_choice.py "$lookup" "$head"
twice scripts/review_max_choice.py "$validation" "$draw" "$head"
twice scripts/review_max_choice.py "$validation" "$draw" "$head" --lookup "$lookup"
```

## Does iteration help on generated requests?

The separate 388-image ablation reuses ranks 113–500 of the same development stream. We replay each model's own generated connectivity, the original independent initial mapping, and the exact same requests for both solvers. New positions were sealed before grading. Iteration permits up to six steps with a shared path limit, freezing arc endpoints and keeping the original local acceptance checks. We retain all generation and matching failures. The three panels of evidence below are T2, whole-design verification and a failed T1 cutting check. Each entry runs from single step to iteration. Lower is better for cutting failures.

| Drawing and policy | T2 | Verified | Cutting failures |
|---|---:|---:|---:|
| Geometry, Equal | 72 → 79 | 47 → 50 | 43 → 66 |
| Geometry, Procedure | 78 → 80 | 54 → 56 | 25 → 50 |
| Geometry, Mixed | 77 → 80 | 55 → 57 | 26 → 44 |
| Program, Equal | 72 → 77 | 45 → 46 | 39 → 64 |
| Program, Procedure | 79 → 80 | 56 → 56 | 23 → 46 |
| Program, Mixed | 79 → 80 | 56 → 56 | 24 → 43 |
| Program, Emitted | 82 → 83 | 58 → 58 | 31 → 50 |

For Program with Emitted, 13 additional drawings satisfy their own instructions. The independently verified set does not change. Mean panel IoU drops by .000466 (paired bootstrap interval −.000796 to −.000174). The bound on movement and protection of satisfied instructions do not guarantee cut validity. Keep the single-step baseline. [Original counts](../reports/draft_execution_scores.csv), [iterative counts](../reports/free_refined_scores.csv) and [paired changes](../reports/free_refined_pairs.csv) use the same units and outcomes.

```bash
twice scripts/reproject_free_drawings.py "$validation" "$draw" "$head"
twice scripts/grade_free_refinement.py "$validation" "$refs" "$draw" "$lookup" "$head"
for key in scores pairs; do
  cmp "$head/refined_scores/all/$key.csv" "reports/free_refined_$key.csv"
done
```
