# Allocating fabric across a pair before closing the outline

In the [amount study](generated-amount-exchange.md), the solver could not realize the full reference on 50 of 62 completely matched nonmodal designs from an independent closure. Here we let the same rule influence the drawing earlier. Our [registration](../reports/daily/2026-12-13.md) holds fixed Plain's generated actions, unclosed Free vectors, predicted Separate roles and amounts, curve controls, placement, data and training budget. Only length allocation changes. No reference is used to choose the drawing.

## One variable per predicted gather

Let D and R be the originally predicted donor and receiver arc lengths. The two target lengths are (rs, s), with r the predicted ratio and s the amount to sew on the receiving side.

* Orthogonal chooses s₀ = (rD + R) / (r² + 1). This is the [earlier Separate control](geometry-controls.md).
* Donor fixes the donor's target at D, giving s = D/r.
* Receiver keeps s = R.
* Outline jointly chooses s across all gathers to reduce vertex movement during closure.

All four keep ordinary seam targets at the pair mean. Target lengths may differ from realized lengths. All use the same two passes of [vector rescaling and panel closure](panel-vectors.md). For each drawing with a predicted gather we require exact replay of the independent Free drawing and of Orthogonal before generating alternatives. All 500 inputs remain in the denominator.

### Outline update

Write X(s) for the resulting panel vertices, Xᶠ for the independent closure. We minimize the sum over gathers of (rs−D)² + (s−R)² plus the sum of squared Euclidean distances of all vertices from Xᶠ. Both terms are in square millimeters. We restrict each coordinate to the interval between D/r and R to avoid moving both endpoints' targets in the same direction.

Our [one-step update](../scripts/allocate_material.py) measures the Jacobian J of the complete closure by central differences at s₀, using at most 0.25 mm per direction. Given the diagonal matrix W with entries √(1+r²), it solves the box-constrained least squares problem

```text
minimize ‖W δ‖² + ‖X(s₀) − Xᶠ + J δ‖²
subject to min(D/r, R) ≤ s₀ + δ ≤ max(D/r, R).
```

The linear term in the original length penalty vanishes at s₀. We re-evaluate the nonlinear closure at step fractions 1, 1/2, 1/4, 1/8 and 0 and keep the lowest actual cost. This protects the combined objective, without guaranteeing smaller individual displacement, better agreement with the reference, or successful projection.

Each method then receives the same 10 mm L1 vertex budget relative to its own closed drawing. The full motion from Xᶠ can exceed 10 mm. The [common-start experiment](common-start.md) remains the comparison at a fixed total budget.

## Independent rematching

| Allocation | Mean final RMS (mm) | Mean final maximum L1 (mm) | Above 10 mm | IoU | Stitch F1 | Complete | T2 | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orthogonal | 9.223 | 30.256 | 384 | .701204 | .712701 | 183 | 179 | 111 |
| Donor | 10.024 | 35.357 | 396 | .699179 | .712056 | 184 | 179 | 111 |
| Receiver | 12.325 | 47.251 | 407 | .700177 | .706885 | 181 | 179 | 111 |
| Outline | 9.012 | 29.338 | 383 | .701245 | .712751 | 183 | 179 | 111 |

Among 327 designs with a predicted gather, Outline reduced final RMS motion relative to Orthogonal on 322. It increased RMS on none at the recorded micrometer precision. Over all 500 inputs, the mean difference was −0.211 mm (95% paired interval −0.281 to −0.155). Peak motion within a design is less predictable. It decreased on 175 and increased on 88, with a mean change of −0.918 mm (−1.354 to −0.569). The largest final displacement was 421.382 mm for Outline. This long tail precludes interpreting the update as a uniformly small edit. Motion from the model's own free drawing measures preservation of that drawing. Reference agreement is measured separately.

All four allocations passed T2 on the same 179 designs and verified the same 111, including 78 with exact contour graphs. Only one of the 303 designs with a nonmodal gather verified. Outline minus Orthogonal was +.000041 for reference IoU (−.000158 to +.000237) and +.000050 for stitch F1 (−.003272 to +.003387). We cannot conclude improved reference fidelity from the lower RMS motion. These comparisons use the actual correspondences for each generated drawing. For continuity with the [earlier study](geometry-controls.md), the pinned columns in the main table use the prior late-closure mapping of 8,983 pairs.

## Feasibility at the original Free addresses

A separate [fixed-address audit](../reports/allocation_capacity.csv) uses the 8,974 initial Free matches throughout, including the same 62 completely matched designs requiring a nonmodal gather. For each closed drawing we solve three linear programs that minimize the maximum vertex L1 movement in the [existing deformation family](generated-amount-exchange.md). They impose either the independent reference, the model's predicted rules, or both sets on the same vertices. No solution is passed back to the generator.

![Admissible lengths for two distinct ratios and the counts of feasible designs](../paper/allocation_capacity.svg)

| Initial drawing | Reference feasible / 62 | Predicted feasible / 62 | Jointly feasible / 62 | Actual output meets both / 62 | Reference errors / 8,974 |
|---|---:|---:|---:|---:|---:|
| Free | 12 | 16 | 1 | 0 | 1,702 |
| Orthogonal | 27 | 60 | 3 | 1 | 979 |
| Donor | 27 | 59 | 3 | 1 | 977 |
| Receiver | 27 | 62 | 3 | 1 | 999 |
| Outline | 27 | 60 | 3 | 1 | 979 |

Early allocation can make a predicted program geometrically achievable while still missing the target. For Receiver, every one of the 62 drawings can meet its prediction. Twenty-seven can meet the reference in isolation. Only three can meet both simultaneously. Thus 24 have two separately feasible instruction sets with no common solution under this model and budget. This obstruction persists even when the budget is sufficient for either set in isolation. A geometric feasibility check on the emitted program alone is an inadequate criterion for selecting it.

The earlier and later projections have different starting points. The improvement over Free cannot be attributed to a fixed-budget correction. We retain Orthogonal as a simple comparison. Outline is useful to limit average movement of the generated drawing. We have no evidence here for a verification advantage. Further allocation variants are unlikely to resolve the disagreement in requested amounts. The [figure generator](../scripts/plot_allocation_capacity.py) uses synthetic ratios on the left and the aggregate audit on the right.

The [conflict analysis](ratio-set-coverage.md) isolates incompatible seams in these 24 drawings and tests whether alternative ratios help on the same drawings.

## Reproduction

Use the [common-start archives](common-start.md#reproduction), including the earlier signed-feed predictions. Assign Balloc to a fresh directory in the server home. The two grading commands are independent.

```bash
set -e
run_both scripts/draw_allocations.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$F/draw" "$Balloc/draw"
run_both scripts/grade_allocations.py "$PAIR" "$REF" "$Balloc/draw" "$H/draw" "$H/grade" "$F/draw" "$F/grade" "$Balloc/grade"
run_both scripts/audit_allocation_capacity.py "$H/draw" "$H/grade" "$F/draw" "$J/blind" "$J/grade" "$Balloc/draw" "$Balloc/capacity"
PYTHONPATH="scripts:." python -B -m pytest -q -p no:cacheprovider tests/test_allocate_material.py tests/test_allocation_tables.py
```

In the [summary](../reports/allocations.csv), pre_um and end_um sum per-design maximum L1 displacements before and after projection from Xᶠ. The RMS columns sum per-design root mean squared Euclidean displacements over all vertices. Divide by 1,000 and by the design denominator to get millimeters per input. Rejections contribute zero displacement and zero fidelity. The peak column reports the largest individual end displacement. The [paired intervals](../reports/allocation_pairs.csv) use 10,000 paired design resamples with seed 1212. Differences in motion are in millionths of a millimeter. These exploratory intervals condition on one trained model.
