# Holding the generated donor fixed

The [layout lookup](action-lookup.md) recovered every additional whole design verified by Separate over Post, but Separate missed fewer individual reference seams. Here we hold the model's generated geometry, actions, predicted gather locations and donor directions fixed. We change only the requested ratios. We registered the contrasts in the [December 13 log](../reports/daily/2026-12-13.md) after inspecting the number of repeated generated layouts.

## Controls

* Own replays Separate from the [independently closed drawing](common-start.md). The grader checks the archived scores and conditional counts.
* Median reads the 10,000 training streams. For each predicted donor, it takes the median log ratio of training gathers with the same normalized action stream, opening position and donor. Without observations it tries the [local signature](action-lookup.md) and donor, then all training gathers. Ratios are clipped to [1.1, 3]. It never changes the selected side.
* Exchange uses a donor vector from a development image with the identical normalized generated stream and identical directed gather addresses. The transfer includes every ratio in that design. We enumerate every compatible source, including the target. This is a diagnostic of association conditional on the predicted structure. Its use of other development predictions prevents treating it as a standalone deployment method.
* Assisted copies the independent declared ratio only when both methods already agree on a gather and its donor. All other operations, including false positive gathers, remain as predicted. This diagnostic uses reference information during scoring. It is not an optimum over possible solutions.

All methods retain 500 inputs including 15 rejections. Each projection has the same 10 mm vertex L1 budget. Our primary diagnostic counts reference gathers outside the 1.1 mode (absolute tolerance 0.000001) that have a match, a correct donor and a final reference residual at most 3 mm. A missing or reversed pair contributes zero. Requested length error is the initial donor length times the absolute difference of inverse ratios. This conditional statistic uses only correct donors. The grader checks all initial matched pairs after solving. Whole verification requires complete matching, all residuals within tolerance, clean cuts, T2 and stable independent rematching. Only candidates passing the first three gates need the expensive T2 and rematching checks. No standalone T2 or silhouette improvement is inferred here.

## What improved?

There were 2,463 reference gathers outside the 1.1 mode in 303 designs. Only 971 had both generated endpoints matched. Of these, 747 had the correct predicted donor. For the training prior across all 2,174 predicted gathers, 1,434 used the full-layout key, 684 used the local key and 56 used the global fallback.

| Amount | Request within 3 mm | Correct donor and final pass | Final pass regardless of role | Errors on all 8,974 matched joins | Verified / 500 | Verified / 303 |
|---|---:|---:|---:|---:|---:|---:|
| Own | 149 | 125 | 134 | 1,702 | 83 | 0 |
| Median | 64 | 65 | 78 | 1,764 | 83 | 0 |
| Assisted | 747 | 334 | 344 | 1,508 | 89 | 6 |

Own improved the primary count on 46 designs and worsened it on 14 compared with Median. This adds 0.120 correct directed passes per input (95% paired interval 0.050 to 0.198). Both verified exactly the same 83 designs. Assisted verified six additional designs with no losses. Even the correct amount can fail after projection because the initial drawing and the other instructions constrain its realization.

## Do predictions distinguish images with the same layout?

There were 32 repeated groups covering 110 designs. Of those, 28 groups covering 78 designs contained distinct amount vectors. The varying groups included only 223 correct donors on matched nonmodal gathers. For each target we averaged scores over every source in its group. Summing those averages gives the exact permutation expectation. For exploratory two-sided p-values we sampled 10,000 independent within-group permutations with seed 1212, comparing absolute deviations from the expectation with an add-one correction. Each source is used once per permutation and its entire amount vector moves together. This test assumes exchangeability within groups. It cannot distinguish visible folds from other image-specific cues.

| Metric on the original 500 | Own | Exchange expectation | p |
|---|---:|---:|---:|
| Correct donor and final pass | 125 | 121.30 | .1772 |
| Request within 3 mm | 149 | 141.48 | .0385 |
| Sum of absolute request errors in mm | 14,741.73 | 16,501.85 | .0001 |
| All matched seam errors | 1,702 | 1,713.90 | .0112 |
| Verified designs | 83 | 83 | 1 |

The conditional design signal is clearest for continuous request error. The primary final pass comparison is inconclusive. The secondary tests are unadjusted. The larger difference against Median alone cannot demonstrate how well a model discriminates between images that produce identical layouts.

## Why the solver cannot absorb most of the error

Of the 303 designs, 62 had complete initial correspondence. We minimized the largest vertex L1 motion under all independent reference inequalities using the [existing linear program](../scripts/free_boundary_lengths.py). Sewn edges preserve direction and scale, free straight edges can turn and curved edges use a conservative displacement bound. This calculation ignores final cutting and stable rematching. It describes this solver family. Other ways to draw the same design can have different limits.

| Required constraints | Impossible even with independent chord rotation | Additional fixed-direction or support failures | Additional shared-vertex failures | Feasible within 10 mm | Median minimum motion |
|---|---:|---:|---:|---:|---:|
| All reference operations | 41 | 1 | 8 | 12 | 20.895 mm |
| Only gathers outside 1.1 | 40 | 2 | 3 | 17 | 18.623 mm |

Each row partitions the same 62 designs. Even with perfect reference roles and amounts, 25 drawings have an impossible pair of straight edges under the relaxed chord test for all operations. A change limited to curved edge control points cannot remove these failures.

For a correctly directed gather, let D be the donor length, [a,A] its isolated interval, and [b,B] the receiver interval. Let l and h be the smallest and largest inverse ratios among the prediction and reference. Both requests can hold within tolerance t when some D in [a,A] satisfies

```text
max(b, h D − t) ≤ min(B, l D + t).
```

The [interval test](../scripts/amount_intersection.py) intersects [a,A] with [(b−t)/l, (B+t)/h] and, if h exceeds l, imposes D ≤ 2t/(h−l). The test is exact for independent intervals. Passing it does not imply that a closed drawing exists. The [implementation test](../tests/test_amount_intersection.py) compares 120 random instances to a two-variable linear program.

| First failure on 747 correctly oriented nonmodal gathers | Own | Median |
|---|---:|---:|
| Reference impossible by itself | 244 | 244 |
| Reference possible, prediction impossible | 21 | 65 |
| Each possible separately, incompatible together | 249 | 286 |
| Common pair of lengths possible | 233 | 152 |

In 192 of the 244 reference failures the maximum donor length was too short relative to the minimum receiver. Only one of 62 designs passed the joint reference bound, selected every required nonmodal donor and admitted common lengths in each of these isolated tests under Own. A soft solver can still pass the reference by violating a predicted request. The [geometry partition](../reports/amount_transfer_geometry.csv) therefore constrains simultaneous satisfaction and does not bound the number that pass the independent reference alone.

This drawing differs from the [earlier complete-layout diagnostics](plain-limits.md). For this start, improving a final ratio regressor alone leaves a major geometric restriction. The next intervention should compare how donor and receiver lengths are allocated before closure, using the same predicted directions and amounts in each arm and reporting total shape change from a common drawing.

## Reproduction

Start with [the lookup archives](action-lookup.md#reproduction). Assign X a new path under the server home. The blind projection reads training declarations and frozen model predictions. The scoring stage alone accesses independent validation declarations. Each pilot processes eight targets using the same frozen source pool as the full run. The randomization uses the complete cohort.

```bash
set -e
run_both scripts/project_amount_exchange.py "${args[1]}" "$P" "$H/draw" "$J/blind" "$L/blind" "$X/blind"
run_both scripts/grade_amount_exchange.py "$PAIR" "$REF" "$H/draw" "$H/grade" "$J/grade" "$L/amounts" "$X/blind" "$X/grade"
run_both scripts/report_amount_exchange.py "$X/grade" "$X/report"
run_both scripts/audit_amount_geometry.py "$H/draw" "$H/grade" "$X/blind" "$X/grade" "$X/geometry"
PYTHONPATH="scripts:." python -B -m pytest -q -p no:cacheprovider tests/test_generated_amounts.py tests/test_amount_randomization.py tests/test_amount_exchange_tables.py tests/test_amount_intersection.py
```

The [summary](../reports/amount_transfer.csv) stores error_um as a sum in micrometers. The [paired table](../reports/amount_transfer_pairs.csv) gives totals and paired per-design changes in millionths of the metric unit. Intervals use 10,000 paired design resamples with seed 1212. The [exchange table](../reports/amount_transfer_randomization.csv) stores expectations in millionths of totals. Its variable and roles counts describe repeated groups. The [motion table](../reports/amount_transfer_bounds.csv) gives median radii in micrometers for feasible linear programs only.
