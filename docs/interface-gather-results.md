# Can a shared amount cross different subdivisions?

[Protocol](interface-gather.md) · [Predictor](../scripts/predict_interface_gather.py) · [Independent grading](../scripts/grade_interface_gather.py)

A seam in one garment may appear as several edge pairs in another. We grouped predicted gather stitches by their directed panel pair and asked the image for one multiplier per group. This leaves the number of stitches, types and donors entirely to the frozen Program generator. The approach requires predicted panel names.

## What the training programs support

The 55,096 gather requests in 10,000 training programs formed 46,664 directed groups with 174 distinct pairs of names. **All 4,487 groups containing multiple gather stitches had one common recorded multiplier.** We count one observation per group. No assertion of shared parameters across edits follows from agreement of their current values.

For a candidate multiplier p and a training value t, the acceptance condition at generated receiver length R is R |p − t| ≤ 3t. For a common t, the largest R gives the intersection of the group's intervals. We predict the hit score for any p by summing the coefficients of a unit-penalty image ridge regression over training intervals that contain p. Coefficients can be negative. We maximize the score with the [same interval sweep](visual-gather-votes.md) as the individual edge predictor. Groups with less than ten training examples keep the emitted values. A group with only zero-length receivers uses the median emitted value.

## What the image predicts

Program generated 2,288 gather commands on 500 images. The reference contains 2,463 nonmodal gather requests (ratio different from 1.1). The original geometric map located 675. Of these, 454 had the right predicted type and donor. Those 454 belonged to 363 generated groups, all covered by training. A group passes the conditional check if every one of those eligible requests in it passes. This does not penalize absent requests. The complete-program columns do.

| Method | Within 3 mm / 454 | Mean error, mm | Groups / 363 | Complete on nonmodal / 303 | Complete / 500 |
|---|---:|---:|---:|---:|---:|
| Emitted | 45 | 29.822 | 25 | 1 | 67 |
| Edge hit | 68 | 30.222 | 45 | 2 | 68 |
| Edge log mean | 60 | 26.703 | 35 | 0 | 66 |
| Shared prior | 43 | 38.534 | 33 | 0 | 66 |
| Shared rotated | 47 | 37.898 | 32 | 0 | 66 |
| Shared log mean | 59 | 23.729 | 38 | 0 | 66 |
| **Shared hit** | **64** | **26.672** | **44** | **3** | **69** |

Prior gives each design the same weight. Rotated shifts the image weights by half the observations within a panel pair. The log mean predicts a continuous value then clamps it to observed training support. All errors above use independent reference receiver lengths. The [full table](../reports/interface_scores.csv) splits the results by the number of predicted gather stitches in a group. On the 150 eligible requests from multi-stitch groups, Shared hit passed 29 and Edge hit passed 32. Both passed nine of the 59 groups.

Against Edge hit, Shared hit improved the number of correct nonmodal requests on 11 designs and worsened it on 12. The net change was −4 requests with a [paired 95% interval](../reports/interface_effects.csv) of [−46, 34]. The gain over the rotated control was 17 [−10, 46]. The estimates are broad because multiple stitches in one design can change together. The extra complete program over Edge hit was a single gain with no losses. These results do not establish whether images identify the multiplier uniquely.

## Decision

Of the 303 relevant prompts, 19 failed generation and only 37 had complete correspondence. Even allowing the evaluator to select the best of twelve numbers separately on each seam raised the [complete program count](../reports/interface_coverage.csv) from three to four. Perfect numbers on every correctly directed predicted gather would allow 21. On the 42 unfamiliar panel graphs, no drawing had full correspondence. The [gate](../reports/interface_decision.csv) stopped further numerical tuning of these predictions before projection. We next compared [the generated sewing structures](ordered-drawings-results.md).

## Reproduction

Use the environment, private paths and `twice` function from the [edge study](gather-order-results.md#reproduction). Keep its sealed outputs. Use its original `data` directory for the paired training manifest. The 8B training text has the same digest but a different manifest.

```bash
twice scripts/predict_interface_gather.py "$data" "$features" "$val" "$star"
twice scripts/grade_interface_gather.py "$val" "$refs" "$draw" "$lookup" "$star"
```

On an existing installation check the aggregates with `nice -n19 "$py" -B scripts/grade_interface_gather.py "$val" "$refs" "$draw" "$lookup" "$star" --published`. The [daily record](../reports/daily/2026-12-20.md) lists the pilot and full run receipts.
