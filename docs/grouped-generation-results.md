# How repeated structures affect the 8B comparison

[Analysis protocol](grouped-generation.md)

## Sensitivity results

[All 34 contrasts](../reports/groupgen_effects.csv) reproduce the original paired gains and losses. The 325 exact contour groups range up to 23 images per group. The 262 sewn-order groups range up to 48. The columns below are percentage points, with percentile intervals for the image-weighted contrast.

| Comparison for Program Emitted | Difference | Resample contours | Resample sewn order |
|---|---:|---:|---:|
| T2 against raw Geometry | +5.60 | [2.43, 9.15] | [2.08, 9.79] |
| Verified against Program Equal | +3.40 | [−0.44, 8.75] | [−0.21, 8.91] |
| Verified against Program Procedure | +0.60 | [−0.42, 2.00] | [−0.39, 2.06] |
| Joint against Program Procedure | +1.20 | [0.22, 2.38] | [0.00, 2.83] |
| Verified against Geometry Procedure | 0.00 | [−2.26, 2.24] | [−2.39, 2.86] |

One target contour contributes 11 of 17 net verification gains over equality. Omitting any one contour still leaves a positive count, from six to 18. Resampling many groups can remove several positive groups at once. The interval includes zero under both definitions. Equally weighting contours gives +0.70 points against equality. The six joint gains over Procedure occur in five full contours but only three sewn orders. The result qualifies claims about the breadth of the effect. It leaves the 500 point estimates and the reserved protocol intact.

## Reproduction

Code b6bf0d45. In the [private CPU environment](guarded-autonomous-results.md), run `python -B experiments/structure/grouped_generation.py "$val" "$addr" "$star" "$refs"` with `--first`, then without it, then with `--published`. The first eight records are 3f724515 and the full receipt is 5078bbd4.
