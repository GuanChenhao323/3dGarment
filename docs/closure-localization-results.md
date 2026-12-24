# S206. Simultaneous sewing and placement before projection

[Plan](closure-localization.md) · [Counts](../reports/localized_closure_counts.csv) · [Paired estimates](../reports/localized_closure_pairs.csv) · [Decision](../reports/localized_closure_gate.csv)

Each of 500 development images produced one plan and four versions of its initial shape. The uncoupled drawing, called Free here, fixed the scoring correspondence for all four versions. This label differs from the **trained head** called Free in S205, where the baseline already uses predicted closure and a final adjustment. On 199 images the generated order cannot match the target signed order. Those failures stay in the denominator. The other 301 drawings have 6,452 seams. Eight admit tied geometric assignments.

| Construction | Cut passes | All residuals ≤3 mm | RMS ≤20 mm | Combined at 10 mm | At 20 mm | At 40 mm | Without RMS | Relaxed at 20 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncoupled | 277 | 0 | 87 | 0 | 0 | 0 | 0 | 74 |
| Equal | 269 | 122 | 71 | 16 | 38 | 87 | 117 | 62 |
| Shift | 269 | 114 | 67 | 16 | 37 | 81 | 110 | 51 |
| Predicted | 274 | 142 | 84 | 25 | 60 | 108 | 138 | 73 |

The first three columns are separate checks. The combined counts require all cuts and lengths to pass on a single correspondence, with the threshold applied to the RMS over all sewn endpoint occurrences after fitting a rigid transform per panel. The relaxed column replaces actual residuals by a necessary reach condition with a separate 10 mm adjustment per endpoint. The uncoupled drawing passes the relaxation on 74 designs but achieves none of the same successes before adjustment.

At 20 mm Predicted gained 23 and lost one against Equal, a difference of 4.4 percentage points (95% image bootstrap 2.6 to 6.4, signed-order bootstrap 0.39 to 9.75). Against Shift the counts were 23 and zero, a difference of 4.6 points (2.8 to 6.6 and 0.62 to 9.93). Resampling used 500 images or 262 target orders. Compared with Equal the net gain was 21 without the RMS condition and 22 with it. No tied map or individually optimized signed map changed any actual 20 mm count. The improvement passes the prespecified test for [checking final projection](projected-localization.md).

Only 29 of 111 unfamiliar contours and four of 42 new graphs admitted a correspondence. Predicted, Shift and Equal each passed on the same one unfamiliar contour and no new graph. This diagnostic uses the target graph at scoring time. It shows an effect on familiar drawings and cannot establish broader coverage or unrestricted geometric verification.

## Replay

Use the server variables from [the training replay](sewn-spacing-replay.md). Run `python -B -m experiments.structure.closure_localization "$star" "$paired" "$refs" --published` in the research environment. Reproduction requires the two [S125](image-closure-results.md) archives. Code e99d7efb checked the minimum residual-failure and exclusion counts for each image against S125 before emitting results. The eight-image receipt was `e8878527f8e91dc20b4debdd0da147226196d1dc940dc7fc52cbb574633079d9`. The full receipt was `d0217b1cf0d993766338c4f392a3a77c3fcd3f9dc3c0f943daf33f7a61765868`. All 500 private rows and three public tables were checked against their recorded hashes.
