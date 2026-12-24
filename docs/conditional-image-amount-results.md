# Image evidence reduces mean error against geometry but does not recover more complete requests

[Plan](conditional-image-amount.md) · [Feature source correction](conditional-image-source.md) · [Replay](conditional-image-amount-replay.md) · [Primary errors](../reports/conditional_cells_errors.csv) · [Program counts](../reports/conditional_cells_counts.csv) · [Decision](../reports/conditional_cells_gate.csv)

![Paired error intervals and threshold crossings](../paper/conditional_amount.svg)

## Conditional test on fixed directed seams

We conditioned on the same local topology, donor side and predicted geometry at each gather. The 70 designs with all sites and donors correct in the separated group contained 374 gathers. Each design contributed one mean error. Of these gathers, 351 had at least eight distinct training neighbors and 214 reached the cap of 64. The other 23 kept their original ratio under all local regressions. We paired by design and resampled 33 signed orders to account for repeated structure.

| Amount predictor | Mean request error (mm) | Cells minus this control (mm) | Paired 95% interval by signed order (mm) |
|---|---:|---:|---:|
| Geometry |30.410|−1.516|−3.084 to −0.376|
| Rotated residuals |30.421|−1.527|−3.273 to −0.352|
| Original |28.565|+0.329|−4.777 to +5.330|
| Directed lookup |36.431|−7.537|−14.508 to +0.181|
| Fixed 1.10 |59.652|−30.758|−46.350 to −11.213|
| Cells |28.894| | |

Both registered error comparisons favor the aligned cell features. This concerns the information remaining after one local geometric regression. It does not establish lower error than the original image-conditioned decoder. The [supplementary projected features](../reports/conditional_amount_errors.csv) gave 27.748 mm against the same Geometry and 30.775 mm under their own rotation control. Their difference from Original also had a signed-order interval spanning zero.

## Why the program did not advance

The [independent receiver check](../reports/conditional_cells_support.csv) counted 11 hits gained and 10 lost at 3 mm relative to Geometry across the 374 seams. [Projected](../reports/conditional_amount_support.csv) gained 14 and lost 18. Measuring the average size of the errors and counting tolerance crossings answer different questions.

On the 296 separated designs, the 143 compatible orders contained 740 gathers with a matched site and donor, including garments with other wrong sites. Original got 128 within tolerance, Geometry 151, Cells 156 and Projected 150. Of all 296, Original and Lookup each recovered two entire gather programs. Both image regressions and Geometry recovered zero. On all 500, each image regression lost two complete programs and gained none against Original, ending at 142 versus 144. On unfamiliar contours Cells recovered 4/111 and on new graphs 0/42. A design without gathers can pass this instruction check. No geometric solve was warranted by the registered rule.

The matched inputs provide evidence for a numerical signal beyond the geometric control. Next [measure whether the numbers span the required tolerance intervals](conditional-amount-coverage-results.md). Any new decoder should be evaluated on the same whole-program endpoint.

## Source integrity

The generator and its geometry inputs used the frozen visual projection throughout. Its 1,440 columns also entered the first regression run. That run is reported as Projected. Before opening its scores, we identified the difference from the specified brightness, contrast and gradient descriptor and registered a separate Cells replay. Both used the same 55,096 training gathers. We checked ordered render hashes for all 79 training blocks and four development blocks. All 2,477 predicted positions, donor sides, support counts and four nonvisual predictions agreed across both archives. Independent calculations checked the direction and six errors at each of the 374 primary requests.

| Branch | Full prediction SHA-256 | Full grading SHA-256 |
|---|---|---|
| Cells | `eda1ea3ba0420670632865c89ceea22b860e8af309e98fd9b94e42961afd3444` | `6d4e7eb53ba960f3b98940c0bb0e9107dd675298a2dea3c643c0de04210c3467` |
| Projected | `c619d162497a36aaf9a5847b0b5c2a9a06dd97272fe40e21db86bf5e81bf6542` | `6d6cf0bb84681f6cb94b9c9ab09197eccd79db3f9c58f7973d1516bae4c2b68b` |
