# S207. The same designs pass before and after final projection

[Plan](projected-localization.md) · [Counts](../reports/projected_screen_counts.csv) · [Paired differences](../reports/projected_screen_pairs.csv) · [Movement](../reports/projected_screen_motion.csv) · [Decision](../reports/projected_screen_gate.csv) · [Replay](projected-localization-replay.md)

## Fixed reference map

All five methods projected 500 drawings. Only the 301 with compatible signed orders could pass this test. The scoring map was fixed by the common unclosed drawing before seeing any intervention. Each arm uses its own constructed shape and the same 10 mm per-vertex L1 limit at the last step. No ease commands were added.

| Arm | Passing cuts | Passing all lengths | Within 20 mm RMS | All before | All after | Mean local peak (mm) | Mean peak from common draft (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Predicted | 275 | 144 | 84 | 60 | 60 | 1.304 | 27.073 |
| Equal | 269 | 125 | 70 | 38 | 38 | 1.021 | 37.785 |
| Shift | 269 | 116 | 67 | 37 | 37 | 1.978 | 61.883 |
| Late | 279 | 109 | 85 | 0 | 55 | 9.374 | 9.374 |
| Late Equal | 278 | 87 | 82 | 0 | 35 | 9.391 | 9.391 |

The first three columns are separate post-projection checks among compatible designs. The next two count their intersection out of all 500 images. Displacements average over all 500. No individual combined result at 20 mm changed during the final projection for Predicted, Equal or Shift. The original 22 net gains over Equal therefore survived. All five arms passed on one of 111 unfamiliar contours and none of 42 new graphs.

| Contrast at 20 mm | Gains | Losses | Change (points) | 95% by image | 95% by order |
|---|---:|---:|---:|---:|---:|
| Predicted vs Equal | 23 | 1 | +4.4 | 2.6 to 6.4 | 0.39 to 9.75 |
| Predicted vs Shift | 23 | 0 | +4.6 | 2.8 to 6.6 | 0.62 to 9.93 |
| Predicted vs Late | 5 | 0 | +1.0 | 0.2 to 2.0 | 0.23 to 1.83 |
| Late vs Late Equal | 20 | 0 | +4.0 | 2.4 to 5.8 | 0.20 to 9.05 |
| Equal vs Late Equal | 3 | 0 | +0.6 | 0 to 1.4 | 0 to 1.25 |

Late and Late Equal isolate the command change at identical coordinates and equal total movement allowance. Predicted uses the same commands as Late but also acts during construction. Relative to the unclosed drawing the final position moved by more than 10 mm on 401 Predicted designs, 426 Equal and 438 Shift. The five gains over Late cannot isolate timing from the extra range of movement. The [earlier wider-budget experiment](blind-radius-results.md) offers a separate check with a different endpoint.

The [stronger construction controls](closure-lookup-location-results.md) came close to Predicted before projection. The present test does not determine their projected counts. It also does not establish independent verification under ordinary geometric matching.

## Private receipts

The blind projection receipts were `85f669df1b75d64abff1610a210f67ad07d1fe5dccaf63942d25c1528d9ac8c2` for eight and `ec37ec4ea6ed65798c75d069d37cb58c9b9ee64f01fafdbf38d2f1da2ccd3d55` for all 500. Of 2,500 solutions, 2,113 matched stored inputs and commands exactly. We computed 49 new Equal and 338 new Shift projections. The fixed-map receipts were `21c4428d73b903252bf91b5b5e82e8223cd3f73862eb436d6b9119bf5ab3b3bc` and `3cb5581c2b691a630a3dba3e162ba10bbf438abee6c82c1430d52cd7007c2314`. Per-image checks reproduced the four pre-projection grades. All file hashes were verified.

## Independent matching after projection

[Scores](../reports/projected_closure_scores.csv) · [Pairs](../reports/projected_closure_pairs.csv) · [Screen transfer](../reports/projected_closure_transfer.csv) · [Decision](../reports/projected_closure_gate.csv)

| Arm, n = 500 | Complete | Signed verified | Signed Joint | T2 | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Predicted |184|111|58|181|80|.7410|.7694|
| Equal |186|92|39|229|93|.7277|.7681|
| Shift |170|85|38|148|98|.7212|.7411|
| Late |181|85|52|123|73|.7428|.7688|
| Late Equal |181|64|35|101|76|.7407|.7688|

Predicted met the [registered criterion](projected-localization.md) against Equal. It added 26 signed verifications and lost seven, a gain of 3.8 percentage points. The 95% interval was [1.6, 6.0] by image and [−0.75, 10.0] by signed order. For signed Joint the change was also 3.8 points with 20 gains and one loss. The intervals were [2.2, 5.6] and [0.46, 8.99]. Cut failures fell by 13. The point changes in IoU and stitch F1 were +0.0133 and +0.0013. The signed-order interval for the F1 change included zero. These differences compare entire construction policies with different displacement from a common draft. They do not isolate the effect of a final projection on identical coordinates.

Of 60 Predicted passes on the fixed 20 mm screen, three lacked complete geometric correspondence and 15 failed command recovery. The remaining 42 also passed signed Joint. Another 16 passed signed Joint without passing the fixed screen, which additionally checks position. On 111 unfamiliar contours, both Predicted and Equal had three signed verifications and two signed Joint passes. Neither recovered any of the 42 novel graphs under either signed test.

### Why did T2 fall?

Predicted lost 81 T2 passes and gained 33 against Equal. The change was −9.6 percentage points with intervals [−13.8, −5.6] by image and [−16.80, −1.63] by signed order. This outcome was outside the gate and matters for the overall hypothesis. T2 permits incomplete reference coverage and assigns equality to unmatched generated stitches. Verified requires complete initial correspondence.

We [partitioned the pairs after grading](../reports/projected_match_effects.csv) by whether each geometric matcher initially covered the full pattern. This split can depend on the construction policy. It locates the divergent outcomes without establishing their cause.

| Complete match | Designs | T2 gains | T2 losses | Signed verification gains | Signed verification losses |
|---|---:|---:|---:|---:|---:|
| Both |178|26|8|26|7|
| Predicted only |6|0|3|0|0|
| Equal only |8|0|0|0|0|
| Neither |308|7|70|0|0|

The 63 net T2 losses with incomplete correspondence in both arms outweighed the 18 net gains with complete correspondence in both. A method that triggers different construction based on these reference matches would leak the answer. The next diagnostic should separate checker fallback from incorrect commands on matched joins before proposing a policy that uses only generated information. The 500 development images cannot resolve reserved E1.

[Replay](projected-localization-replay.md) the independent grade (first eight `3302a554`, all `af528f4c`), then verify the post-hoc partition and the published arithmetic.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.projected_match_effects "$star" | diff -u reports/projected_match_effects.csv -
python -B -m pytest -q -p no:cacheprovider tests/test_projected_closure_reports.py
```
