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
