# Which 8B outputs remain valid through DXF and mesh conversion?

On the [500 development images](paired8-results.md), 76 designs verified after executing Program's emitted instructions. The Geometry generator with a training-only lookup also verified 76. **All 76 in each arm retained every independently checked join through both conversions.** The same 61 passed under both, with 15 unique to each. This downstream comparison supplies no advantage in the number of verified designs over the lookup. The [protocol](paired8-transfer.md) kept the failure denominator and evaluated conversions only on verified outputs.

## Independent seam checks

| Generator | Policy | Verified | DXF | Rest mesh | Retained in both | Joint before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Geometry | Raw | 59 | 59 | 59 | 59 | — |
| Geometry | Equal | 65 | 64 | 65 | 64 | 34 → 34 |
| Geometry | Procedure | 76 | 76 | 76 | 76 | 63 → 62 |
| Program | Raw | 58 | 58 | 58 | 58 | — |
| Program | Equal | 59 | 59 | 59 | 59 | 32 → 32 |
| Program | Procedure | 73 | 73 | 73 | 73 | 58 → 58 |
| Program | Emitted | 76 | 76 | 76 | 76 | 64 → 64 |

Each entry counts designs out of 500. Joint requires original verification, complete instruction recovery and compliance with the predicted requests. Retained Joint also requires both independent and predicted instructions to pass on the two converted representations. Raw has no instruction score. Overall 466 eligible arm outputs passed the structural checks for both actual DXF round trips and 25 mm rest meshes. Raw exports had compiler warnings on every drawing and used the default graph derived from predicted stitches. The two conversions are parallel branches from the same analytic drawing. No DXF file is used as simulation input.

Against Geometry Raw, Emitted gained 28 retained designs and lost 11. On the **same Program drawings**, switching from Procedure to Emitted gained five and lost two, while switching from Equal gained 20 and lost three. The data are reused development observations. Generation failures and the previously observed loss of pairing fidelity still matter.

[Counts](../reports/conversion_scores.csv) · [Failures by stage and type](../reports/conversion_losses.csv) · [Paired outcomes](../reports/conversion_pairs.csv)

## Two failed endpoints

One reference equality on Geometry Equal exceeded 3 mm in DXF. One Geometry Procedure output still passed the independent requests but lost Joint because its own instruction failed on both conversions. We followed the [precision protocol](paired8-precision.md) on these two outputs. The table gives the maximum whole-pattern residual across the two at each stage in mm. The original cutoff is applied before rounding.

| Representation | Reference | Own |
| --- | ---: | ---: |
| Original analytic | 2.999390 | 2.999390 |
| Unrounded polyline at 0.1 mm chord tolerance | 3.002511 | 3.093271 |
| Metric DXF at 0.1 mm | 3.000587 | 3.098029 |
| Four-decimal inch DXF at 0.1 mm | 3.001124 | 3.092145 |
| Unrounded polyline at 0.025 mm | 2.999401 | 3.015819 |
| Metric DXF at 0.025 mm | 2.998018 | 3.018371 |
| Four-decimal inch DXF at 0.025 mm | 2.998070 | 3.015404 |
| 25 mm rest mesh | 2.998312 | 3.470755 |
| 10 mm rest mesh | 2.998931 | 3.072043 |

The failures already appeared before rounding. A different output grid retained them at the original density. Tightening the curve tolerance recovered the independent equality on both grids. One own-instruction failure remained even at the finer settings. All threshold crossings persist under a 0.000001 mm numerical allowance. The [selected diagnostic](../reports/conversion_precision.csv) cannot establish a gain under changed settings across all designs. Original scores remain unchanged.

## Editing the same generated pattern

The [conditional edit](paired8-edit.md) keeps all 14 Program Emitted parents that retained Joint and contained a reference gather. All required motion for the first emitted gather to meet the independently edited request. An unchanged drawing and a repeated solve both scored 0 of 14. After increasing the emitted ratio by 5%, all 14 passed the independent edited target and all other original requests on curves, DXF and the 25 mm rest mesh. Replacing the starting multiplier with the ratio measured on that same drawing gave ten passes, with four losses and no gains. Every edited output met its own requested change in all three representations. No new cut or neighboring seam failure occurred. Both methods reached the 10 mm motion cap on at least one drawing.

The tolerance count and mean error differ. Measured had the lower mean absolute target residual on analytic curves (2.180 mm versus 2.991 mm). The solver targets the feasible band. The 14 were selected for successful original instruction recovery, and the measured control received the same donor and address. These data support tracing an explicit edit. They cannot show superiority on arbitrary inputs. Only 14 of 500 scheduled images entered this diagnostic. A general advantage would require a test without the initial correctness filter and a same-address lookup control.

[Edit results](../reports/transfer_edit_scores.csv) · [Paired transitions](../reports/transfer_edit_pairs.csv). The target_um and motion_um columns are sums across applicable designs, with per-design values rounded in micrometres before summation.

## One assembly under four conditions

We traced the first of the two eligible original drawings for which Procedure on the same Program draft failed verification. All four CPU XPBD trials reached 240 frames and the simulator reported convergence. Rest points, faces, initialization, panel labels and the stored final state were replayed. Contact counts exclude triangle pairs touching at a virtually sewn vertex. No nonadjacent triangle pairs intersected at initialization.

| Drawing | Final intersecting pairs | Final vertices inside body | Mean gap, mm | Maximum gap, mm | Mean drop, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Emitted parent | 3 | 0 | 0.604 | 10.676 | 36.217 |
| Procedure | 21 | 0 | 0.551 | 9.766 | 30.937 |
| Emitted edit | 3 | 0 | 0.573 | 10.354 | 35.823 |
| Reference | 13 | 1 | 0.652 | 10.344 | 37.847 |

The [assembly table](../reports/transfer_assembly.csv) includes intermediate counts, strain and mesh sizes. All maximum gaps exceed 9 mm despite mean gaps below 0.7 mm. Procedure has the smallest mean gap and the most intersections. Vertex penetration does not measure all triangle-body intersections. These are different triangulations of a deliberately selected design, with a reference that also has intersections. They establish neither collision freedom nor a causal improvement in drape.

## Reproduction

With the project environment and matching immutable archives on the server, run the four scripts below in order. Each takes the validation directory, canonical address study, reference JSONL and private output root. For each, use --first, then no flag, then --published. Raw patterns, trajectories and IDs stay on the server. Temporary DXFs are scoped to a single conversion.

| Script | Commit | Private completion SHA256 |
| --- | --- | --- |
| scripts/paired8_transfer.py | 18583a3d | 417700eaaa7837ebab8771497106a400b23b9c0c1979f3c657ba1791ba94478c |
| scripts/paired8_precision.py | 3094ae33 | c7d85868e48c1f9fe4d2141bf477bfe989659ab5d7162f091a72ab62dc96fa7a |
| scripts/paired8_edit.py | de241167 | ddf84d241b22f41ca2481232198b149c89827efb6e5a2999e910e63cda4f9ee3 |
| scripts/paired8_assembly.py | 29dafd2f | d9d59ce3d5d3301ae5e5e266f9aca91ba83455c02a54b9c30f64b719212bc976 |

## Does this edit need an image-specific multiplier?

**No advantage over a lower-bounded measurement on this test.** The [same-address control](paired8-edit-controls.md) removed the original instruction-recovery filter. Of the 500 scheduled images, 76 Program Emitted parents retained independent verification, and 19 had a reference gather. At the first reference gather, all policies received the address and donor, as if specified by an operator. Only the evaluator saw the reference amount. Neither predictor needed the fallback at these addresses. All 19 needed motion to reach the edited reference band.

| Starting multiplier for a 5% increase | Whole analytic passes / 19 | Mean target error, mm | Same starting value as Emitted |
| --- | ---: | ---: | ---: |
| Measured on the parent | 15 | 2.070 | 0 |
| Measured, with a minimum of 1.10 | 19 | 2.016 | 4 |
| Fixed at 1.10 | 18 | 5.537 | 18 |
| Training lookup | 18 | 3.777 | 18 |
| Emitted | 19 | 2.991 | 19 |

The 14 original edits selected exactly the same addresses in this comparison. **All four gains over unbounded measurement used 1.10.** The minimum rule, fixed default and lookup reproduced that starting value in all four cases. The other 15 amounts from the minimum rule differed from Emitted, yet every one passed on both. No method broke a neighboring seam or introduced a cutting failure.

The [registered gate](../reports/amount_control_gate.csv) therefore failed. Do not attribute the four gains to image-specific estimation of a continuous ratio. This finding applies to analytic editing on valid parent geometry already generated with predicted instructions and supplied edit handles. It leaves open how to predict the gather site or donor from the image. It neither measures initial unconstrained generation nor demonstrates equivalent performance after export or simulation.

[Full counts](../reports/amount_control_scores.csv) · [Paired differences](../reports/amount_control_pairs.csv). Run scripts/paired8_amount_controls.py at 6ab16545 with the same four arguments and three phases as above. Private completion SHA256 09cc234f11343bc2f2ce5d48657c6fb3a34f30984f304f08548f8d1246c15df3.
