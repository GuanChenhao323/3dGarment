# S291–292. Correct lengths for incorrect instructions

[Allocation protocol](tuple-allocation.md) · [Scores](../reports/tuple_allocation.csv) · [Autonomous checks](../reports/tuple_allocation_gate.csv) · [Transfer check](../reports/tuple_transfer_gate.csv) · [Trace protocol](tuple-trace.md) · [Replay](tuple-replay.md#s291-and-s292)

Incident with Coupled satisfied its own instructions on **36 of 42** designs with unfamiliar multigraphs. Eighteen of these drawings also passed cutting. Just one of the 42 had all stitches matched initially. None passed independent joint evaluation. This contrast matters because a solver can enforce exactly what it was told to do even if the planner requested the wrong operation.

## Image input only

Keep each planner’s generated action stream and command list. Free draws first and projects afterward. Late allocates lengths with the existing frozen vector head before closing the drawing. Coupled learned through this allocation. Each has the same 10 mm final projection budget about its own drawing. The changes between drawings are not bounded repairs. All comparisons use the same 42 development cases and the original geometric assignment. Height reproduces S272. Free reproduces each S287 baseline.

| Planner | Drawing | Self pass | Also cut | Cut failures | Complete | T2 | Joint | Mean IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | Free | 0 | 0 | 19 | 1 | 0 | 0 | .6500 | .5745 |
| Height | Late | 33 | 18 | 21 | 2 | 0 | 0 | .6488 | .5536 |
| Height | Coupled | 34 | 15 | 25 | 1 | 0 | 0 | .6521 | .5358 |
| Repeat | Free | 0 | 0 | 16 | 2 | 0 | 0 | .6510 | .5472 |
| Repeat | Late | 33 | 19 | 20 | 1 | 0 | 0 | .6507 | .5611 |
| Repeat | Coupled | 35 | 19 | 21 | 2 | 0 | 0 | .6547 | .5262 |
| Address | Free | 1 | 1 | 18 | 0 | 1 | 0 | .6559 | .5441 |
| Address | Late | 35 | 22 | 20 | 0 | 1 | 0 | .6524 | .5357 |
| Address | Coupled | 35 | 18 | 24 | 0 | 2 | 0 | .6576 | .5345 |
| Incident | Free | 0 | 0 | 18 | 2 | 0 | 0 | .6492 | .5707 |
| Incident | Late | 34 | 16 | 25 | 1 | 0 | 0 | .6459 | .5490 |
| Incident | Coupled | 36 | 18 | 24 | 1 | 0 | 0 | .6508 | .5487 |

All 12 combinations returned drawings and projections. None achieved a verified geometry pass. Independent T2 alone can pass without a complete initial assignment. Coupled increases cutting failures and reduces stitch F1 relative to Free for every planner. No autonomous improvement meets the registered criteria.

## Reference commands before drawing

On a generated plan with compatible sewn order, pair connected components using topology alone. Within each compatible pair take the first extension preserving successor, partner and flip in lexical endpoint order. Transfer only the type, side and numerical parameter to the generated addresses. Do not supply the target boundary, coordinates or lengths. Symmetric components can have more than one map. The chosen map does not optimize command or geometric agreement. The independent evaluator still rematches by shape.

| Union over four plans | Available | Lengths before | Lengths after | Also cut after | Complete | Joint before | Joint after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 9 | 0 | 1 | 1 | 3 | 0 | 0 |
| Late | 9 | 2 | 8 | 5 | 3 | 1 | 2 |
| Coupled | 9 | 4 | 6 | 4 | 3 | 3 | 3 |

These are reference-assisted unions with a separate choice of plan in each column. All 33 designs lacking a signed match remain failures. The registered contrast is a gain of five designs satisfying the supplied commands under Coupled compared with Free, and three additional joint passes. Late satisfies two more sets of transferred requests than Coupled but passes one fewer joint test. No fixed Coupled planner passes more than one design. Neither the union nor transfer is available to a generator at inference.

## Which designs changed?

[Stage overlap](../reports/tuple_trace.csv) · [Held drawings](../reports/tuple_trace_held.csv) · [Command errors](../reports/tuple_trace_errors.csv)

All three Coupled designs pass before and after projection on the same proposals. Only one also passed when [the full target layout was supplied](novel-realization-results.md). Thus two identical totals of three describe different sets of images. Each planner contributes one passing proposal, with two planners passing the same design.

For these four proposals, take the original predicted commands and corresponding autonomous Coupled drawings after projection. All four passed cutting and their own requests. Three had a complete initial geometric match and three had the exact discrete contour topology. None was independently verified. Applying the transferred requests to those unchanged final coordinates leaves 42 of 182 seams outside tolerance, with at least one failure per proposal.

| Reference | Sites | Wrong type | Wrong donor | Amount over 3 mm | Changed within tolerance | Identical |
|---|---:|---:|---:|---:|---:|---:|
| Equality | 149 | 21 | 0 | 0 | 0 | 128 |
| Ease | 10 | 7 | 0 | 1 | 2 | 0 |
| Gather | 23 | 6 | 2 | 10 | 5 | 0 |

Errors are classified by the first discrepancy on the signed map. All four proposals have type errors, two have donor errors and two have numerical errors after matching type and donor. The 47 command discrepancies and 42 geometric failures measure different quantities. These are proposal counts conditional on success after intervention. One design occurs twice. There is no population-level estimate of error frequencies here.

**Implication.** On these examples the generated sewing structure can support a correct drawing. Merely attaching the transferred commands to the autonomous result fails every time. The next model should distinguish competing sewing operations before geometry is committed. It must also improve layout coverage on the other 33 designs. A useful comparison holds generated addresses fixed and varies the operation predictor under the same drawing weights. The primary outcome remains independent joint success over all 42, with cutting and stitch F1 checked alongside it.
