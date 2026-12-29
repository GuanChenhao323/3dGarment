# S268. What changes when the same reader acts on two generated layouts?

[Protocol](crossed-readers.md) · [Fixed drawing scores](../reports/cross_attach_scores.csv) · [Re-executed scores](../reports/cross_reader_scores.csv) · [Paired changes](../reports/cross_reader_pairs.csv) · [Decision](../reports/cross_reader_gate.csv) · [Reproduction](crossed-reader-replay.md)

The [matched training experiment](height-supervision-drawings.md) compared a generator learning layouts and instructions together (Height) against an equally sized planner trained with structural labels alone (Marginal). Each predicted its own panel and stitch layout. We applied the frozen Height instruction predictor to both. On Marginal this uses a second model. The comparison identifies the effect of the reader on that layout, without matching the inference cost of deploying a single model.

For each selected connection, Lookup issues the most frequent training instruction vector. Image uses logits from the input image restricted to the selected connection. Shift supplies both branches of the reader with an unrelated image 250 ranks away. All policies keep the original layout and starting coordinates. Within a layout these choices leave every stitch endpoint and the independent initial assignment fixed.

## Changing declarations without moving the drawing

The existing lookup solution fixes every vertex. Only the list of instructions changes. A complete command set requires correct types and donors and numerical agreement within 3 mm on the original map. Joint also requires independent geometric verification and fulfillment of the issued commands on these fixed coordinates.

| Layout | Initial matches covering the entire garment | Complete commands, Lookup / Image / Shift | Joint, Lookup / Image / Shift |
|---|---:|---:|---:|
| Height | 189 | 92 / 96 / 79 | 74 / 76 / 66 |
| Marginal | 193 | 93 / 97 / 80 | 77 / 79 / 70 |

Image gained five complete command lists and lost one on Height. It gained four and lost none on Marginal. Attaching the new declarations alone gained two joint passes and lost none on each. This measures agreement between instructions and an existing solution. It cannot establish that the new commands improved the coordinates.

## Executing from the same raw coordinates

The solver starts from each planner's unprojected drawing under the same 10 mm L1 limit per vertex. We rematched the projected geometry, including cases that failed the initial command check. T2 can succeed even when not every target seam was identified. Verified requires a complete stable match and the independent cutting and length checks. Joint adds complete instruction agreement and execution of every issued request. Every row includes all 500 inputs.

| Layout | Policy | T2 | Verified | Joint | Cut failures | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Height | Raw | 0 | 0 | — | 81 | .746837 | .766135 |
| Height | Equal | 98 | 69 | 36 | 76 | .742428 | .768765 |
| Height | Lookup | 105 | 84 | 74 | 73 | .744215 | .764018 |
| Height | Image | 111 | 83 | 78 | 73 | .744510 | .769274 |
| Height | Shift | 95 | 76 | 67 | 74 | .742493 | .767323 |
| Marginal | Raw | 0 | 0 | — | 83 | .746606 | .767442 |
| Marginal | Equal | 94 | 68 | 38 | 81 | .742189 | .770475 |
| Marginal | Lookup | 108 | 86 | 77 | 76 | .744004 | .767492 |
| Marginal | Image | 111 | 84 | 80 | 76 | .744266 | .770220 |
| Marginal | Shift | 101 | 78 | 71 | 74 | .742053 | .770400 |

The software reported no generation rejections, rule rejections or solver failures. A returned solution can still miss its target. Image repaired 4,612 initially invalid matches and broke 85 on Height, versus 4,603 and 115 with Lookup. On Marginal the corresponding numbers were 4,647 and 85 versus 4,597 and 104. Rematching lost 460 and reassigned 286 initial matches on Height with Image. Marginal with Image lost 458 and reassigned 290.

## Where the extra passes came from

[Individual transitions](../reports/cross_transitions.csv) show that the two gains from attachment on each layout persisted. Executing the image commands resolved residual length errors on two additional Height drawings and one additional Marginal drawing. No previous joint pass was lost. Among cases with correct commands that still failed joint verification, residual errors accounted for 17 of 18 on Height and 16 of 17 on Marginal. One cutting failure remained in each set. These are first failing checks and can overlap with later failures.

The joint increase does not imply better geometric verification. Image gained four verified Height designs and lost five, and gained two verified Marginal designs and lost four. On Marginal all three net additional T2 passes arose on incomplete initial maps. On Height the six net additional T2 passes split evenly across complete and incomplete maps. The [split by assignment](../reports/cross_split.csv) explains why T2 alone can overstate the gain. Neither Image arm achieved joint success on the 111 unfamiliar contours or the 42 novel graphs.

## Which change matters?

Each contrast below is paired across all 500 images. Intervals use 10,000 resamples of 325 reference contour groups with seed 1212. They do not include variation between training runs.

| Joint comparison | Gains | Losses | Percentage points | 95% interval |
|---|---:|---:|---:|---:|
| Height Image minus Lookup | 4 | 0 | +0.8 | 0.00 to +1.78 |
| Marginal Image minus Lookup | 3 | 0 | +0.6 | 0.00 to +1.54 |
| Height Image minus Shift | 12 | 1 | +2.2 | +0.84 to +3.84 |
| Marginal Image minus Shift | 10 | 1 | +1.8 | +0.58 to +3.36 |
| Height minus Marginal under Lookup | 2 | 5 | −0.6 | −1.72 to +0.40 |
| Height minus Marginal under Image | 3 | 5 | −0.4 | −1.58 to +0.64 |
| Height Image minus Marginal Lookup | 6 | 5 | +0.2 | −1.22 to +1.58 |

The original one-design gap decomposes into three fewer joint successes when switching layouts under Lookup and four additional successes when switching readers on Height. Taking the other path, Image adds three on Marginal and moving to Height loses two. The interaction is +0.2 percentage points (0.00 to +0.63). The original image helps relative to an unrelated one. The joint intervals against Lookup both include zero and verified counts decline on both layouts. The [transfer decision](../reports/cross_reader_gate.csv) therefore fails despite preserved mean fidelity and cutting counts relative to Lookup.

The layouts shared anonymous action streams and initial drawings on 271 inputs. In three of these the selected panel options differed, yielding different instructions despite identical coordinates. This affected none of the binary command, T2, verified or joint comparisons between layouts in those three cases. New projections were needed for 655 previously unsolved combinations of drawing and instruction list across images. See the [reuse audit](crossed-reader-replay.md#reuse-audit).

The [companion analysis](cross-reader-opportunity-results.md) separates individual instruction gains on partial matches from changes that can improve whole designs. Together these results favor work on correspondence and command values over a selector between these two readers.
