# S245. The gain in sewing order did not establish a gain in verified programs

[Protocol](height-drawings.md) · [Scores](../reports/height_drawing_scores.csv) · [Paired changes](../reports/height_drawing_pairs.csv) · [Decision](../reports/height_drawing_gate.csv) · [Reproduction](height-study-replay.md)

Height recovered 17 more signed sewing orders than Mean in the [structural comparison](height-routing-results.md). After generating coordinates and executing the commands, Height gained seven joint successes and lost three. The difference was **+0.8 percentage points** (95% grouped interval −0.46 to +2.24). Reverse passed one more design than Height, despite 25 fewer correct orders. We keep the baseline. The comparison with Mean is uncertain and the other registered requirements on joint and verified counts also failed.

## Independent drawings and the same projection budget

The four planners generated their own structure and instructions from the same images. Height assigns an extra image window by training placement. Mean averages windows and Reverse uses the opposite height. Regional omits this branch. A common coordinate model drew the selected edges. Equal replaces all rules with equality. Mode uses the most frequent training operation vector for the chosen local structure. The solver can move each vertex by at most 10 mm in L1 distance. All 500 proposals reached each evaluation. None were rejected and no solver reported failure. A returned solution can still violate a request.

| Images | Policy | T2 | Strict | Verified | Commands | Joint | Cut failures | IoU | Stitch F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | Height raw | 0 | 0 | 0 | — | — | 81 | 0.746837 | 0.766135 |
| 500 | Height equal | 98 | 71 | 69 | 40 | 36 | 76 | 0.742428 | 0.768765 |
| 500 | Height mode | 105 | 86 | 84 | 92 | 74 | 73 | 0.744215 | 0.764018 |
| 500 | Height predicted | 111 | 89 | 83 | 96 | 78 | 73 | 0.744510 | 0.769274 |
| 500 | Mean predicted | 110 | 84 | 80 | 90 | 74 | 77 | 0.743362 | 0.768520 |
| 500 | Reverse predicted | 120 | 89 | 84 | 94 | 79 | 66 | 0.742445 | 0.767489 |
| 500 | Regional predicted | 112 | 87 | 80 | 91 | 75 | 68 | 0.743580 | 0.772522 |

T2 can pass with incomplete correspondence. Strict also requires a complete initial map. Verification includes the independent length checks, cutting test and stable matching after projection. Commands requires every instruction to be correct on the initial geometric correspondence. Joint requires both verification and correct commands, and checks fulfillment of all emitted requests. Raw has no instructions. We ignore its placeholder command and joint fields. The [complete table](../reports/height_drawing_scores.csv) includes the other planners' raw, equality and lookup rows.

Height corrected 4,612 initially invalid matched seams and broke 85 that previously passed. Of the initial 6,773 errors, 2,246 remained or were introduced. Rematching lost 460 initial matches and reassigned 286. Mean IoU decreased by 0.002327 relative to Height raw (95% interval −0.003610 to −0.001072). Stitch F1 changed by +0.003139 (−0.003533 to +0.009990). The registered fidelity comparison used Mean predicted as the control. Height exceeded its IoU by 0.001148 and stitch F1 by 0.000754. The result against Mean does not guarantee preservation of the original shape.

## Where the paired differences arose

We resampled 325 reference contour groups 10,000 times with seed 1212. Differences below are Height predicted minus the specified control, measured on all 500 images. The interval is for the paired difference in percentage points.

| Joint control | Gained | Lost | Difference | 95% interval |
|---|---:|---:|---:|---:|
| Mean predicted | 7 | 3 | +0.8 | −0.46 to +2.24 |
| Reverse predicted | 5 | 6 | −0.2 | −1.61 to +1.22 |
| Regional predicted | 6 | 3 | +0.6 | −0.61 to +1.70 |
| Height mode | 4 | 0 | +0.8 | 0.00 to +1.78 |
| Height equal | 42 | 0 | +8.4 | +4.29 to +13.67 |

[Comparing complete action streams](../reports/height_drawing_overlap.csv) shows all seven gains and three losses versus Mean were on the 249 designs with different layouts. On 70 identical layouts with different commands neither arm gained a joint pass. The other 181 inputs had identical layouts, instructions and solutions. The models determine membership in these groups. This analysis cannot isolate a causal effect of changing layout alone.

Relative to Mode on Height's own drawings, the emitted instructions gained four joint successes without a loss. **Verification alone gained four and lost five** (−0.2 points, 95% interval −2.55 to +1.43). An advantage over equality in joint passes partly reflects how the joint endpoint scores the issued command itself. Verification versus equality gained 18 and lost four (+2.8 points, −0.80 to +7.95).

## What happened after a correct order?

| Planner | Signed | Incomplete geometric map | Incorrect commands | Remaining failures | Joint on signed orders |
|---|---:|---:|---:|---:|---:|
| Height | 323 | 137 | 92 | 16 | 78 |
| Mean | 306 | 125 | 93 | 14 | 74 |
| Reverse | 298 | 119 | 87 | 13 | 79 |
| Regional | 313 | 132 | 92 | 14 | 75 |

Each row partitions only the signed successes. No additional joint success came from a different signed order. Across **all 500** Height outputs the [first failing check](../reports/height_witness_check.csv) was incomplete geometric correspondence on 311, incorrect instructions on 93, unsatisfied emitted requests on 17, and cutting failure on one. The remaining 78 passed, including 56 with exact discrete contours. These are sequential counts. Earlier failures can hide later ones.

On 111 unfamiliar contours Height recovered 32 signed orders. Seven drawings had complete geometric maps, four passed all command checks and all four failed their own requests after projection. None passed jointly. Reverse passed one. On the nested 42 new graphs, Height recovered six signed orders, only one complete geometric map and no complete command set. No planner passed jointly on these 42.

## Checking the five additional opportunities

The [common correspondence search](height-common-maps-results.md) allowed a favorable matching and found five opportunities beyond those visible at named addresses. The geometric matcher retained two, and both passed jointly for Height alone. Three failed initial correspondence, including both unfamiliar contours. Of the five separate opportunities already visible by name, two passed jointly for Height alone, two lacked complete geometric matches and one failed its own command. These two sets account for all four joint gains over Mode. No candidate received a replacement assignment.

The first eight and full grade receipts start with `ae765b40b63247fe` and `e0c8d4dbcc17e920`. The [replay guide](height-study-replay.md) specifies the generation and grading commands. Check the two post-seal partitions on those same inputs.

```bash
set -o pipefail
taskset -c 27 "${cpu[@]}" -m experiments.structure.audit_height_overlap "$star" b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9 --grade "$(sha256sum "$star/grade_height_programs/all/done.json"|cut -d' ' -f1)" | cmp - reports/height_drawing_overlap.csv
taskset -c 27 "${cpu[@]}" -m experiments.structure.check_height_witnesses "$star" "$(sha256sum "$star/grade_height_programs/all/done.json"|cut -d' ' -f1)" | cmp - reports/height_witness_check.csv
```
