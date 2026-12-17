# When is it useful to put extra length into a seam?

A directional ease instruction allows the donor edge to be longer within a limit. Even if an equal pair satisfies that instruction, it can omit material present in the reference garment. Conversely, a mistaken choice of donor can introduce a new error during construction. We examined these effects separately on the same 500 generated development designs.

## Fixing the correspondence

Start with the [common Free drawing](construction-anchor.md). Of 13,992 predicted pairs and 14,266 reference pairs, 10,138 were matched. This leaves 3,854 predictions and 4,128 reference pairs without counterparts. A length pass requires a complete match and all matched residuals within 3 mm. Only 181 designs have a complete match. All 500 remain in the design denominator. The 497 with any match contribute to absolute length error and the other three have empty sums. The fixed correspondence isolates changes at specific seams and cannot establish that they will be matched after redrawing.

Keep the final predicted Typed instructions and bounded solver identical. Switching from NoEase to Early changes 680 initial seam targets across 218 drawings. Of these, 164 have no independent match. The [remaining 516](../reports/anchor_effects.csv) divide into 312 correctly predicted requests, 36 equalities, 89 gathers, 40 cases with reversed direction and 39 with the wrong amount. Correctness uses the independent request test, including its 3 mm tolerance.

Early introduced 60 final violations and repaired one relative to NoEase. Every new violation was already present before the final solve and occurred on a directly treated seam with an incorrect prediction. There were 22 reference equalities, 26 reversed directions and 12 incorrect amounts. The single repair was a reference gather. The same [mechanism](../reports/anchor_mechanism.csv) accounts for all 31 new violations on complete designs. The [whole-design length count](../reports/anchor_scores.csv) fell from 119 to 104 with no gains. On the 94 complete designs with all requests correct, both methods passed all 94. This subgroup is identified by reference information after inference.

## Measuring the material difference

For a matched stitch with ordered lengths a and b and corresponding reference lengths u and v, measure |(a − b) − (u − v)|. This uses the realized difference, independently of the declared upper limit. Reverse both pairs together and the value is unchanged. Sum over matched seams for each design. Average over 500 images. The [paired analysis](../reports/excess_pairs.csv) gives the following final changes, Early minus NoEase, in mm per design.

| Sum of errors | Mean change | 95% by design | 95% by signed contour group |
| --- | ---: | ---: | ---: |
| Signed length difference | −3.862 | [−4.917, −2.836] | [−5.101, −2.706] |
| Average absolute error of the two edges | −0.769 | [−1.074, −0.479] | [−1.099, −0.456] |
| Absolute error of the mean length | −0.265 | [−0.493, −0.076] | [−0.501, −0.072] |

For signed differences 156 designs improved and 59 worsened. Among the 312 correctly specified changed matches, summed error dropped from 2,557.76 to 838.91 mm. Among the 40 reversed cases it rose from 230.91 to 438.44 mm. See [subgroup sums](../reports/excess_totals.csv) and the [measurement protocol](construction-excess.md). These measurements concern seam lines. They do not measure cloth fit or simulated strain.

## Reserving a fraction of the predicted excess

For each affected seam, interpolate from equal lengths toward the Early proposal. The [Supported rule](supported-ease.md) uses the largest fraction allowed by at least 90% of a mixture over predicted type and direction, with empirical upper limits from training examples. This cutoff has no calibration guarantee. The final solver always gets the unchanged predicted program. Comparable policies use role confidence alone or the training frequencies of the same bundle. Uniform preserves the total targeted excess **on each garment** to within 0.001 mm and scales every affected seam by one common fraction. This matches initial targets. Closure and projection can change the final total.

| Allocation | Final violations | Complete length passes | Mean summed excess error (mm) | Mean summed edge error (mm) |
| --- | ---: | ---: | ---: | ---: |
| NoEase | 1,302 | 119 | 167.868 | 514.671 |
| Early | 1,361 | 104 | 164.006 | 513.903 |
| Role | 1,323 | 112 | 164.855 | 514.235 |
| Frequency | 1,305 | 119 | 165.348 | 514.517 |
| Uniform | 1,322 | 110 | 165.218 | 514.336 |
| Supported | 1,309 | 116 | 164.848 | 514.320 |

[Supported](../reports/supported_fractions.csv) used zero, partial and full fractions on 269, 159 and 252 targets respectively. It reduced violations by 0.104 per design against Early (95% by design −0.150 to −0.062, by group −0.166 to −0.049). Against NoEase it reduced excess error by 3.020 mm (−3.666 to −2.398, by group −3.911 to −2.209) and individual-edge error by 0.351 mm. It introduced seven new violations relative to NoEase and lost three length passes.

The [same-budget comparison](../reports/supported_scores.csv) changed only 72 drawings, including 23 with complete matches. Relative to Uniform, Supported reduced violations by 13 and gained six complete length passes with no losses. Mean excess error decreased by 0.369 mm per design (95% by design −0.607 to −0.148, by group −0.651 to −0.121). Using training frequencies alone produced four fewer violations than Supported and three more passes, with 0.500 mm greater excess error per design. Both [screening criteria](../reports/supported_gate.csv) passed. The [paired intervals](../reports/supported_pairs.csv) use 10,000 draws with seed 1212 and 325 exact signed-contour groups. They are exploratory and unadjusted for the development comparisons.

These results support a limited claim about the placement of a fixed amount of predicted excess at known correspondences. The [independent checks](supported-rematch.md) test whether this distinction matters after rematching and cutting. All samples come from the development split.

## Replay

Use the [private study layout and twice function](typed-links-results.md#replay) after the [timing drawings](typed-construction-replay.md) and the neutral and typed transfer grades are sealed. The first run uses ranks 1–8 and 113–120. The complete run must reproduce those rows. Reference arguments enter the evaluation commands only. Commands below assume fresh output directories.

```bash
twice scripts/audit_construction_anchor.py "$star" "$paired" "$refs"
twice scripts/construction_excess.py "$star" "$paired" "$refs"
twice scripts/draw_supported_ease.py "${d[@]}" "$paired" "$star"
twice scripts/grade_supported_ease.py "$star" "$paired" "$refs"
twice scripts/rematch_supported.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_supported.py "$star"
```

When replaying the full selection study, also [seal the blind choices](typed-construction-results.md#replay-and-verification) immediately after drawing, before consulting full grades. The penultimate command requires the original independent pilot. The last command requires both full independent grades. For sealed outputs use the two anchor measurements and grade_supported_ease with `--published`. For the independent summarizer use `scripts/verify_independent_allocation.py` with the study root as its only argument. All reported CSV length sums and paired differences with suffix nm use integer nanometres. Count differences identified as ppm use a factor of one million.
