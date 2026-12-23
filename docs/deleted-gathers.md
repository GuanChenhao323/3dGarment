# S88. Image prediction with transferred signed errors

[S87](receiver-intervention-results.md) isolates gather ratios as the larger source of numerical failures on two fixed generators. The [fold analysis](fold-bands.md) found that reducing mean error need not improve complete 3 mm checks. A predicted center can be a poor action when the acceptable interval varies with the receiving edge. We test whether past under- and overestimates at a generated address support a better action for a new image.

## Input restrictions

Use all 500 development images in frozen order, Old/Old primary and Pair/Pair secondary. Retain every first layout, panel, partner, type, direction and ease limit. Read only S84 predicted plans, S85 predicted address roles and medians, the existing visual features, and the 10,000 training charts. Each stratum is an S85 address plus its directed gather role. Among 55,096 training gathers there are 272 strata, of which 106 have variable amounts and at least 64 examples (49,847 observations). Use the original median for all methods outside those 106. Use the same action set of observed ratios plus the median within each stratum.

## Image model and decision

Fit log ratio by kernel ridge regression on the S86 cell and quadrant image kernel with free intercept and diagonal penalty 0.05 within the stratum. Let f[-i] denote the fit omitting training image i, and y[i] its observed log ratio. At query x, construct one hypothetical ratio per training observation

    t[i](x) = exp(f[-i](x) + y[i] − f[-i](x[i])).

This adapts the deleted-fit idea from [Barber et al.](https://arxiv.org/abs/1905.02928) for choosing a single action. We keep signed errors and each observation's training receiver R[i]. We make no coverage or calibration claim. Keep hypothetical values unclipped. A vote for action a requires R[i] |a − t[i]| / t[i] ≤ 3 mm. Choose the greatest count, then the action nearest the original median, then smaller. The actual generated action always belongs to the common catalog. Compare the following readers.

- Original keeps the frozen median.
- Frequency uses observed amounts without adjustment.
- Point uses the nearest catalog value to exp(f(x)), ties smaller.
- Direct regresses the binary training hit for each action on the same image kernel. Resolve score ties within 1e−10 by the median rule.
- Fitted uses signed training errors and query predictions with the full fit, including i.
- Deleted uses the formula above.
- Shift applies Deleted using the visual query 250 ranks away, keeping the original layout and address.

Verify the deleted-fit calculation by explicit refitting and verify the interval vote against direct enumeration. Pilot the first 16 predefined cases and seal all predictions before any independent scoring. No target assignment, ratio, geometry or receiving length enters prediction.

## Evaluation and decision

Check original scores against S86 and verify unchanged contours and roles. Report complete program hits on 500, 111 unfamiliar contours and 42 unfamiliar graphs, keeping all failures. Report paired gains, losses and descriptive 95% intervals from 10,000 reference-group bootstrap replicates. On the independently direction-matched designs, fix the S87 alignment without amount or length, and count numerical gather hits, mean absolute receiver discrepancy and designs with all gathers correct. Treat these as conditional diagnostics.

Advance Deleted to coordinate tests only if it gains at least five complete Old/Old programs over Original, strictly beats Frequency, Point, Direct, Fitted and Shift there, and at least matches Original on Pair/Pair. A gain confined to individual requests is insufficient. If a simpler aligned image reader gains at least five over Original and strictly exceeds Frequency and Shift on Old/Old, with no loss relative to Original on Pair/Pair, record it for a separate comparison without claiming a deleted-fit effect. If neither passes, stop changing this error estimator. E1 stays separate.
