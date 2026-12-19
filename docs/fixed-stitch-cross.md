# Which part of an outline change improves a matched seam?

The [margin fits](orbit-training.md) change vertices. They reuse one Joint plan, curve controls and predicted requests. An evaluator matches each drawing to a reference independently. As a result even the number of recovered *instructions* can change without a new instruction predictor. Keep the original independent results for selection. This secondary analysis separates an effect of changing geometry from an effect of changing correspondence. It is specified after seeing the aggregate Curve results and before evaluating the margin fits.

## Cross each geometry with each assignment

Use the 16 original pilot indices, then all 500 development images. In the existing Curve archive compare Graph vs Shape, Graph vs Free and Shape vs Free. In the new archive compare Adaptive vs Graph, Flat vs Graph and Adaptive vs Flat. Preserve solver failures and rejections in the denominator and tabulate them separately. Only cross two valid outputs after confirming identical ordered stitch addresses, same curve controls, same Separate requests and both archives' input hashes. A difference in these fixed inputs is an error. A crossed output is a diagnostic and is never passed back to the generator.

For each valid drawing g, restore the final vertices. With independent pre-projection correspondence a, define S(g,a) as the count of matched reference stitches with residual at most 3 mm after projection. Unmatched reference stitches score zero. Extra predicted stitches are still penalized by the separate complete-matching endpoint. Check the two diagonal scores against the official matched and over counts and reproduce the original corrections, harms, cut failures and displacement limit.

For treatment 1 and control 0, compute geometry and correspondence components in twice-seam units

    G2 = (S10 - S00) + (S11 - S01)
    A2 = (S01 - S00) + (S11 - S10)

Here the first index is the geometry. Average over both paths to avoid privileging a control assignment. Verify G2 + A2 = 2(S11 - S00). Record fixed-assignment gains and losses separately on both paths. The interaction is S11 - S10 - S01 + S00. Contributions describe a measurement, not causal effects. Resample paired designs with replacement 10,000 times at seed 1212 to give percentile intervals in passing seams per design on the crossed subset.

## Retain the whole-design decision

Tabulate transitions into and out of complete matching, independent verification and joint success. Split verification gains and losses by whether both assignments were complete, and by whether the reference stitch correspondence was identical. A design that is matched differently can still verify. A verified design can still carry an incorrect instruction. Report whole-design gains and losses on the original denominator.

If an apparent increase in passing seams has a nonpositive geometry component, do not attribute it to improved length execution. If fixed-assignment geometry helps but complete cases lose verification, check cutting failures and instability before testing another assignment loss. If the predeclared advancement criteria fail, keep the earlier control regardless of this decomposition.
