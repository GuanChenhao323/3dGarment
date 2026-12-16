# Does a recovered graph carry the requested rules?

This is a follow-up on the 500 development images. We know the [topology results and the first garment comparison](conditional-link-results.md). The question is how much of an observed change in panel graph agreement survives independent garment verification and recovery of the entire reference program. This analysis uses existing plans, drawings, and initial and final matches. It changes no generation, scoring thresholds or reserved test.

## Comparisons

1. With Separate instructions compare Conditional and Half against Joint. Hold all drawing heads constant.
2. With the same drawing heads compare Degree against Weight and Joint, and Weight against Joint. Group paired designs by panel incidence gained, lost, right in both, or wrong in both. Within each group count the transitions in full matching, verification, exact signed contour and joint success. Keep designs with wrong counts and unsuccessful drawings.
3. On the Conditional plan, compare Separate against Equal and Coupled against Measured. The latter tests the supervision source at matched architecture. For each method score the declared program on its initial matches. Also score with the matches from Separate fixed across the four methods. This last diagnostic checks whether a different geometry-to-reference assignment accounts for a change in instruction recovery. It cannot establish a verification result under that intervention.

## Endpoints

Use the [existing independent reference test](rule-recovery.md) for kind, direction and amount, using the reference receiver length for the 3 mm tolerance. Require a complete nonempty bijection, with no duplicate or unmatched predictions, for a full program hit. Track the same test on nonmodal gathers separately. Keep each model's sign and donor convention. The aligned and supplied references enter scoring only.

Joint success requires independent verification, full program recovery and satisfaction of the predicted instructions by the final drawing. Also count joint success with exact signed contour. Partition verified designs that fail joint success by the first failing test in order of type, direction, amount and self-compliance. Record gains and losses with 10,000 whole-design bootstrap resamples at seed 1212, without multiplicity adjustment.

For the training comparison, if most of the **newly correct** multigraphs still miss full correspondence, inspect boundary and address alignment before investing in another count loss. If most match but miss joint success, separate instruction recovery from geometric execution on that group. The groups are selected after prediction. Their sizes describe these runs and do not estimate a causal effect of supplying the correct graph. No development result substitutes for the paired 8B study.
