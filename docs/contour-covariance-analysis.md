# Reading changes in geometric correspondence

This supplement specifies how to describe the [covariance screen](contour-covariance.md). The screen and its gate stay fixed. The blind proposals and the first 16 scores were sealed before writing this supplement. The full scoring job was active. No preliminary score totals were used.

## Paired uncertainty

Compare Full against each baseline in all 500 designs and in the two nested support strata. Keep complete, complete without a T1 failure, clean, cut failure, IoU and stitch F1 as separate metrics. For clean require complete matching, no T1 failure and no independent directed error above 3 mm on that initial drawing. No rematching after final execution enters this outcome. Use the same 10,000 paired design bootstrap samples and signed-contour group resampling as the [construction experiment](typed-construction-results.md), seed 1212. Use the original reference contour keys even if the proposals change shape. Report positive, negative and total group counts. The intervals are descriptive on a repeatedly used development set and do not implement a new selection rule.

## Separating local geometry and assignment changes

Decompose gains and losses of clean designs by the first failed check on the losing arm in this order. Rejection, incomplete matching, T1, independent length. Count simultaneous failures only at the first condition. In addition, across all designs split stitch addresses into stable matched targets, changed matched targets, lost and newly matched targets, and absent matches on both drawings. A stable match requires identical ordered target addresses on the same generated pair. For stable matches count new and corrected directed violations using each arm's previously recorded bad indices. No change in correspondence earns repair credit. For rejections charge no matches and retain all generated addresses of the underlying plan for this partition. Report the counts of proposed panels supported by fewer than two training examples, where the sample covariance has no information about co-motion, and how many designs contain at least one such panel.

Use the decomposition to choose between revisiting how the shape prior is indexed and how the seam terms interact with contour deformation. Do not interpret a change in the marginal number of residual failures as a repair count on common addresses.
