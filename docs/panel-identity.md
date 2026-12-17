# Can a generated drawing warn of a correspondence change?

The [crossed diagnostic](stronger-construction-results.md) localized the F1 drop to panel reassignment. A reference shape is unavailable to the generator. Can deformation relative to other proposed panels warn that two identities may become confusable? Test this on the same 500 development images without additional training. No reserved inputs. This is exploratory after the failed Strong screen.

## Blind predictions

Read the archived NoEase and Strong drawings only. The generated addresses, panel order and curve parameters are fixed. Center each seam-line outline at its area centroid, sample 128 equal arc-length positions and sort projections onto each of 16 evenly spaced axes on a half-circle. Concatenate the sorted values, dividing by the square root of the number of values. Euclidean distances then measure RMS shifts in projected quantiles in mm. Keep scale and orientation. This descriptor can alias shapes and finite sampling depends on the starting point.

Write old and new descriptors as a and b, with u = b − a. Score the design by the maximum over distinct panels i,j of

    R = ||u_i − u_j|| / max(6 mm, ||a_i − a_j||).

A common displacement in descriptor space cancels. For old separations of at least 6 mm, R below 1/2 preserves at least half the old separation by the triangle inequality. The 6 mm floor limits sensitivity to near-duplicates at the existing 3 mm seam scale. Neither the bound nor this floor guarantees a correct geometric assignment. Set R to zero for a single panel.

**Relative** keeps NoEase for the entire garment if R reaches 1/2 and Strong otherwise. This is the only candidate. Selection precedes reading reference scores. Keep both alternatives unchanged. The intervention adds a second construction and no reference or new prediction. It can only choose between existing drawings. This does not clear the failed gate on Strong alone.

## Diagnostics and controls

Before reading the grades, seal scores and decisions. Measure two simpler reference-free baselines, maximum individual descriptor movement and number of panels. For aggregate comparison let each keep NoEase on the same number of highest-scoring images as Relative. Break ties by a fixed hash of development rank. These two budget controls use the whole batch. Include both constant policies. No threshold search. First run the original 16, then all 500, reproducing the pilot before deriving the budget controls.

Reuse per-drawing sealed independent checks, including their fresh assignments. Verify exact row provenance. For reference panel assignment change, F1 loss and F1 gain versus NoEase report rank AUROC with half credit for ties, flagged and missed events, and false alerts. Report the first outcome conditional on equal panel count as well, pooling pairs of positive and negative designs in each count. This checks whether a maximum over panel pairs merely detects larger designs. Check mean IoU, F1, failed cutting, complete correspondence, safe and clean designs, own-rule passes, motion, corrected and introduced violations at identical addresses. Separate the fourteen earlier selections, the other 486, the 111 unseen contours and the 42 novel graphs. Use the previous paired intervals across designs and signed contour groups for Relative against the constant and budget controls.

## Decision

Advance Relative to matched-budget final comparisons only if it passes the [Strong construction rules](stronger-construction.md) with a strict net clean gain over NoEase on all 500, and at least as many clean designs and at least as high mean F1 as both budget controls. Separately, support a specific warning about panel assignment only if the change AUROC exceeds both simple scores and the within-count AUROC exceeds 0.60. If the warning detects both F1 gains and losses similarly, it signals instability without direction. If the candidate fails, do not tune the threshold on the same labels. Use evidence about direction to determine whether geometry can choose a better result or whether we need image evidence about intended panel roles.

[Wang et al.](https://arxiv.org/abs/2607.21213) infer panel connectivity and finer seam correspondence from disjoint pieces with learned graph features. Here stitching is already predicted, and the question concerns stability of identity during a constrained deformation. The prior [sparse contour diagnostic](contour-proxy-results.md) used reference panels. This test makes its decision entirely on two generated drawings.
