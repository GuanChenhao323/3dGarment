# Cutting a sewing address inside a generated curve

## Decision and conditions

[Whole-edge capacity](jacket-counts.md#a-per-panel-capacity-bound) failed on all 32 correctly counted drawings. We ask whether allowing two additional boundary vertices helps locate the right seams without moving the outline. This retrospective diagnostic uses the same 16 external sleeveless jackets and the two frozen adapters with panel and seam counts supplied. There are no new image labels. All attempts stay in the denominator. Keep the old pair predictions as controls.

Each of the 191 planar training edits has the same gap graph. The widest panel has four sewn spans with an unsewn span between neighbors. Two successive joins go to each of the two remaining panels, each of which has two separated sewn edges. Use this family-specific prior in all new conditions. Do not supply the identity or size of the reference back. Enforcing this graph makes structural recovery a construction check. It cannot demonstrate that topology was inferred from the image.

Use the widest generated panel and exactly two cuts. Preserve each original edge as a chain of exact restrictions in its native curve parameter. Every seam consumes one interval and every interval has at most one partner. Search both choices of the first partner, all cyclic starts and all allowed nonadjacent edge pairs on each smaller panel. Use the archived classifier fitted on edited training drawings, with panel normalization fixed before cutting. Score by summed pair logits.

* **Uniform** places antipodal cuts at one quarter and three quarters of the closed perimeter by arc length. If a cut coincides with an old vertex, try successively shifting both by 1/64 of the perimeter.
* **Longest** bisects the two longest edges by arc length.
* **Midpoint** searches all pairs of distinct edges, bisecting each by arc length.
* **Adaptive** chooses two positions from the quarter, half and three-quarter arc lengths of every edge, including two cuts on a single edge.
* **Length** uses the Adaptive search with negative absolute length difference divided by the longer length, in place of the learned logit.

Keep the unmodified generator and the earlier unconstrained Edited selector as additional comparisons. Seal predictions before opening the reference drawings. Use the original panel assignment throughout. Recompute edge matching using the same geometric matcher. Count the 64 recovered reference joins per adapter and paired wins, losses and ties by design. Record complete matches, gap agreement, T1 cut validity, coordinate drift and additional cuts within 10 mm of a reference seam endpoint after centroid alignment. Credit each reference endpoint once, only if no original vertex already fell within 10 mm. Also report the 5 and 20 mm sensitivity. A cut outside this set is unsupported by this check, which is sensitive to alignment.

Primary contrast is Adaptive versus Uniform. Require more matched joins on both adapters, no loss of cut validity, and improvement over both raw outputs before advancing this variant. If search scores rise without better matches, test the scoring function and edge correspondence separately. If uniform subdivision suffices, retain the simpler rule. No seam intent, flip, rendering or XPBD claim follows from this experiment.
