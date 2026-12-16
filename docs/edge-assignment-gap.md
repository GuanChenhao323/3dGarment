# When does geometric matching contradict a correct panel graph?

The [degree experiment](plan-rule-transfer.md) recovered 24 panel graphs relative to Joint. Only five of these gained complete geometric correspondence. We ask whether the independent minimum-cost matcher could recover the remaining seams simply by choosing differently among ties. We reuse sealed predictions and never change the original scores. This is a diagnostic that may use reference geometry and topology. It cannot supply correspondences to a generator.

## Two necessary tests

Run on all 500 development designs for Joint, Weight and Degree. Keep graph misses and complete matches as separate categories. For an incomplete design with the correct panel multigraph, replay the centroid-aligned Chamfer assignment on the initial drawing and require exactly the archived number of matched stitches. The evaluator ignores seam flip. Include loops and parallel stitches. Check every edge index is used at most once.

1. A complete assignment induces an isomorphism of panel multigraphs when the two panel counts agree. Enumerate such assignments and compute the lowest summed panel Chamfer cost. Compare with unconstrained Hungarian matching. A strictly positive gap rules out complete assignment under any original optimum.
2. For every panel isomorphism attaining that minimum, compute the lowest summed edge Chamfer cost consistent with all stitches, and subtract the unrestricted edge assignment cost **for the same panel assignment**. Minimize this excess over the tied panel optima. If the first gap is zero and the second is positive, breaking ties alone still cannot suffice.

For fixed panel partners the sewn edges separate into independent blocks by unordered panel pair. Each row and column represents a whole stitch. Cost is the sum of the two endpoint edge costs. For a loop choose the less costly of the two orientations for each cell. The remaining free edges match within each panel by rectangular Hungarian assignment. Each incident degree agrees, so taking all sewn edges leaves exactly the correct remaining assignment cardinality on each panel. This decomposition is exact for the geometric check that ignores flip and cyclic order. It would not be valid for sewn edges reused in multiple stitches.

Use a tolerance of 1e−8 mm on summed costs and report ties separately from costs within 2 mm, the diagnostic budget used for [panel assignment](panel-splices.md). The second gap does not minimize the edge cost over nonoptimal panel choices. Retain any enumeration limit as unresolved. Count where the original panel permutation already preserves all multiplicities. Validate on exhaustive small rectangular edge assignments, reversed self-joins, parallel seams and cases in which only a different panel assignment achieves zero excess.

If at least half the incomplete cases with correct incidence admit complete matching at both original minima, prioritize independent tie handling. Otherwise prioritize the geometry producing the discrepancies at the most frequent failing level. Report the 24 Degree recoveries separately. Reassigning by ground truth is never a proposed improvement to generation.
