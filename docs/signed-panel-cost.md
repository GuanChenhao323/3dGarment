# Cost and limits of signed panel reassignment

[S196](equal-count-mapping-results.md) leaves 40 and 34 signed-compatible drawings blocked at panel assignment. Retain all 500 paired development images. Evaluate the 56 and 48 signed-compatible but incomplete drawings and use the 126 and 141 originally complete drawings as positive controls. Use the same protected Program and full Geometry Procedure outputs. These are reference-dependent upper bounds, never new success counts.

Measure the sum of centroid-aligned panel Chamfer costs at 2 mm sampling on the original drawing. Compare the unrestricted optimal assignment with the minimum over signed sewn correspondences, including isolated panels. Report excess by blocked, edge-only and originally complete strata. Distinguish ties within 1e-8 mm, positive excess up to 2 mm total and larger gaps. The 2 mm value is the earlier matching sensitivity scale, not a fabrication tolerance.

For each admissible map transfer every reference command to the generated endpoints, retaining the donor. Independently minimize panel cost subject to each condition below. Require one coherent map for all requests within each condition.

1. Signed order only.
2. All generated instructions agree with the mapped reference type, donor and amount under the original 3 mm rule-recovery test.
3. All mapped directed length residuals on the final coordinates are within 3 mm.
4. Both conditions 2 and 3 simultaneously.

Keep the geometry, vertices, stitches, flags and operations fixed. Do not transfer a new rule into the solver. Resolve component permutations with linear assignment after enumerating local cyclic correspondences. Save one witness for each feasible minimum. Check against an independent signed minimum implementation, and verify each witness with the original instruction scorer and nonlinear length evaluator. Check all existing Joint successes have a simultaneous witness. Run the prefix of eight before the full set.

If at least half of the panel-blocked cases in each arm have a simultaneous witness within 2 mm total excess, investigate close competing assignments. Otherwise measure how many are impossible even without a cost cap. Report the separate rule and residual ceilings on the same population. If one ceiling is strictly smaller in both arms, investigate that bottleneck. If the ceilings disagree by arm, retain separate diagnoses. No witness checks final rematching, shape validity or cutting by itself.
