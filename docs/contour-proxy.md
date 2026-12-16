# Can a low-cost shape loss detect incompatible panel permutations?

The [previous check](panel-swap-results.md) suggests testing the entire panel permutation. Restrict the comparison to 316 of the 500 Joint and Free drawings whose panel multigraph permits a correct assignment. The 103 strictly positive panel excesses are the positive group. The 184 complete assignments are the negative group. Report the other 29 separately. The 184 incorrect graphs cannot be corrected by a geometry loss at fixed topology.

Compare six cost matrices, with generated panels as rows. For each, subtract the unrestricted Hungarian minimum from the minimum cost of a panel assignment preserving all loop and pair multiplicities. A positive excess above 1e−8 flags a conflict. Use the saved reference graph only for evaluating this diagnostic. Check the saved number of graph permutations on previously disputed cases and reproduce the positive group with the original dense evaluator. Stop on any discrepancy.

* Vertex and Curve use mean squared difference between 16 support values after bounding box centering. Use respectively the vertices or the flattened boundary (0.1 mm tolerance).
* Chord64 and Curve64 use 64 points equally spaced in perimeter, centered by polygon centroid. Compare symmetric mean nearest-point distance, with straight edges or the same flattened boundary.
* Hull64 applies the same sampling to the convex hull of the flattened boundary, starting at the first retained hull vertex in boundary order. This intervention changes the center and spacing as well as removing concavities.
* Curve128 doubles the sampled points.

The comparison measures agreement with the existing geometric evaluation, not physical correctness. Curve64 and Curve128 approximate that evaluation directly. The choice concerns an auxiliary training objective, never a change to independent grading. Require at least 80 of 103 positive cases and at most ten false alarms on the 184 complete cases. If either sampled curve proxy passes and improves the sum of sensitivity and specificity over Vertex by at least 0.10, use the least expensive qualifying curve resolution for the next training test. Otherwise defer this loss. Compare Chord64, Curve64 and Hull64 on the same cases to guide the choice of geometric primitives. Keep the original solver, predictions and development denominators intact.
