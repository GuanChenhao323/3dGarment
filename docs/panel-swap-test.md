# Is one swapped pair the main error?

The [independent assignment audit](edge-assignment-results.md) identified 103 original Joint designs with a strictly positive panel cost gap among 500 development inputs. The [relative outline study](relative-outline-results.md) compared near neighbors during training but added only one complete correspondence over the Individual control. Before fitting another model, check whether the loss addresses the pairs that actually disagree. This diagnostic reads the saved Joint drawings and a privileged reference assignment. It cannot improve any reported score.

Use the same stored witness per design, minimizing panel cost under incidence and then edge excess over tied panel minima. Compare its permutation with unrestricted centroid-aligned panel matching. Count changed panels and cycles. Among the 103 failures, count those satisfying **all** of the following.

1. Exactly two panels change partners in the saved witness.
2. At that panel assignment, a complete sewing correspondence is possible at the minimum unconstrained edge cost (excess at most 1e−8 mm).
3. At least one of these two reference panels chooses the other under the original 16-direction vertex support neighbor rule.
4. Squared distance in the 16-dimensional signature strictly favors the incorrect swap over the witness. For a correct ordering with predicted difference u and target difference v this happens when their dot product is negative. Use a 1e−6 square mm tolerance.

Report each stage cumulatively and the counts of original panel, edge and graph failures that Individual and Relative recover and lose. Keep separate counts for unseen targets. Check the Hungarian and saved witness costs against the original excesses. The chosen witness need not minimize the number of changes and a tie on edges need not be selected by the actual matcher. Bounds refer only to that witness.

If at least 52 of the 103 meet all four conditions, test a direct ranking loss on support neighbors. Otherwise drop that intervention. If most failures involve positive edge excess too, prioritize a joint model of cyclic boundary segments and panel contours. If the signatures fail to flag otherwise isolated swaps, investigate the role of curves and concavities before retraining. No change to the matcher or reserved comparison.
