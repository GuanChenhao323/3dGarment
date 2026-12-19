# Is a target-dependent assignment margin worth training?

The [prior Graph fit](curve-assignment-results.md) did not improve independent verification over Shape. The [substitution experiment](witness-dimensions-results.md) found many ties *after* replacing panels, but very few in the original drawings. Test whether learning to separate distinguishable competitors would give a meaningfully different training signal before funding a full comparison.

## Fixed probe

Freeze the final Graph weights and use only the 128 **training** cases of the established small cache, in cache order. Use the small cache's frozen receiver for all comparisons. This hybrid probes local gradients on seen training examples. It supplies target action streams as in teacher-forced training and cannot estimate generation accuracy. Keep all 128 designs including zero assignment gradients. No update, validation selection, reserved inputs or changes to the scoring matcher.

For the training sewing multigraph let O(i) contain every destination of panel i over graph automorphisms, with loops and parallel edges. Let C be the usual predicted-to-target Curve64 cost and D the target-to-target cost in mm. Compare three penalties for n panels

    (min_{compatible p} sum_i C[i,p(i)] - min_{any q} sum_i (C-M)[i,q(i)]) / n

* Graph uses M=0. Check it against the original differentiable implementation.
* Flat uses 3 mm outside O(i) and zero inside.
* Adaptive uses min(3 mm, 0.25 min_{k in O(i)} D[k,j]), setting distances below 1e-8 mm to zero. The cap is a training scale. There is no change in sewing tolerance.

The first minimum is still over globally compatible assignments. The row masks alone would permit inconsistent combinations. Every compatible permutation has zero margin. An exact compatible drawing has zero adaptive loss because for its matching k the cost to j dominates the margin. The loss still penalizes an incompatible global swap even if individual row margins vanish, provided that swap beats all compatible assignments.

Take one design at a time with the same centering, geometric objective, weighting and tie cutoff as Graph. Compare unclipped full parameter gradients, before optimizer state or batch cancellation. Save the per-design penalty, assignment and cosines privately. Count materially different directions as cosine below 0.99. Stop on nonfinite or undefined total directions. Advance Adaptive to a training comparison only if at least 7 of 128 total gradients differ materially from Graph **and** at least 7 from Flat. Seven is a screening threshold of 5% rounded up. Passing would justify testing, not a quality claim. Failing ends this variant at this scale. Report Flat vs Graph for context.
