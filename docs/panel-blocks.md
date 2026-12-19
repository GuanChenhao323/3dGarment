# Should a panel and its sewing links be reconsidered together?

[Previous test](masked-plans-results.md). On 16 of the 23 new graphs that lost directed feasibility under confident structural hints, either predicted panel masks or predicted link bundles already excluded the target. We now intervene on the generation procedure itself, before consulting target labels.

## Fixed inputs

Reuse seed 1212 of the frozen [masked Typed planner](masked-plans.md). It generated the image-only panel slots, boundary masks, link bundles, flips and directed operation vectors. Reproduce its selected labels, hint mask and both covers' objectives from the archived fit. No new training. Only a model score, the image and predictions for that image enter each decision. Retain the original Typed planner, the masked first pass and its confidence-based second pass as frozen comparisons.

## Simultaneous replacement

Start with the exact same hint vector as the confidence-based second pass. Form one block for each possible panel slot, including absent ones. Its targets are the panel mask and every bundle slot incident to the panel, including loops and currently absent links. In each block remove **all** its targets from the hints and recompute the logits for that entire block together. A loop and a panel each receive one vote. Every link between distinct panels receives two votes. Average the unnormalized logits over votes for each slot, equivalent to a normalized geometric mean within a slot. Pool over role vectors by log-sum-exp to score each structural option. Solve a single global cover with the original constraints and 2,000-node limit, then attach the highest-scoring operation vector on the selected option. Use the original median amounts. Each member of the original plan can change.

- Random keeps the central panels, permuting the link columns of the block incidence matrix within strata of loop status, predicted presence and original hint visibility. Use NumPy PCG64 seeded with [1212, rank] and ascending indices within each sorted stratum. This preserves every block's counts by stratum, number of masked hints, number of votes per slot, inference batch size and solve budget. Chance coincidences stay. Record the number of distinct assignments between the two conditions.
- Self predicts each slot after removing just itself from the same hints. It lets all choices change without a shared blind spot for neighbors. This diagnostic has a different inference cost.

Save masks, aggregated scores and generated plans privately. Use first-pass costs to certify a safe pruning bound on each new optimization: no single nonnegative cost can exceed the cost of that feasible incumbent under the **new** scores. Check the resulting feasibility and objective. Initial failures, solver failures and compilation failures count as failures. Use ranks 001–008 and 113–120 before 001–500. Seal all predictions before grading.

## Decision

Primary contrast is Block minus Random on full ordered instruction recovery (Sewn, 3 mm) for the same 500 images. Retain every denominator, graph, signed order, exact boundary, operation type, donor, named instruction hits, rejection and paired gains and losses. Include subsets of 111 unfamiliar contours and 42 unfamiliar multigraphs. Report 95% paired percentile intervals for 10,000 image and signed-contour resamples, seed 1212. Also compare Block with Self, both masked passes and original Typed. Compare the scores and selected plans of Block and Random to distinguish an inactive intervention from changed predictions without a net gain.

Promote only if Block gains at least five complete programs over Random, Self and original Typed individually without losing more than five exact boundaries to Original, or if it achieves at least two complete unfamiliar multigraphs and exceeds Random and Self there while retaining the overall original count. Otherwise stop varying the arrangement of this fit's hints. No evaluation on reserved inputs, no interpretation as a test of geometry or population generalization.
