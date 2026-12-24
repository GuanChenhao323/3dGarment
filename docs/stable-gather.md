# Do learned amounts survive execution on the same seams?

The [Conditional comparison](gather-attribution-results.md) counted correct instructions and correct geometry separately. They may occur on different stitches. The [neutral controls](neutral-lookup.md) hold the initial coordinates and stitch addresses fixed. With their full scores still sealed, specify a stronger paired test of *where* the solver delivers the intended amount.

[DressWild](https://arxiv.org/html/2602.16502v1) couples discrete token prediction to a continuous regression loss on geometry. [GarmentCode's interface implementation](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py) stores gathering factors for sequences of edges. Neither an accurate coordinate nor a plausible multiplier alone establishes recovery and execution of the intended instruction at a particular stitch. This test uses the frozen representation at the level of edge pairs, retaining subdivision.

## Common addresses and failures

Use every reference stitch of all 500 development inputs. Keep the original independent initial map. Reuse final assignments after the 10 mm projections for Late, Local, Fixed and Equal10. Missing targets, solver failures and lost assignments get zero. Do not switch reference pairs after projection. Check the preassigned donor, the original flip bit, and the post-projection assignment to the same ordered target edges. A stable length pass requires all of the following.

1. The predicted stitch mapped to this target initially and the flip bits agree.
2. The same ordered map survives independent geometric rematching.
3. The final curves satisfy the target relation within 3 mm.

A strict local pass also requires the declared operation, donor and amount to pass the existing instruction test on the target receiver, and the output to satisfy that declaration within 3 mm. Use the attached declarations as in the parent study. For each group also retain instruction-only successes, first failures, and the intersection of correct instruction and fixed-map length before testing stability. Within a design a local pass tolerates missing other stitches, cutting errors and wrong overall topology. It cannot upgrade whole-design verification.

## Paired test

Partition the 14,266 reference pairs into plain, ease, 1.10 gathers and other gathers using the original 1e-6 tolerance. The primary measure is the number of strict local passes on the 2,463 other gathers per input design, Late minus Local and Late minus Fixed. Equal10 is contextual. Count changes in stable lengths on all four families to detect costs to ordinary joins. Report paired gains and losses on the very same target identities, design totals, and structure-resampled 95% intervals (10,000 replicates, seed 1212, 325 contour groups). Also report the 111 unfamiliar contours and 42 novel graphs. No resampling of individual seams.

Count a protected design gain for A over B if some other gather gains a strict pass, no other gather loses a strict pass, no target stitch loses a stable length pass, and A introduces no garment-level cutting failure versus B. Require a valid A solve. Reverse A and B for protected losses. This conservative measure excludes gains paid for by a local loss elsewhere. It cannot prove the unchanged design is manufacturable.

Report evidence for a local advantage over a control only if the primary structure interval is strictly positive and protected gains outnumber protected losses. Require both controls to credit numerical prediction. If correct instructions seldom survive execution, inspect stabilization and geometry. If they survive locally but whole garments still fail, prioritize missing and conflicting requests elsewhere. Do not change the reserved test or its endpoint.
