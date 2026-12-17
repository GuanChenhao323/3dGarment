# Can a blind planner exploit the second local option?

The [feasibility result](local-recombination-results.md) changes the question. A necessary local choice can be the second best under one model and appear in no final plan. A sum of local log scores may count a coordinated change many times, since changing a panel can require changes at several incident seam groups. Test whether avoiding the single largest local disagreement offers a better trade-off. This is a development experiment, separate from the registered comparison of autonomous 8B generators.

## Frozen comparisons

Use the identical nine trained classifiers and their shared top-two menu on every image. That menu includes everything in the smaller menus and may contain more than two options per group. Use the arithmetic mean of the nine unnormalized structural logits at each option. Subtract from the best score in each group to obtain a nonnegative regret. Each image gets one plan per rule. No topology, novelty or feasibility record from grading may enter decoding.

* Sum minimizes total regret over the enlarged menu. This is equivalent to maximizing the product of the nine heads' local probabilities.
* Bottleneck minimizes the maximum selected regret, breaking ties by smaller total regret. Use Sum unchanged if it attains that same maximum. Record the extra solve cost.
* Restricted repeats Sum without the second options. This isolates the effect of expanding the menu.

Use the original endpoint and action constraints, one CPU thread and 2,000 nodes per solve. Keep failures in all denominators. Attach the same operation reader to every plan using the three Typed heads, averaging their logits before selecting the operation vector conditional on the chosen structural option. Also attach the conditional training mode from the same table. Preserve addresses and instructions, then grade. Reuse 16 pilot and 500 development images. Verify every menu and the original option scores before solving. This tests choice rules with equal learned inputs. Neither arm is a pure geometry-only training baseline. The collection of nine models is more expensive than an individual fit.

## Decisions

The primary contrast is Bottleneck versus Sum on multigraph agreement. Report paired gains and losses, 10,000 design and exact-target-graph bootstrap replicates with seed 1212, full signed contour, both totals, oriented order, the 111 unseen contours and 42 unseen graphs. Count how many of the 12 added graph opportunities are selected. Record how often a new plan differs from all nine original proposals. A secondary comparison of Sum against Restricted tests menu expansion. Retain original Joint as a historical comparison only.

Before interpreting the blind results, test whether adding only second-choice panel masks or only second-choice seam bundles to Top one can recover each of the 12 new graph opportunities. This diagnostic receives a target graph. It does not select candidates.

Advance to a shared drawing test if Bottleneck gains at least three novel graph hits and one oriented order over Sum while losing at most five exact contours on all 500. Apply the same gate to Sum relative to Restricted. Require a positive lower paired bound at both resampling levels for a claim of better overall graph recovery. If all three miss most new opportunities, test whether any solver changing only the weighting of the same local evidence can plausibly recover them before trying more weight schedules.
