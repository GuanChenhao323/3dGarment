# S303. Learning the number of panels of each degree through layout probabilities

In [S289](tuple-reach-results.md) four image planners all missed the stitch count on 30 of 42 unfamiliar multigraphs. The [earlier count diagnostic](novel-counts-results.md) found that an externally supplied degree profile was more informative than just the total. Here supervision enters the original layout probabilities during training. Use the same unconstrained image information and the same exact-cover constraints at inference. Do not provide counts or a garment template to the generator.

## Matched training

Use S243 Height's typed choices, spatial image features, parameter count, initialization, 18 orders, optimizer and learning rate schedule for three fits. Train on the existing 10,000 training inputs only after a two-epoch pilot on the first 128. All three use the same sum of local cross-entropies as Height plus one auxiliary term with coefficient one. The original Height with no auxiliary is the anchor. Keep S286 Incident as a separate archived comparison.

For each potential panel, sum the probabilities of the options in which the panel is present and has at least d sewn edge addresses. Include d = 0 for presence, with thresholds up to the maximum training degree. A loop occupies two addresses. The total number of panels is the first column sum. The sum of all the other columns is twice the number of stitches on a feasible layout. Check this identity on the training targets and the equivalent total from the link choices.

* Slot sums squared probability errors for each panel and threshold.
* Mean compares each column sum to the observed count, using twice the smooth L1 loss with unit transition. It has unit cost for a single count error.
* Count treats each column as a sum of independent Bernoulli variables before exact cover. Multiply their probability polynomials and sum squared CDF errors over all possible counts and thresholds. This is the ranked probability score. A deterministic prediction costs the absolute count error per column. [Recursive cardinality models](https://arxiv.org/abs/1210.4899) motivate combining count distributions. The auxiliary distribution is a training surrogate. It does not model dependencies imposed by exact cover.

The model only receives the original images at inference. It emits the same boundary masks, stitch bundles and typed commands as the controls. No extra head, count labels, global histogram, lookup at validation, cost correction, reordering of proposals or reference-based selection enters prediction. The historical training mode is scored separately as in S286.

## Evaluation and decision

Seal and replay the first eight predictions and grades before expanding to 500. Reproduce the original Height decisions and reference scores. Include the nested 111 unfamiliar contours and 42 unfamiliar multigraphs. Primary contrast is Count against Slot on multigraph recovery on the 42. Report both other fits against Height, Count against Mean, and all three against Incident. Retain failures. Include panel count, stitch count, both, multigraph, signed cyclic order, exact discrete contour, complete named correspondence and full named instructions. Use paired gains, losses and the previous 95% intervals over reference contours. Tabulate which of the 30 previously missing stitch counts are now recovered, and how many reach graph or signed order, for each fit. Do not count a union as a generator.

Advance a new fit to a paired drawing test on the 42 if it recovers at least two additional graphs there over Height, retains at least Height's signed count there and loses no more than five signed matches on the full set without additional invalid outputs. Also advance Count and Slot together if Count gains two novel graphs against Slot without a loss of novel signed matches, even if Height remains stronger. A positive structure claim requires a favorable lower interval and downstream checks. If none qualify, use the failure breakdown to decide whether capacity, search or ranking needs further work. This is a development study. Keep the reserved inputs sealed.
