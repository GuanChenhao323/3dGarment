# One stitch total in a joint boundary and pairing model

The [five-drawing audit](bounded-center-results.md) found 173 stitch count errors in 500 Joint plans. The previous [serial count study](panel-counts.md) fixed per-panel quotas and generated edges in sequence. Here a single equality can change the entire panel roster, edge subdivisions and partners together. The [same discrete scores](conditional-links.md) and the same training vocabulary are used throughout.

## Development protocol before the run

Use the frozen 500 images and existing subgroup labels. Pilot on 1–8 and 113–120. Replay the pilot when expanding. Keep rejected cases in every denominator. No retraining or test images.

1. Replay Joint. Retain the complete Degree model as a separate comparator.
2. Forecast uses the number of stitches in Degree's image-only plan. Add one equality to the Joint exact cover. Each selected link contributes its multiplicity, counting each seam once even within a panel. Preserve the original solution if it has that count. Otherwise minimize the original cost with the additional equality. Seal these predictions before opening references. This uses a second fit and is an intervention, with no claim of equal inference cost.
3. Reference substitutes the true total alone. This is a privileged diagnostic. The same equality, deterministic solver, nonnegative cost pruning and 2,000-node limit per solve apply. A failure earns zero. Check all returned counts after serialization, replay the baseline actions and scores, and save one record per design.

The primary structural endpoint is the exact signed contour graph. Report panel multigraph and oriented order as intermediate outcomes, gains and losses versus Joint, and design-paired 95% bootstrap intervals. These are exploratory on development images. Reference can only change a plan that is already incorrect by count, so it cannot lose a match on any of these three endpoints. It assesses the value of correcting that error with this optimizer, without measuring inference accuracy.

Advance Forecast to drawing only if it exceeds both Joint and Degree on exact matches overall and preserves or improves on both in oriented matches on 111 unseen contours. Otherwise retain Joint. Investigate learning global counts if Reference recovers at least ten additional exact matches overall **and** at least one on the 62 new orders. Otherwise inspect which local mask choices still block recovery. Graph agreement alone does not establish verification, fidelity or correct rule inference.
