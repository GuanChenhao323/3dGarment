# Predicting how many panels have each degree

The [reference histogram diagnostic](profile-conditioning-results.md) motivates testing this variable as a learned image condition. Use only the frozen 10,000 training sequences, their projected images and the Joint planner trained on those images. Use all 500 development images at evaluation. Do not select examples by reference novelty during inference. The 42 novel multigraphs and 111 novel contours are reporting groups. Neither represents proven library-external design.

## First decision before new training

Estimate the marginal distribution of the number of panels with each degree from the existing image logits. Sum local mask probabilities by degree at each optional slot, with absence separate from degree zero. Convolve the slot Bernoulli probabilities to obtain the distribution of the count in each bin. This assumes independent slots before exact-cover constraints. Test the distribution as a diagnostic of the information present in the unconditioned scores. Store the per-bin median counts. Never issue these counts as hard constraints independently, since their sum can be inconsistent.

Compare to the histogram of the actual Joint selection, the same marginal calculation with image scores rotated by 250 ranks, and training-only bin medians. Before scoring compare all archived Joint actions and image costs. Use the sum of absolute bin errors, exact histogram hits, and frequency of inconsistent totals or odd degree sums. Report paired differences and whether the estimate can improve any of the 36 missed new graphs at the histogram level.

## How this changes the method

If marginal medians reduce mean histogram error over Joint and add correct profiles on at least three of the 36 novel misses, score cumulative count thresholds inside the constrained search with these frozen probabilities first. Otherwise learn the tail probabilities P(number of degree-d panels ≥ j | image) directly from the training histograms. Compare against the identical head trained on shuffled profiles, a counts-only head and the original Joint and slot-specific Degree planners. Preserve the same image features, minibatch orders and budget across fitted heads. Decode feasible masks and partners together. No reference histogram enters autonomous generation.

For either branch, keep structural and end-to-end decisions separate. A new graph must retain contour order, permit geometric matching and pass independent verification to support an improvement in the final garment. Reuse identical drawings only where actions and inputs agree. Freeze the scoring weights and adoption tests before rerunning the planner.
