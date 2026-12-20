# Which panels meet, how many stitches, and at which edges?

The [single-stitch comparison](atomic-edges-results.md) lost 113 previously correct graphs after relaxing the two local dictionaries. Among 89 losses with correct named rosters but incorrect seam totals, 58 changed only the multiplicity of existing inter-panel connections. A representation that predicts each connection separately could supply evidence before choosing its individual edges. [Wang et al.](https://arxiv.org/html/2607.21213v1) estimate a panel graph before reconstructing detailed correspondence on given shapes. Here all predictions start with the same image, including edge existence. Parallel stitches may be disjoint and can carry different instructions.

## Model and fixed design choices

Reuse the frozen Typed single-stitch model (Free) for three-state edge logits, symmetric stitch log probabilities and per-stitch instruction vectors. Its elementary stitch records specify ordered operands and flip. Learn two image predictions for each unordered pair of named panels including loops. The first logit gives the odds of making any connection. A separate softmax gives the number of stitches conditional on contact. Allow only positive counts previously observed for this panel pair. Of 202 pairs, 155 have just one positive count. Keep the empty option even for frequent pairs. Sum Bernoulli cross entropy over pairs and conditional categorical cross entropy over positive contacts. Use the same two-layer image network, features, seed 1212, optimizer, clipping and 18 training orders as Free. This auxiliary network adds compute relative to Free. All comparisons among the new readouts reuse the same two fits.

Let L be the existing symmetric stitch log scores for a pair. The log weight for a selected set S of k distinct stitches is

    contact log odds + log P(k | contact, image) + sum(L[t] for t in S) − log Z(k).

Z(k) is the coefficient of degree k in the product over available stitches of (1 + exp(L[t]) x). Compute it by a descending log-space recurrence. Thus before enforcing endpoint constraints, scores sum to the specified count probabilities within a contact. Z includes assignments that use an endpoint twice. This is a local distribution over sets. Disjoint use and consistency with edge states are enforced globally, with no claim of a normalized posterior over feasible garments. Add the original edge-state score including absent, free and sewn. Use zero contribution for absent connections. Optimize counts, masks and stitching jointly, maintaining the action limits, exact coverage, original 2,000-node cap and every rejection. No complete mask or stitch bundle dictionary in the new readouts. Numerical instructions stay attached to each stitch.

## Four matched decoding rules

1. Support uses only the count restrictions and the original Free objective. It has no access to contact probabilities.
2. Frequency uses the predicted contact odds and the empirical conditional count distribution from the training set, with the subset normalizer.
3. Predicted uses the full score above.
4. Shift uses the same contact odds but takes only the conditional count scores from 250 positions away. Single-positive-count pairs cannot change.

Keep the frozen Free, Bundles and Coupled predictions as comparisons. The complete bundle restriction can rule out additional stitch layouts at a given count. Pilot training on 128 training rows and two epochs. Generate on the established 16-image pilot and then all 500 before evaluation. No development targets enter training or decoding. Verify selected objectives against direct sums and tiny cases against enumeration. Keep a receipt and per-image decisions on the research server. Use the established full denominators, paired gains and losses and 10,000 signed-contour group bootstrap resamples. Neither E1 nor new data enters the study.

## Decision

Report structural results and complete signed commands at 3 mm on 500 designs, 111 unfamiliar contours and 42 novel panel graphs. Also report panel-pair contact errors, count errors on shared contacts and how many of the 89 previous failures each arm restores. That subset was selected using outcomes on this development set. It is diagnostic only. On pairs present in the reference with more than one possible count, compare the raw conditional predictions to frequency and shift before the solver, conditioning only for evaluation. Report out-of-support cases.

Attribute a structural benefit to count prediction only if Predicted beats Frequency, Support and Shift by at least five graph matches each on 500 and gains at least two graphs on the 42 over Frequency without fewer full commands overall. To promote to seed replication and full drawing additionally require at least eight novel graphs, six novel signed orders, 302 overall graphs and 107 full programs. If the raw count prediction helps but joint decoding does not, inspect whether the globally chosen count ever used the local correction. If even reference counts would leave wrong partners or boundary ordering on existing proposals, distinguish the count and address bottlenecks. If the main comparison fails, do not tune weights on this split.
