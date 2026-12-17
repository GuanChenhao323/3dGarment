# Learn panel and seam choices under a local conservation law

The [development breakdown](neutral-correspondence-results.md) finds 175/500 designs with a count error before geometry is matched. A previous [conditional readout](conditional-links.md) kept the classifier fixed. Here the original image network will receive a different gradient during training and use exactly the original Joint decoder. No totals, target panels or relationships are supplied at inference.

## Objective

The unconstrained Joint training distribution q is a product of softmax distributions, one for each optional panel mask and each optional bundle between two slots. Let E_p mean that the number of occupied mask positions on p equals the sum of multiplicities of all its selected links. A self-link contributes twice. Every valid full assignment satisfies all E_p. This local check ignores positions, the global length limit and whether other panels can use the selected links.

For a valid training assignment y the loss is

$$L=-\log q(y)+\tfrac12\sum_p \log q(E_p).$$

This is a tighter upper bound on the negative log probability of y conditional on global validity. For the proof, take the expectation of the product of event indicators. Integrate one independent group at a time. At most two indicators depend on it. Apply Cauchy–Schwarz to these two functions (use the constant one if only one depends on it), replacing each by its root mean square over this group. These operations introduce no new dependencies. At the end the expectation is at most the product of square roots of the event probabilities. The probability of validity cannot exceed this expectation. Both inequalities can be strict. The sign of the correction is positive. It removes some probability mass of impossible alternatives from the normalization. It does not reward high standalone feasibility as a regularizer would.

Compute each log probability exactly up to floating point by grouping options with the same integer contribution and convolving them in log space. Check the loss and gradients against exhaustive tiny cases, under per-group shifts, with loops, unused slots and repeated links. Enforce the count identities on all training rows. Broader context includes [relaxed structured prediction](https://arxiv.org/abs/2001.04437) and the [separation of sewing topology and panel geometry](https://arxiv.org/abs/2609.23548). We use neither paper's implementation.

## Comparison fixed before training

Use the Joint network, original 1,440 image features, 10,000 training pairs, seed 1212, exact 18 epoch orders, optimizer, dropout, clipping, vocabulary and inference limits. Compare final checkpoints only. First fit 128 images for two epochs and then fit the full split. Reuse the frozen Joint predictions and verify their decoded scores. Seal raw logits and actions for the modified loss before reading any held-out target. Verify the original 16 pilot plans on the full run. No search on the reserved split. Use one CPU thread and no GPU.

Measure valid plans, counts, panel multigraph, cyclic sewn order with directions, and signed contour on all 500. Include rejected outputs as misses. Report paired changes relative to Joint, including resampling by design and by reference signed contour. Preserve the earlier 111 unseen signed contours, 42 unseen incidence graphs and 31 unseen graphs missed by the earlier pool. Structural experiments on these images are exploratory.

Proceed to matched drawing and independent checking if incidence improves without losing either oriented order or exact contour overall and without losing incidence on the 42. Also check coverage separately if incidence improves by at least three on the 42 with at least two hits among the 31. Otherwise stop this loss variant. A plan passing these gates still requires correspondence, executable rules, geometry and coverage tests before making a generation claim.
