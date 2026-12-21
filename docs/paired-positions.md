# Do correlated free edges need a joint decision?

In the [reference-assisted audit](free-position-support.md), 87 of 114 additional attainable contours require two or more panel replacements. Multiple errors need not be statistically dependent. This follow-up tests for a useful shared choice under generated partner context. It uses the same development set again. No part of reserved E1 is used.

Start from Partners. For each panel key (name, ordered partner names and flips) and each simultaneously present pair of keys, tabulate the two masks from the 10,000 training drawings. Use pairs with at least 20 examples and empirical mutual information at least 0.10 nats. Sort by descending information, then lexicographic keys. Greedily take disjoint pairs. Leave all unmatched panels at Partners. This neither requires mirrored names nor forces the two masks to match.

Within each selected stratum predict the following with ties favoring the fewest changes from Partners and then lexicographic order.

- Prior uses the mode of complete mask pairs without the image.
- Separate predicts the two marginal modes on the same examples with one common set of image regression weights.
- Joint selects the most highly scored observed pair with those same weights.
- Shift applies Joint with the next development image in cyclic order, keeping the current plan, pairs and training records.

Use the existing 192-dimensional frozen image projection and centered linear ridge regression with unit penalty and an unpenalized intercept. Sum sample weights per class, including negative weights. A marginal choice can produce an unseen combination. Report this frequency, number of pairs used, proposals differing from Partners and reversions to Partners over 320 actions. The program and order must be invariant. Verify the 128-design training path, seal a 16-image pilot using the full training set and reproduce it on all 500 before using targets.

Compare exact discrete contours and common exact contour plus full numerical commands under one match. Report all, 111 unseen contours, 42 unfamiliar graphs and the 89 originally new local plans. Use the same cluster bootstrap. Compare Joint with Partners, Prior, Shift and Separate and Separate with Partners. Advance joint modeling only if it adds at least five exact contours against each comparator with no decrease in common successes. If Joint and Separate agree on at least 99% of images, the factorization is practically indistinguishable at this operating point. If neither visual rule adds five against Partners, do not extend this decoder. This is a decision on the representation of boundaries, not an end-to-end comparison.
