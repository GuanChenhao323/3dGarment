# Preserve differences between similar panels

The [independent assignment audit](edge-assignment-gap.md) found that the first failure for 18 of 19 newly recovered Degree graphs with incomplete matching is at panel level. We test whether learning differences between panels improves correspondence at generation time. The original matcher stays fixed.

## Intervention

Use the original [Free vector head](panel-vectors.md) and its four losses. For auxiliary supervision, project all boundary **vertices** onto 16 equally spaced unit directions, subtract the centre of the axis-aligned bounding box and take the furthest projection on each direction. This translation-invariant signature approximates the convex hull and ignores interior concavities and curved extrema. Keep all original curve and coordinate terms.

During training each panel chooses the nearest distinct signature within its own training garment by mean absolute difference, breaking ties in stream order. Ignore numerically equal signatures within 0.001 mm and panels without a candidate. Keep both directions if two panels choose each other. The resulting pairs and their targets are never used at inference. Train two controls with the same pairs, average scale and weights.

* Individual penalizes each of the two panel signature errors separately and averages the two losses.
* Relative penalizes the difference between the predicted and reference pairwise signature differences. A common additive error cancels.

Use the smooth L1 loss with beta 0.1 on signatures divided by 120 mm. Add it at weight 0.25 to the original Free loss. Keep initialization, clipping, AdamW, seed 1212, 18 epochs, 10,000 training examples and batch order unchanged. Check exact replay of the archived Free training on 128 inputs and two epochs. Use the archived Free baseline on the full cohort.

## Decision

Use Joint image plans on the same 500 development images. They had the most complete assignments in the previous three-fit comparison. Hold predicted seam partners, Separate requests and controls for curves and placement fixed. Check the baseline against archived initial drawings. Compare Relative with Individual and Free under the existing independent initial assignment. Count all failures, panel IoU, stitch F1, complete matching and cutting failures. Include the 111 unseen signed contours. This reused split is exploratory.

Advance to independent post-projection verification if Relative increases complete matching over both comparators without reducing mean panel IoU, mean stitch F1 or the number of complete cut-safe drawings relative to Free. Otherwise retain Free. Interpreting a tie differently, choosing reference-compatible panel names or changing correspondence at scoring time cannot qualify.
