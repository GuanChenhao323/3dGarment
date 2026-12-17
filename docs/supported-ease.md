# Allocating only supported ease during construction

On the same Free matches, [using the entire predicted interval](construction-anchor.md) introduced 60 length violations, all on wrongly specified seams. Yet the [realized excess check](construction-excess.md) found a smaller deviation from the reference length differences. A predicted permission and a decision to consume that permission have different consequences. Test whether assigning excess according to local uncertainty retains the useful part.

## One frozen rule per seam

Reuse the original 500 Joint plans and the first Typed fit from 10,000 training images. The final solver always receives the exact original Typed program. Vary only the pair of initial length targets for predicted ease. Preserve gathers and equalities, curve controls and the same closure passes. Let E be the equalized target from NoEase, and F the original Early target. Interpolate E + t(F − E) for t in [0,1]. E has identical positive lengths. For an alternative that allows ease on the predicted side with upper ratio 1+c, the maximum fraction follows by solving D(t) ≤ (1+c)R(t). Count every alternative of a different kind or direction as zero support for positive t. Keep the original equality target when F equals E.

Supported uses the largest t supported by at least 90% of mass. This is a model decision, without a calibration guarantee. Use the softmax of first-fit Typed scores over complete operation vectors for the selected bundle. For each vector distribute its mass equally across its actual training rows and use their declared upper limits, without assuming that every row consumed the permitted amount. Use exactly the original log decoding and directional conventions. Check row frequencies, medians and all selected predictions before drawing. No reference declarations, development matches or success flags enter selection.

## Controls and decisions

* Role uses the same 90% cutoff for kind and direction, treating every same-side ease amount as sufficient.
* Frequency replaces image probabilities by the observed training proportions on the same selected bundle.
* Uniform uses the same total targeted excess as Supported on each design. It applies one common t to every predicted ease instead of choosing which seams to protect. Check the total after floating-point conversion. Equality and gathers are never reallocated.
* Early and NoEase are the two sealed endpoints. Reuse exact matches only within an image. Verify both predictions and the original Free geometry.

Seal the 16 pilot ranks, then replay them as part of the full 500 before any reference evaluation. First use the original Free correspondences. Across all 500 compare per-design totals of absolute signed excess error, individual-edge error and violations above 3 mm at the independent requests. Preserve unmatched counts. Count new errors and repairs and whole length passes at complete matches. Use the same 10,000 paired design and signed-contour group draws as the [excess study](construction-excess.md), seed 1212.

Require both upper interval limits below zero for final violation count versus Early and excess error versus NoEase, and no increase in mean individual-edge error versus NoEase, to support the compromise. To attribute an advantage to **where** the extra material goes, additionally require fewer final violations than Uniform with no higher excess error or lower whole length pass count. Compare Role and Frequency to locate the source of gains. If the compromise passes, continue to independent matching and cutting checks. Otherwise keep the original baselines. These are exploratory decisions on development data. The [independent timing study](typed-construction.md) continues unchanged.
