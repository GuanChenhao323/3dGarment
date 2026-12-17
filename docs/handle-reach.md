# Can curvature freedom rescue bounded 8B projection?

The [fixed-control audit](free-seam-bounds.md) ruled out 37 Geometry and 32 Program outputs on the paired 500-image development split even with correct declarations. These are counts of outputs, potentially from the same images. Before investing in a curve optimizer, bound how many of those exclusions survive when every Bézier control can also move.

For context, [EASE](https://arxiv.org/html/2606.29419v1) considers seam length and local curve compatibility in a surface parameterization. Here the only question is feasibility of the assigned sewing relations on autonomous 2D boundaries. Keep the original frozen evaluation and generated stitching. Supply reference declarations only for diagnosis. Retain all images, report complete cases and recheck original exclusions. Ignore conflicts between seams to favor potential repairs.

- Native moves every interior control and every unpinned vertex independently in a 10 mm L1 ball. Keep circular arcs and their incident endpoints fixed.
- Cubic first elevates all straight and quadratic edges exactly, then allows every cubic control the same 10 mm L1 travel. Every native motion is representable after elevation by convexity. Both families bound displacement at **every** curve parameter by 10 mm. Neither permits arbitrary oscillatory redrawing.

Replay the original directed obstruction per pair to 0.00001 mm. A surviving single-pair exclusion is sufficient to rule out the drawing. A disappeared exclusion does not certify simultaneous feasibility. Check isolated attainable ranges using inner witnesses, classify numerical uncertainty separately. Use the 16-image pilot and full 500, compare designs and seam types, include the number of distinct images across the two arms. Use a single numerical CPU thread, no model updates and no reserved results.

Require at least five distinct previously excluded images with all previously excluded pairs individually attainable on one output before building a joint solver for that family. Otherwise move the correction upstream to the original construction of the contours. This is a development decision based on the possible size of the rescue set, not a significance test.
