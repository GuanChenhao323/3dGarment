# S282. Continuous cut correction with protected sewn lengths

The S281 finite chain changes could not clear any of the 25 autonomous failures within budget. Even without the cap the available chains supplied clean alternatives on all defective panels in only four designs. Test whether jointly moving vertices and Bézier handles makes more of the configurations reachable. Work directly on the original solved Coupled drawings, before any chain flip.

## Two nested feasible sets

Start each failing panel at the saved solution. Preserve the curve families, connectivity, orientation of addresses and program. Hold circular arcs and both their endpoints fixed. Minimize the squared Euclidean movement of the other vertices and Bézier handles from the solved panel. Limit each control and vertex to the original 10 mm L1 ball around its raw coordinate. Never accept an arc change on a modified panel. Use the same edge length function and its analytic derivative throughout.

1. Fixed requires equalities to all solved lengths.
2. Sewn retains every Fixed success. On the failures solve again from the same point with equalities only for stitched edges, leaving exterior edges adjustable. This is an incremental test of the added freedom. Report exterior length changes.

For an acute failure open a wedge of at least 22 degrees between the two tangent handles about their current bisector. For crossing edges select a separating direction from 72 equally spaced directions by maximizing the current minimum projected gap. Separate disjoint control polygons by 0.2 mm. For adjacent edges require nonshared controls on opposite sides of a line through their common vertex. Use a monotone chord projection for a self-crossing single curve. These conservative linear constraints generate candidates. They do not replace T1. Failure of this search cannot establish geometric impossibility.

Use sequential least squares programming with at most 80 iterations per solve. Add constraints on newly discovered failed checks for at most three rounds. Skip unsupported defects and retain the original panel on any unsuccessful attempt. Require T1 on the whole changed panel, positive nondegenerate edges, the 10 mm control hull check and maximum protected length drift at most 0.000001 mm. Do not consult references or change commands to choose a candidate. Score all designs with independent initial correspondence and final rematching. Recheck exact membership of failed directed requests at the 3 mm threshold.

## Paired decision

Use the first eight original development ranks for the pilot then the S281 cohort of 42 unfamiliar graphs, both autonomous and supplied commands with true layout. Report failed panels and whole designs separately and compare both variants to the original solutions. For a broader 500-image autonomous trial require at least three fewer failed autonomous designs, no losses of T2, verified or joint passes in either condition, no new failures and at most .002 loss in mean IoU and stitch F1 per condition. If both qualify take the variant with fewer autonomous failures, breaking ties in favor of Fixed. A new geometry intervention must improve on the same fully autonomous baseline, and this trial cannot by itself establish the original generation hypothesis.
