# S45. Which failures could more freedom of motion address?

Apply only to the 179 complete assignments of S44. Use the same raw drawings and the exact transferred requests, including the 117 designs inside the linear screen as controls. Use no new optimization budget. This is a reference-only diagnosis.

For each stitch check whether the permitted length intervals can even overlap at a directed residual of 3 mm. Relax shared vertices, closure, cut validity and rematching. Use the S44 direction-preserving per-edge interval, then an interval allowing both endpoints and all Bézier controls to move independently by 10 mm L1. A line has exact length extrema on these diamonds. A Bézier length is the positive quadrature sum of norms of linear functions of its control points. Its maximum is attained at a product of corners. Bound its minimum below by the original tangent plane minimized on the diamonds and the chord lower bound. For arcs use only the chord lower bound, with no finite upper bound. This relaxation keeps edge families and counts. It does not cover changes of representation or added controls.

Partition the 62 S44 residual failures in order.

1. At least one isolated seam fails even with independent controls.
2. A seam fails with independent direction-preserving motions, but none fails the freer screen.
3. Every seam passes both isolated screens. Test each declaration alone with all panel closure constraints kept. Keep all stitched edges in the original direction-preserving family. Separate single-request obstructions from conflicts that need multiple requests.

Check that neither isolated test rejects any S44 feasible drawing. Count distinct designs and stitches, separate equal, ease and gather relations, and compare the 40 amount and 47 role cases. Passing these necessary tests never proves an achievable projection. If the first category includes at least half the 62 cases, prioritize changes to raw generation over relaxing the local solver. Otherwise choose the largest remaining category to direct the next test. Keep the same first 16 and then all 500 record links. Publish aggregate counts only.
