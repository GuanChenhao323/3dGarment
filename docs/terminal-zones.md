# S308. Can an end-of-substep correction keep the cloth clear while sewing it?

The [online integration correction](edge-prefix-results.md) did not reach its decision threshold. Its first persistent crossings all appeared after the correction. We therefore test a different intervention at the final position update, immediately before computing velocity, at **every** substep. The production solver remains unchanged.

## Inputs and controls

Use the same six initially clear source patterns out of seven from the [four-condition controls](assembly-forces-results.md). Use the procedural body, 25 mm mesh spacing, cotton configuration and 40 gravity-free frames with ten substeps each. Run one pattern before all six. Replay all baseline frame coordinates in archived precision. Require identical initial coordinates and identical solver positions through the first intervention. Preserve node equivalences, contact exclusions, temporal discretization and force schedule. Use no reference labels to select vertices.

* Original runs the unmodified Warp CPU solver.
* Restore resets the vertices of both faces of every nonlocal intersection to their individual positions at substep start. Recheck the whole mesh and expand the reset set if necessary.
* Rigid merges overlapping pairs of faces by shared physical vertices. Fit the orientation-preserving rigid motion from the substep start to the original proposed positions in each connected set by mass-weighted least squares. Apply it to that set. Recheck, merge and refit against the original proposal. Restore a set if it has a fixed vertex or a conflict confined to the same set persists.

Use the exact original vertex precision for all rechecks. After eight local updates, fall back to the entire clear start of that substep if necessary. Treat such a fallback as failure of the local method. Count proposed collisions, modified steps, affected vertices and fallbacks. Each accepted position drives the normal velocity update. There is no access to future states. This experiment borrows the rigid impact zone idea from [Bridson, Fedkiw and Anderson](https://www.uni-weimar.de/~caw/papers/p594-bridson.pdf). Here we fit positions and check intersection at discrete endpoints. This does not detect passage through cloth between samples or conserve momentum exactly.

## Decision

Check nonlocal intersecting triangle pairs with the original CGAL test, excluding any pair sharing a virtually stitched node. Compare clear substep endpoints, affected frames and intersections remaining at frame 39. A zero intersection count alone is insufficient because resetting an entire substep would achieve it. For each design require all 400 checked endpoints clear, no whole-step fallback, at most 0.1 mm additional mean seam gap at frame 39, no more than 0.01 additional absolute edge strain at the 95th percentile, and no more than 1 mm extra maximum vertex penetration into the procedural body. Measure absolute strain relative to flat rest edges. Record peak seam separation as well as mean gap. Compare with that design's original frame 39 even if already intersecting. Retain all six in the denominator.

Require at least four qualifying designs and no whole-step fallback in any design before testing generated drawings. If both pass choose more qualifying designs, breaking ties by lower total mean seam gap, then Restore. If neither passes, identify the limiting checks before considering further solver changes. A successful source trial would motivate testing paired generated patterns and would not establish an advantage of either instruction source or successful drape.
