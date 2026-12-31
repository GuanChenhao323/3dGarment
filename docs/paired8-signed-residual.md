# S444. Could a different correspondence alone explain the missed verifications?

[S443](paired8-exclusive.md) found twelve discordant verifications where the losing drawing admitted a correct signed order but had no complete geometric correspondence. These also occur in the larger populations of 48 Geometry and 56 Program drawings with these properties. Do not replace any original grade. Retain the original 500 attempts. Compare Program Emitted, Geometry Procedure, and both corresponding equality projections and Program Procedure.

## A deliberately favorable diagnostic

Take the actual solver outputs and enumerate all oriented sewing correspondences, allowing renaming and cyclic shifts and ignoring free boundary subdivisions. Preserve every sewn edge, its next sewn neighbor, partner and flip, and isolated panel counts. For each connected component a single root image forces the rest of the map. Combine component alternatives by bipartite matching. Evaluate whole-design feasibility for each condition separately.

* All projected stitch lengths satisfy the reference operations at 3 mm, using the projected target-side length for ease or gathering.
* All predicted operations match the reference at its original receiver lengths, including type and donor.
* Both conditions hold on one and the same correspondence. Also report whether the drawing passes its own requests and has no original cutting failure. The last count is still optimistic, because geometric transfer, rematching and other checker conditions may fail.

Check all originally complete designs as positive controls for the implications of verification and three-condition Joint. Record cases where a signed map exists but the original geometric map is incomplete. Split these into the twelve discordances of interest and the remainder. Also check if the panel assignment alone or the induced within-panel edge assignment rules out signed coverage. For each mapped result require all stitch lengths to be recomputed from the archived endpoints. Use a small replay, then all 500, with independent toy checks for correspondence consistency.

If at least six of the twelve admit the projected residuals under a signed map, inspect the geometry of the disagreement before changing generation. Otherwise changing the assignment alone leaves most of this group unresolved even under the favorable test. Then check whether the *same* generated structures can in principle reach the correct constraints under the allowed motion, separating a bad initial drawing from a bad choice of instructions.
