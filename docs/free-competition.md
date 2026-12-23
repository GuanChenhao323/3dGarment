# S102. Can free boundary segments change which seams match?

[S101](verification-paths-results.md) found 12 incomplete drawings among the discordant verifications with the right signed order after ignoring free edges. We assess two possible explanations. Free edges compete with sewn edges in the geometric assignment. Alternatively the sewn edges themselves may disagree geometrically or their panels may be mismatched. This is a post hoc evaluation diagnostic on the same 500 development designs. Keep official scores and E1 unchanged.

## One intervention at a time

Read the raw Geometry and Program drawings, before any solver, retaining rejections and all missing correspondences. Check the original panel and edge matcher against the archived number of matched seams on every design. Hold the panel assignment, centroids, sewn curves, stitch indices, partners and flips fixed. Use 16 parameter samples per edge and the same Hungarian assignment with symmetric Chamfer distances.

- Original keeps every boundary edge.
- Generated splits every generated free edge at parameter one half and represents each half by 16 samples. Reference makes the analogous change on the target alone. Both splits each side. The continuous curves stay fixed and no changes are made to the panel matcher. These are changes to edge sampling and subdivision in the assignment, without retessellating the panels.
- Sewn removes free edges on both sides from the assignment. Use only whether an edge is sewn. No pair, direction, cyclic position or declaration is supplied to the Hungarian algorithm. It remains a diagnostic with privileged target occupancy and could conceal incorrect choices of which edges should be sewn.

Count matched seams, complete matching in the original unordered sense, and complete signed cyclic correspondence. The latter requires a bijection of panels, preserving each panel's cyclic order of sewn edges, all partners and flips. For each variant count gains, losses and designs whose matched seam count changes. Record cases with altered sewn addresses even if the number of matched seams stays fixed. Report both generators, all 500, the 111 unfamiliar signed contours, the one-sided incomplete subset, its 17 discordant losses and the 12 with matching signed order. The 17 and 12 are split across generators. Also report all originally incomplete outputs with matching signed order. First eight cases then 500. No assignment on a rejected input.

## Exact diagnostic with fixed panel assignment

Condition on a structurally compatible signed sewn order. Enumerate cyclic alignments of the sewn edges on one panel of each connected component, propagating them around that component through successor and partner edges. Reject contradictions or flip changes. Minimize the total sewn-edge cost among valid rotations, independently by component. Compare this optimum to unrestricted sewn-only matching with the same assigned panels. Record when no rotation works, when sewn-only matching already preserves the signed order, when a different tied assignment works (1e−8 tolerance) and when forcing signed correspondence increases cost. Sum differences in millimetres of assignment cost. This is not a displacement budget. The constrained assignment is never used for official scoring.

## Decision

If at least six of the 12 become signed matches with Sewn, check whether eliminating free-edge competition also changes independent post-solve verification on the original drawings. If fewer recover, prioritize the most frequent remaining obstacle among panel incompatibility, tied assignment and positive sewn-edge cost. For either outcome count how many complete decisions can change under simple subdivision. A reversal demonstrates sensitivity of the geometric evaluator. It cannot establish correct garment geometry. Before claiming a method gain, require an autonomous intervention that works with the original evaluator.
