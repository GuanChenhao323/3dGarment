# S400. Minimum changes in which boundary edges are sewn

The [earlier capacity bound](boundary-capacity-results.md) considered a pool of slot proposals and did not cover the paired 8B generators. [S399](degree-forest-results.md) left open whether a better choice of partner or order alone could rescue the original predictions. Freeze the two autonomous 8B drafts and the more recent Joint planner on the same 500 development images. No selection across generators. Use raw initial structure even when discussing a projected T2 outcome. Treat rejected generations as unreachable.

## Two exact diagnostic costs

Keep every predicted panel, edge and cyclic successor. Each change of an edge's status between sewn and free costs one. Partner selection and flip changes are free. Allow a bijection of panels. Compute two minimum costs with reference information.

* Signed sewn order drops the free positions but retains isolated panels, flips and cyclic order of all sewn edges. A panel with c edges and s occupied positions can host a target with d occupied positions at cost |s − d| when c ≥ d. Otherwise the mapping is forbidden. Keep the maximum possible number of previously occupied positions, then copy the reference order to the chosen positions. This realizes every required partner and flip, including loops. Minimizing the sum over bijections attains the lower bound.
* Exact discrete contour retains free positions. Require equal edge counts on mapped panels. Use the minimum circular Hamming distance of their occupancy masks over all cyclic shifts without reversal. Minimize the sum over bijections. Rotate the complete target stitch addresses through the selected alignments. Any exact isomorphism induces such an alignment, so the construction attains the minimum.

Check small cases by exhaustive enumeration, check the lower bound from stitch count, parity, and confirm every finite witness with an independent canonicalizer. For signed order also check feasibility against sorted capacities. No shape, command, length, legal vocabulary or physical feasibility claim follows. The same number of changes can have very different effects on the design.

## Comparisons and decision

Replay eight designs twice before the full pass. Keep all 500, the 111 unseen contours, 42 unseen multigraphs and 14 unseen external graphs. Count rejects, panel-count errors, insufficient capacity, other contour-size obstructions and exact cost bins 0, 2, 4 and above 4. Within cost zero distinguish already correct from cases requiring new partners or flips. Compare initial graph, signed and exact hits to frozen grades. Also partition the original development T2 contrast (Program emitted versus Geometry raw) into both pass, gained, lost, neither and retain the Geometry procedure control. Report complete initial matching separately. Only the paired 8B comparison shares a backbone. No E1 access.

If either 8B arm can recover at least three additional signed orders on the 42 at zero status changes, investigate rewiring. Otherwise if either can recover at least three there with at most four changes, inspect which edges would need changing and whether local evidence can select them. Otherwise measure the necessary boundary resizing or panel changes. These thresholds qualify a diagnostic, never a drawing or deployment decision.
