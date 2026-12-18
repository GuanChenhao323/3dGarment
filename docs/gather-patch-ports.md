# Can unaffected contours survive a two-panel replacement?

A [signed-order witness](gather-panel-radius.md) can drop arbitrary free edges at surrounding panels. We found witnesses for 56 of 220 incidence failures of both 8B generators, just above the 55 required to consider a panel change. Before building an edit predictor, distinguish changing connections at the boundary of the patch from resegmenting or redrawing the remainder. This is a follow-up using reference-only diagnostics on the same 500 validation images.

Keep the same incident-graph failure sets, up to two deleted panels per side and at least half of the larger stitch inventory retained on the remainder. Search all admissible deletion sets again, since the signed witness maximizing the number of retained stitches need not preserve the remaining contours. Require cyclic isomorphism of the remainder including the partners and flips of retained stitches. Test four conditions.

* **Runs.** Treat ports exposed by removing a neighbor as free. Collapse consecutive free edges to a single position.
* **Fixed.** Treat exposed ports as free, but preserve every remaining edge position. This allows a previously free edge to become a new contact with the patch, or the reverse.
* **Marked runs.** Distinguish exposed ports from free edges and collapse only runs of genuinely free edges.
* **Marked fixed.** Keep every position, distinguishing every exposed port. This requires the original contact positions to remain occupied. The partner inside the patch and the flip of that crossing stitch can change.

For marking, give every exposed position a separate one-edge stub with a fixed binary direction. Original retained panels must have at least three edges. In collapsed mode a retained panel with one marked contact and no other stitches still has at least one free run. A retained panel with a single free run and no contact has no stitch. In this way a marked stub cannot be exchanged with any real panel. Do not count the artificial links towards retained stitches.

Count witnesses per design, never pooling successes from incompatible deletions. Record all 220 and also the 135 where the independent Joint image planner failed incidence. If Fixed retains at least half of the 56 opportunities, prioritize a predictor that can reassign exposed contacts without changing the remaining edge counts. If it fails, examine whether Runs retains at least half. If neither does, prefer a new topology prediction over a strictly local replacement. The same checks on Joint separately estimate whether that architecture offers better support. No geometry, material behavior or prediction accuracy follows from the witness.
