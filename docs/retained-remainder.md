# S240. Which missing orders are impossible with one connected replacement?

This diagnostic follows the failure branch of [S239](connected-replacement.md). Keep all 111 development designs with unfamiliar contours, reporting the 42 new panel graphs separately. No new image predictions. We use reference access to distinguish an obstruction in the part kept from Joint first, missing information in the training donors and the finite enumeration budget.

## Characterize an admissible replacement

Mark the retained host's exposed stitch endpoints as open, keeping their flip bits. An insert contains its internal stitches plus a temporary ring for each outside anchor. A temporary ring has one edge for each connection to the insert, in cyclic order around the original anchor, with the original flip on its link. Mark the ring as auxiliary so it cannot be matched to a garment panel. Allow renaming panels and cyclic shifts, preserving successor direction. For signed order remove free edges while retaining an isolated panel as a single free vertex. For exact contour preserve every free edge.

For every legal cut of the reference, ask whether a host cut has an isomorphic marked remainder. Any successful edit must induce such a cut because its inserted panels were connected, with exactly one or two external neighbors. If none exists, even a perfect insert and unlimited retrieval cannot recover the target with this replacement. Record this condition separately from the absence of a legal cut on either side.

Then seek an insert in any of the same 32 training neighbors with the matching temporary-ring structure. For each matching pair, enumerate permitted rotations and permutations and reconstruct the output in the original stream representation. Verify a successful witness with the standard cyclic evaluator before giving credit, retaining the 40-panel, 320-action and live-reference limits. The unmodified host remains eligible. Contours with the same multigraph can differ in cyclic order, flips or free-edge locations. Report separate results for signed order and exact contour.

## Decision

For each resolution partition misses of the original host by first obstruction. Compare the 64-edit coverage with unrestricted search on the same 32 donors and with possible agreement of the retained host. If at least half the original signed misses on new graphs lack any matching remainder, change which part of the host must stay fixed. Otherwise if the unrestricted 32-neighbor search adds at least three new-graph signed hits over the 64 edits, investigate enumeration. Otherwise prioritize which blocks are available for insertion. Do not use this diagnosis to select candidates for the same images.
