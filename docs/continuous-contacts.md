# Does a wrong stitch count mostly reflect segmentation?

[The fixed-partner bound](local-shape-prior-results.md#how-much-can-another-coordinate-decoder-recover) found 76 stitch-count errors on the 111 unseen contours under Typed 1212. [Earlier count conditioning](stitch-total-results.md) showed that having the right total did not guarantee a correct drawing. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) and [Towards automatic digital garment assembly](https://arxiv.org/abs/2610.20651) consider richer correspondences given supplied panels. Our model must generate the panels too. This diagnostic asks what a prediction of maximal continuous contacts could recover before a model chooses their internal subdivisions.

## Frozen comparison

Use the same generated Typed Sum plans from 1212, 1214 and 1215. The first is primary. Retain all 500 inputs and the nested 111 and 42 cohorts per fit. Reproduce the counts and ordered matches on the original plans. Inspect differences in total panels, self joins and distinct external panel pairs. No new test examples or changes to the official score.

Treat each self stitch as separate. For external stitches require the same panels and orientation bit. Two pairs continue only if their edges are immediate cyclic neighbours on both panels in sewing direction. On the second side, flipped edges traverse the cyclic boundary in reverse. A free edge between sewn edges interrupts the chain. A full closed contact is a single chain. Test three levels of grouping.

- Structural allows all such continuations. Ignore operation labels.
- Directed requires the same operation type and donor panel.
- Numerical also requires identical parameters within a chain. This preserves the local operation but makes no claim that individual 3 mm inequalities are equivalent to one group inequality.

Compare the resulting counts and signed cyclic order of sewn groups, allowing panel renaming and cyclic shifts with no reversal. Also report a stricter order retaining all free slots. For directed and numerical grouping compare operation and donor under one simultaneous assignment. Keep constituent counts separately. Never supply reference groups to a generator.

If structural grouping reconciles at least half the stitch-count misses on the 111 in fit 1212 and preserves the complete signed sewn order on at least half the reconciled cases, prioritize generating chains before subdivision. Otherwise prioritize true changes in panel sets or contacts. To motivate an instruction-level chain decoder require at least half of those structurally reconciled order hits to remain directionally correct under directed grouping. Use the other fits to check stability. The threshold chooses an experiment, not a new outcome metric.
