# Can a second generator identify the right connection graph?

The [diverse search](bundle-graph-search.md) covers 291 panel graphs in four proposals, including 11 of 34 absent from the training inventory. None of the first ranking methods provides a reliable improvement over the first plan. The next decision is whether an additional generator can supply usable image evidence for selecting an entire plan.

## Protocol set before reading selection outcomes

The small model contributes the same two pools of four feasible plans. The [8B Geometry and Program adapters](paired8-results.md) independently generated patterns for the same ordered development images. Use their decoded cyclic contours and stitch pointers only. Neither generated labels nor reference patterns enter selection. Treat failed drawings and unsupported boundaries as abstentions. The two adapters share a base model, so their errors may be correlated. Each costs another full generation. The caches eliminate the cost of repeating these runs here.

For each candidate and each adapter, record the deepest anonymous structural match. The levels in order are equal panel and stitch counts, isomorphic panel multigraph, cyclic order of sewn ports, correct orientation, free runs, and all subdivisions. Ignore panel names and cyclic start indices. Require at least multigraph agreement. Resolve ties in proposal order and keep the original top plan when there is no qualifying match.

* **Primary** uses the diverse pool and maximizes the shallower of the two match levels. Both adapters must agree with the candidate at least on connectivity.
* Repeat with Geometry alone, Program alone and the deeper match of either. Compare to a control requiring just the two counts from both adapters. As a negative control use both drawings for the next image in development order, wrapping rank 500 to rank 113. Repeat all selectors on ordinary proposals.

Report gained and lost incidence and exact topology against the first proposal, for all 388 images, the 76 unseen structures and the 34 new connection graphs. Use the same Program drawing and verification protocol for the selected plans. Decisions must be frozen before reading any matching scores. The first eight images exercise the interface. Unless the primary improves connection recovery while preserving exact matches and verification, retain the original planner. Only a consistent improvement would warrant computing the full fidelity, T2 and execution comparison for this more expensive ensemble. None of this changes the reserved E1.

## Relation to prior work

[SewFusion](https://arxiv.org/abs/2609.23548) separates discrete topology generation from panel geometry and studies training with imperfect topology context. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) infers panel connectivity and fine seam matches from supplied panel geometry. Here both the candidate plans and the comparison drafts come from the image. Our test separates agreement on connectivity from agreement on boundary subdivisions. Even exact agreement on those structures leaves the required amount of ease or gathering untested.
