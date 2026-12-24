# When different panel assignments have nearly indistinguishable outlines

Of 57 reference-panel disagreements with nearly identical vertex supports, **49 across 19 garments** had negligible distance to the other flattened outline. Only five pairs differed by more than 1 mm in support after including curve interiors. A loss that simply includes more points cannot reliably give these panels distinct identities.

[Protocol](support-collision.md) · [Counts](../reports/support_collision.csv) · [How the pairs were selected](support-coverage-results.md)

| Reference disagreement | Pairs | Designs | Curve support >1 mm | Segment mean >1 mm | Small positive mean | Negligible mean | Negligible with Chamfer >0.1 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vertex support below 0.001 mm | 57 | 25 | 5 | 4 | 4 | 49 | 29 |
| Other links | 112 | 47 | 99 | 98 | 14 | 0 | 0 |

Columns after Designs count pairs. A garment can contribute to both groups. The groups come from 58 image drafts where the unconstrained initial geometric assignment had a cost advantage over any assignment preserving panel connectivity. Each link compares two **reference** panels associated with one generated panel by two different assignments.

The segment mean queries the opposite centroid-aligned polyline in both directions. Negligible means at most 1e-6 mm on this sampled check. Small positive means above that through 1 mm. For 29 of those 49 pairs across 16 designs, the original 2 mm point sampler still gives more than 0.1 mm of symmetric point-to-point Chamfer distance. Equal outlines can be sampled from different starting points. Finite probing cannot prove exact curve equality.

**Decision.** Avoid supervising artificial separation for effectively identical shapes. Test the stability of the initial assignment under shifts of the reference sampling grid with geometry, reference labels and prediction held fixed. These data cannot establish that any particular whole-garment failure was caused by sampling. The original evaluator and primary endpoints stay fixed.

From b2dca148 use `python -B experiments/structure/support_collision.py ROOT PAIRED REFS` with checkout and scripts on PYTHONPATH. Run the eight-row pilot first, then add `--full` for all 500 and `--published` for the completed archive. Full receipt `4ae2cf41921fea5ed0ff80e4735346655a4c30579736184a45ccbdebb2f29209`.
