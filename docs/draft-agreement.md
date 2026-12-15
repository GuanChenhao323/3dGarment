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

## Connection and boundary results

| Candidate pool and selector | Changed | Correct connections | Exact boundaries | Exact gains / losses |
| --- | ---: | ---: | ---: | ---: |
| First plan | 0 | 242 | 134 | — |
| Diverse, both drafts | 10 | 241 | 136 | 4 / 2 |
| Diverse, counts only | 17 | 243 | 134 | — |
| Ordinary, both drafts | 19 | 245 | 146 | 13 / 1 |
| Ordinary, counts only | 7 | 245 | 136 | — |

Among 388 designs, the primary method gained four panel graphs and lost five. The ordinary pool yielded a secondary improvement in exact boundary matches of 3.09 percentage points (95% paired bootstrap interval +1.29 to +4.90). It gained eleven exact matches and lost one against its count control. Geometry alone, Program alone and the deeper of the two also each reached 146 exact boundaries in this pool. The same totals need not imply the same successful designs. The wrong-image control never changed a selection.

All 13 gains and the one loss under ordinary dual agreement came from the 312 designs with familiar cyclic structures. Neither pool under dual agreement improved exact recovery on the 76 unseen structures or the 34 unfamiliar panel graphs. We retain the original planner. [Scores](../reports/draft_selection_scores.csv) · [Paired changes](../reports/draft_selection_pairs.csv)

The selector verifies both prediction batches against the frozen 8B development receipts and compares the validation source digest across training recipes. It consumes no target text. The scorer joins the saved indices to the independently graded graph records.

```bash
python scripts/select_by_draft.py "$validation" "$paired" "$search" --first
python scripts/select_by_draft.py "$validation" "$paired" "$search"
python scripts/score_draft_selection.py "$search" --first
python scripts/score_draft_selection.py "$search"
```

The scorer uses the complete sealed selection file even for the eight-image check. Finish selection on both sizes before starting scoring.

## Do these choices survive drawing?

The diverse dual selector gained three complete correspondences and lost two. The same 49 designs verified and the same 44 met the joint endpoint as under the original planner. On ordinary plans the secondary selector gained four complete correspondences and lost one, gained three verified designs and lost none (49 to 52, exact paired p = .25), and gained two joint successes without a loss (44 to 46). The interval for the verification difference includes zero. Geometry alone reached the same aggregate counts. Both selectors retained zero complete drawings on unseen panel graphs. The small and uncertain gains do not justify two new generation calls.

[Whole-design outcomes](../reports/draft_selection_draw_scores.csv) · [Paired changes](../reports/draft_selection_draw_pairs.csv)

After the baseline drawing archive and the selection scores are sealed, repeat `score_draft_selection.py` with `--first --down` and finally with `--down` to replay the selected outcomes.
