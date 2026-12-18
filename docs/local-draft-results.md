# When generated sketches help choose stitch locations

The [local guidance experiment](local-draft-guidance.md) improved graph recovery on the development cohort and lost one graph on the novel subset. We stopped the two-source method at this screen. A one-source control performed similarly and warranted a separate exploratory test.

## What matching alone can repair

We traced 500 native 8B drawings per arm. The [first table](../reports/local_draft_failures.csv) has two independent partitions. With all panels retained, 172 Program drawings had the wrong panel count and another 81 had the right count but different neighbors. For a necessary condition on complete **seam** matching, we removed isolated panels on each side. We compared active panel counts, then stitch counts, then adjacency including self-loops, then multiplicities. Correspondence is one-to-one. A complete match must carry every active node and every incident seam to its partner in this graph.

| First obstruction to a complete match | Geometry | Program |
| --- | ---: | ---: |
| Rejected | 26 | 32 |
| Different active panel counts | 159 | 179 |
| Different stitch totals | 103 | 93 |
| Different neighbors | 13 | 8 |
| Different multiplicities | 7 | 3 |
| Compatible graph, incomplete geometric match | 51 | 59 |
| Complete match | 141 | 126 |

Of the 374 incomplete Program outputs, 32 never yielded a drawing and 283 violate a necessary condition for a complete match. Only 59 pass this structural screen and remain unmatched in part. Keeping the generated graph fixed leaves most of the failures beyond the reach of coordinate updates. Passing the screen does not establish correct sewing order or geometry.

## Generate with local votes

[SewFusion](https://arxiv.org/abs/2609.23548) studies discrete topology generation and panel-level geometry. We tested a specific way to obtain topology from the image before redrawing. An 8B draft supplies positive evidence about a named panel's occupied edge positions and the ordered indices and flip flags connecting each pair. The Joint image planner can agree with some of the votes while keeping other decisions. All selected sewn positions must have exactly one partner. A given complete topology need never have appeared on either draft. The panel names and allowable local choices still come from training.

| Source of votes | Changed plans | Correct panel graph | Signed sewing order | Signed contour | Graph on 42 novel | Contour on 111 unseen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint alone | 0 | 316 | 301 | 177 | 6 | 6 |
| Local agreement | 71 | 329 | 313 | 192 | 5 | 7 |
| Counts from both | 10 | 319 | 305 | 179 | 6 | 6 |
| Program alone | 98 | 330 | 315 | 195 | 6 | 7 |
| Both from next image | 9 | 315 | 301 | 177 | 5 | 6 |

Local agreement recovered 14 graphs and lost one, a paired increase of 2.6 percentage points (95% interval 1.2 to 4.2 by design, 1.12 to 4.27 by target contour group). Of the gains, four corrected a panel count error, nine changed a wrong neighborhood and one corrected both types of multiplicities. Signed contour gains and losses were 18 and three. A correct contour here means a cyclic match preserving partners, orientation and free edges. Coordinate accuracy and physical performance are separate questions.

Of 7,710 joint votes, 293 had no corresponding local alternative. The original optimum met 5,610. Local met 5,961. Counting named choices including absence, it repaired 92 panel masks and 184 bundles, and broke 42 masks and 86 bundles. On the 42 novel graphs it repaired three masks and broke eight. The corresponding bundle counts were 17 and ten. The conditioned model can improve some choices on a garment while losing a necessary panel.

A retrospective [audit of the source drawings](../reports/local_draft_sources.csv) found that neither native draft had the correct graph on 11 of the 14 Local gains and 14 of the 17 Program-only gains. A selector restricted to whole drafts and the old Joint plan would miss these cases. None of the new graph hits were among the 42 training-novel graphs. The results support local combination for familiar graphs. They cannot establish extrapolation to new graphs.

The [decision](../reports/local_draft_gate.csv) fails the novel-graph requirement. Counts and the wrong-image control show smaller overall gains or none. Program alone gained 17 graphs and lost three. We registered [an exploratory follow-up](single-draft-projection.md) for this control after observing these outcomes. Additional decoding cost and shared model errors preclude claims about equal-compute gains here.

[All strata](../reports/local_draft_scores.csv) · [Paired differences](../reports/local_draft_pairs.csv)

## Replay

Use the private paths in [redraw replay](redraw-replay.md) and the sealed development archives. With CPU inference and a single numerical thread, run each command with `--first` then without it. Rerun the last two with `--published` to compare all stored scores with the public tables. Receipts are in the [daily log](../reports/daily/2026-12-18.md).

```bash
nice -n19 "$py" -B scripts/local_draft_guidance.py "${d[@]}" "$star" "$val" "$paired"
nice -n19 "$py" -B scripts/grade_local_draft_guidance.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/audit_local_sources.py "$star"
```
