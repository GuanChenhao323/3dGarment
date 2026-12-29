# S289–290. How much can a better match explain?

[Unrestricted comparison](tuple-reach.md) · [Signed comparison](tuple-signed.md) · [Assignment counts](../reports/tuple_reach.csv) · [Minimum edits](../reports/tuple_signed.csv) · [Replay](tuple-replay.md)

Of 42 unfamiliar panel multigraphs, **30 have the wrong number of stitches in all four generated plans**. One more has a matching count but no matching multigraph. An improved assignment algorithm alone cannot recover any of these 31. For seven others, at least one plan has the correct graph, but the panel assignment chosen from outlines always breaks some required connection. Four have at least one fully matched drawing. None passes the autonomous joint criterion.

These are the same [four models](incident-training-results.md) and [500 generated designs](incident-drawings-results.md) as before. This study reuses their predictions. It allows the evaluator to choose a different entire plan per design and question. No result from this selection is a score for a deployable method. The 42 are a subset of the 111 unfamiliar contours from the same procedural family.

## Where initial geometric matching breaks

| Four-plan union | Wrong stitch count | Incompatible graph | Panel assignment | Edge assignment | Complete |
|---|---:|---:|---:|---:|---:|
| All 500 | 118 | 11 | 144 | 20 | 207 |
| Unseen contours, 111 | 58 | 4 | 33 | 2 | 14 |
| Unseen graphs, 42 | 30 | 1 | 7 | 0 | 4 |

The five columns are mutually exclusive. The first failure is recorded after taking the furthest stage reached by a single plan. For a graph-compatible drawing with an incomplete stitch assignment, replay the centroid-aligned Chamfer panel match and check the multiset of resulting panel pairs, including loops. If that multiset is correct, the remaining loss concerns which edges were paired. A panel failure can arise from poor geometry or symmetry. This procedure does not identify which.

## What survives a different correspondence?

| Model, all 500 | Participating graph | Type and donor | Full command | Full with execution | Lookup command | Original joint |
|---|---:|---:|---:|---:|---:|---:|
| Height | 331 | 205 | 121 | 93 | 112 | 78 |
| Repeat | 334 | 204 | 117 | 94 | 110 | 80 |
| Address | 332 | 204 | 119 | 90 | 111 | 77 |
| Incident | 338 | 208 | 121 | 96 | 113 | 80 |
| Union | 371 | 250 | 129 | 104 | 115 | 85 |

For each question search over bijections of participating panels and stitches, including endpoint orientation. A single witness must satisfy every seam. The relaxed test ignores flip, cyclic order, unstitched panels and geometric agreement. For Address one extra design matches after ignoring isolated panels. Full commands use the independent 3 mm receiver test. Execution additionally requires self compliance and reference lengths on that same map. It does not test cutting or geometric reassignment. Height reproduces the [earlier audit](../reports/height_map_opportunities.csv) at all three support levels.

On the 42 unfamiliar multigraphs the relaxed union is 11 for the graph, two for roles and one for the full program. Only Address retains a full program with executed lengths on one map. Its initial geometric assignment is incomplete. The lookup has no complete program. This leaves little scope for a correspondence change alone.

## Signed order and limited movement

Constrain the map to preserve the next stitched edge of each panel, its partner and flip. Unsewn gaps may differ. For each pair of components, a root image determines the entire map. Minimize violations over root images and solve a linear assignment over components. Repeat for each criterion. The minimum number of edits is exact for these discrete tests. It is not a prediction of repair success.

| Union | Signed order | All types | With donor | With amount | Lookup with amount | No interval obstruction at 10 mm | Both command and interval on one map |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | 360 | 253 | 242 | 127 | 113 | 187 | 113 |
| Unseen contours, 111 | 43 | 14 | 13 | 6 | 2 | 6 | 4 |
| Unseen graphs, 42 | 9 | 2 | 2 | 1 | 0 | 1 | 1 |

The nine signed matches contain 423 stitches. At least 37 commands require a type change, at least 40 fail when direction matters, and at least 117 fail the full test. With lookup the minimum is 137. These minima can come from different maps or plans. Their differences cannot be attributed to specific stitches.

For a second question, give every correspondence its intended declarations, independent of what the planner emitted. Under the existing projection, each sewn edge can translate and scale. Its diagonal span bounds its change in length under a cap on L1 displacement. Relax shared vertices, closure and cutting, and minimize the seam residual over the two edge intervals. If even that residual exceeds 3 mm with a numerical guard of 0.000001 mm, the solver cannot satisfy the seam on that correspondence. Passing this necessary test gives no guarantee of feasibility.

At 10 mm at least 73 of the 423 seams remain incompatible. The minimum falls to 29 at 20 mm and seven at 40 mm. Respectively one, one and five designs escape exclusion. No enlarged motion was executed. At 10 mm the minimum number of sites needing either a command change or relief from the geometric obstruction is 132. The [next experiment](tuple-allocation.md) moves length allocation before the drawing is fixed.
