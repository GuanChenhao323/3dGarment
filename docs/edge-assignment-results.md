# Which geometric assignments prevent complete correspondence?

On the same 500 development images, we replayed the independent initial match for every incomplete drawing with the correct panel multigraph. We [enumerated panel isomorphisms and solved the edge assignment exactly within each minimum-cost isomorphism](edge-assignment-gap.md). No enumeration reached the 20,000 limit. A second run with deterministic ordering of ties reproduced every table entry.

| Planner | Wrong multigraph | Complete | Incomplete, panel cost must increase | Incomplete, edge cost must increase at panel optimum | Incomplete, ties suffice |
|---|---:|---:|---:|---:|---:|
| Joint | 184 | 184 | 103 | 28 | 1 |
| Weight | 179 | 183 | 108 | 29 | 1 |
| Degree | 172 | 180 | 119 | 29 | 0 |
| Degree, 24 gains over Joint | 0 | 5 | 18 | 1 | 0 |
| Degree, 19 gains over Weight | 0 | 3 | 14 | 2 | 0 |

The last two rows are overlapping subsets. In the first three rows, no design with a wrong panel multigraph had full correspondence. This is an observation on these designs. A seam bijection alone does not require every isolated panel to match.

Among Degree's 148 incomplete but incidence-correct designs, 70 had the exact signed contour graph. None admits complete matching by breaking ties differently in the geometric matcher. Of those 148, 64 have both summed excesses at most 2 mm, and 56 need more than 2 mm extra panel cost. These are assignment costs, not displacements or lower bounds on a geometric edit. In particular, a positive excess does not imply a perceptually important difference. Among the 111 unseen contours the 28 incomplete, incidence-correct Degree cases split into 27 panel and one edge discrepancy. The [next geometry experiment](relative-outlines.md) trains the generator to preserve differences between similar panels. All above assignments using reference structure are diagnostic and leave the reported verification counts unchanged.

[All strata](../reports/gap_first_scores.csv). The panel column takes priority when both costs increase. In the CSV, original counts incomplete cases whose unconstrained panel matching already preserves every pair multiplicity. The above_panel and above_edge columns overlap. Run `audit_edge_assignment.py PAIRED REFS ROOT` with `--first` and then without this flag after sealing the degrees stage of [program recovery](plan-rule-outcomes.md). The current implementation writes `edge_gap_v2`. Each record keeps the winning mapping and cost decomposition locally on the research server.
