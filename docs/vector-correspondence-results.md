# Correct sewing order can still lose a seam during geometric matching

[Protocol](vector-correspondence.md) · [Stage totals](../reports/vector_correspondence.csv) · [Joint distribution of first failures](../reports/vector_first_loss.csv) · [Implementation](../experiments/structure/audit_vector_correspondence.py)

On 500 development images, 184 Vector drawings matched every reference stitch using the geometric assignment. We replayed every original match and checked the discrete panel multigraph, cyclic port order, orientation, free intervals and subdivision independently. The latter tests permit renaming panels and rotating cycle starts. An exact match concerns discrete structure alone. The geometry test assigns panels and edges by shape and compares unordered pairs, ignoring the flip bit.

| Target set | Inputs | Both counts | Panel graph | Signed sewn order | Same free runs | Exact structure | Geometric match | Verified | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 500 | 325 | 316 | 301 | 298 | 177 | 184 | 115 | 91 |
| Unseen signed contour | 111 | 41 | 37 | 29 | 28 | 6 | 10 | 7 | 7 |
| Unseen panel multigraph | 42 | 8 | 6 | 4 | 4 | 4 | 0 | 0 | 0 |
| Earlier unseen multigraph subset | 34 | 5 | 3 | 2 | 2 | 2 | 0 | 0 | 0 |
| Verified by a direct generator alone | 16 | 13 | 13 | 13 | 13 | 3 | 3 | 0 | 0 |

The last row takes the union of [Program-only and Geometry-only successes](generator-fallback-results.md) against Vector, reporting Vector's own stages. Of 13 initial mismatches, ten preserved the signed sewing order and free runs. All ten lost coverage in edge assignment. Nine differed in free-edge subdivision and one matched even the full discrete contour. The three earlier failures had both counts wrong. Two had too few panels and one changed the stitch count under the geometric assignment. This motivates testing free intervals as one curve. Subdivision differences alone cannot establish the cause.

Across all 500, 124 of 301 drawings with the correct signed order failed complete geometric matching. This includes 59 with exact discrete contours. All four exact structures in the set of 42 new graphs failed geometric matching. Two lost edge coverage, one lacked panel assignment capacity under the geometric match and one changed occupancy. On this subset the larger initial loss is already at counts, with 34 of 42 missing at least one total.

In the reverse direction, 115 original verifications include four that fail signed sewing order even under arbitrary panel renaming. All four also pass the original Joint test. A pass under the original rule checker does not imply correct orientation. We [check the actual maps](vector-intervals.md) separately. No earlier endpoint is changed.

Run `experiments/structure/audit_vector_correspondence.py ROOT PAIRED REFS` with the [S116 paths](generator-fallback-results.md) and the sealed graph reserve grades. Append `--published` for replay. Each private record includes the position, authenticated source, two classifications and score flags. In the cross table, first_loss names the first failed structural test, so exact there means matching free runs but losing subdivision. The totals table instead counts passes.
