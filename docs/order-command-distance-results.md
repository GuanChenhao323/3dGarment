# Identical errors limit selection between the two readers

[Protocol](order-command-distance.md) · [Minimum costs](../reports/ordercost_counts.csv) · [Error types](../reports/ordererrors_types.csv) · [Decision](../reports/ordercost_gate.csv)

For each image we pooled the four Original and four Degree proposals, which share their first item. A target-assisted search selected a proposal and a common correspondence of the signed, cyclically ordered stitches. It could choose either the named boundary address lookup or the sewn-edge ordinal lookup at each stitch. The selected instruction includes its own type, side and value. This diagnostic grants access to the target throughout and says nothing about the quality of automatic ranking or of a single sampled drawing.

| Support | Signed order present | No signed order | All instructions using one reader per design | All instructions switching per seam |
|---|---:|---:|---:|---:|
| All 500 | 356 | 144 | 117 | 118 |
| Unfamiliar contours, 111 | 41 | 70 | 3 | 3 |
| Novel graphs, 42 | 9 | 33 | 0 | 0 |

On the nine structurally matched novel designs, even the per-seam switch needs at least 97 type changes across 457 stitches. Each garment needs between four and 20. Counting wrong donors too requires at least 99 changes. Requiring the number to pass the receiver test increases the minimum to 149. Each criterion selects its own witness. Subtracting these counts does not identify disjoint sets of wrong stitches.

## Which instructions are missing?

For each design fix the recorded witness minimizing type errors with switching allowed. Counts by type may vary with ties. The total of 97 is invariant. The 33 designs without a compatible order contribute to the denominator above and have no assigned stitches in this breakdown.

| Independent type | Stitches | Neither right | Both predicted equality | Both predicted ease | Both predicted gather | Disagreed and both wrong |
|---|---:|---:|---:|---:|---:|---:|
| Equal | 316 | 28 | 0 | 0 | 27 | 1 |
| Ease | 63 | 57 | 14 | 0 | 43 | 0 |
| Gather | 78 | 12 | 11 | 1 | 0 | 0 |

Both readers made the same mistake on 96 of these 97 stitches. Eight of the nine designs contained a missed ease instruction. The ease category comes from the [program conversion convention](ease-semantics-results.md). A misclassification need not imply a large physical length discrepancy. In particular, an amount just above the conversion boundary may be numerically close to one just below it. Before learning another categorical rule, measure the error after applying each request to the same reference receiver. Keep that sensitivity result separate from the registered type score. The selector threshold of three additional novel designs failed.

## Calculation and replay

For each pair of connected components, map one canonical root to each possible target root. A map must preserve successor, mate and flip everywhere. Each seam contributes once even for a self stitch. Retain the lowest error on each compatible component pair, then minimize total cost under one-to-one assignment of components. Check zero-error events against the original structural evaluator. Each private witness records the chosen proposal, endpoint map and failed seam positions.

After [degree coverage](degree-coverage-verification.md), run `python -B experiments/structure/order_command_distance.py "$star" "$paired" "$refs"` with `--first`, then without, then with `--published`. Run `python -B experiments/structure/describe_order_errors.py "$star" "$paired" "$refs"` without and with `--published`. Revisions 0401c85c and 30ad439c. Pilot dc22bddd and full 4afc0a9f.
