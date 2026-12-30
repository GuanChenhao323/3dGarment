# S323. Target order can change which seams match

[Plan](height-target-order.md) · [Original matching](../reports/height_target_stages.csv) · [Reordering](../reports/height_target_controls.csv)

We replayed every original Height correspondence on all 500 images. The table separates structural feasibility from what the geometric matcher actually selects. It first minimizes centroid-aligned panel Chamfer, then assigns edges within each selected panel pair. A panel failure means the chosen panel mapping does not preserve the multiplicities of the participating panel graph. An edge failure means the graph is preserved but the subsequent edge mapping loses a seam.

| Relationship to reference | Images | Panel failure | Edge failure | Complete |
|---|---:|---:|---:|---:|
| Too few joins | 107 | 107 | 0 | 0 |
| Too many joins | 53 | 53 | 0 | 0 |
| Same count, incompatible participating graph | 9 | 9 | 0 | 0 |
| Compatible graph, signed order differs | 8 | 4 | 1 | 3 |
| Signed order, different free boundaries | 128 | 55 | 16 | 57 |
| Exact discrete contour | 195 | 65 | 1 | 129 |

The 311 incomplete cases comprise 169 with incompatible counts or graph, five additional misses without signed order and 137 misses despite correct signed order. For the latter, 120 fail at panel assignment and 17 at edge assignment. Three complete maps have incorrect signed order because the geometric match ignores flips and cyclic ordering.

## Identical input, different enumeration

On the 500 reference self comparisons all 500 match completely in the stored order. Reversing only the order of the target panels changed 257 seam maps and lost 254 complete matches. The same reversal lost 37 of the 189 complete Height matches and gained none. Among 111 unfamiliar contours, 85 reference self comparisons lost completeness. On the nested 42 unfamiliar graphs, 38 did.

We also tested a single target swap at a time when two sampled, centered reference outlines have zero mutual Chamfer distance and the assignment cost is unchanged to numerical tolerance. Reversal or one such exchange could recover only two of the 137 incomplete signed Height cases. They could remove 39 original successes. These are existential counts over different interventions and do not define a single new policy. We did not search every permutation.

The main mismatch remains at panel selection. The numbering control shows that a failure of complete correspondence alone cannot establish a physical defect. It also shows why choosing the most favorable permutation after seeing outcomes would give a misleading comparison. Keep all frozen results. Check the reference self comparison independently in the production transfer and T2 paths before interpreting the effect on seam verification.

## Reproduction

Use the [S322 environment](count-transfer-results.md#reproduction) and the [S248 v2 archive](height-common-maps-results.md). Run the line as shown, then append `--published`, `--full` and `--full --published` on separate runs.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_target_order "$star" "$paired" "$refs"
```

Code 083d2f00. First eight efb1c6f1, full 2779e55b7f2f4db1393f82878d94a60785714e588ec3540533568af7298298ca.
