# Most incorrect operations imply different cut lengths

[Protocol](order-command-ranges.md) · [Counts](../reports/orderrange_counts.csv) · [Decision](../reports/orderrange_gate.csv) · [Type witnesses](order-command-distance-results.md)

We used the stored type-minimizing assignment for every design with an available signed order. Among the 42 novel multigraphs, nine had such an order and 33 did not. On the nine, the two readers both missed the operation type on 97 of 457 seams even with target-assisted selection. We kept the correspondence and those 97 positions fixed. An alternative assignment with the same number of type errors could give different distances. These are sensitivity measurements on chosen witnesses.

For each incorrect operation, fix the independent receiver length and compare the two allowed intervals for the other edge. Choosing the more favorable prediction separately for each measurement makes the test optimistic. The gap is the smallest separation between permissible lengths. Preserving the range requires both interval endpoints to be close. All measurements below use a tolerance of 3 mm of actual cut length.

| Target operation | Wrong type | Gap within tolerance | Upper endpoint within tolerance | Both endpoints within tolerance |
|---|---:|---:|---:|---:|
| Equal | 28 | 1 | 0 | 0 |
| Ease | 57 | 14 | 2 | 2 |
| Gather | 12 | 0 | 0 | 0 |
| Total | 97 | 15 | 2 | 2 |

Of these 97 positions, 82 have a gap above 3 mm and 76 above 10 mm. A join can allow a common length while losing an edit option. For example, equality and a 5% ease interval on a 200 mm receiver both permit 200 mm, but their upper endpoints differ by 10 mm. A preserved upper endpoint alone also leaves room for different lower endpoints. Only two complete intervals meet the tolerance, below the prespecified half. Merely renaming ease and gathering would leave large differences in admissible lengths on these assignments.

Across the 356 of 500 images with accessible sewn orders, only 13 of 883 type errors preserved both endpoints within 3 mm. This study does not measure the executed geometry, the physical effect of any edit, or how often the same errors occur outside this sample. The result motivates testing what information beyond edge addresses a predictor needs to distinguish material allowances.

## Reproduction

Use the [existing private inputs](order-command-distance-results.md). Run `python -B experiments/structure/order_ranges.py "$star" "$paired" "$refs"` with `--first`, without, then with `--published`. The first implementation rejected a recorded zero ease value at rank 437. Revision bd523756 treats zero ease as [1,1] in normalized lengths while preserving the ease label. The archived assignments and binary scores did not change. The first 436 records matched after excluding the updated source hash. The completed study uses `order_ranges_v2`, pilot 1ce51338 and full 0d40f6bf.
