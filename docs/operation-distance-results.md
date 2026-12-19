# Is a single wrong bundle enough to explain the misses?

[Protocol](operation-distance.md) · [Minimum-cost assignment](../scripts/operation_distance.py) · [Audit](../scripts/audit_operation_distance.py) · [Counts](../reports/opdistance_scores.csv)

**All 16 feasible misses required at least two bundle changes.** Even if a reference could assign each bundle its best one of seven existing readers, only one design would pass without correction. We found little scope for a selector that just combines the current outputs.

In the largest search, 22 of the 42 novel designs lacked a proposal with compatible sewing order. Three more lacked a complete solution in the allowed command ranges. We retained them in the population and measured finite distances on the remaining 17. This is a reference-assisted analysis on development images. A bundle is all stitches between the same two panel slots, including a possible loop. The cost of changing any number of its entries is one. For each connected component we tried every compatible rooted assignment, then minimized total cost over one bijection of components. The same correspondence must explain every command. We materialized a vector and shared scalar for each corrected bundle and verified the complete program again. No coordinates were changed or tested.

| Allowed plans across three planners | Feasible | No change | One | Two | Three | Four or more | Total bundle changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 5 | 1 | 0 | 0 | 0 | 4 | 57 |
| Four per planner | 8 | 1 | 0 | 0 | 0 | 7 | 85 |
| Single switches | 13 | 1 | 0 | 1 | 0 | 11 | 124 |
| Also disjoint pairs | 17 | 1 | 0 | 1 | 0 | 15 | 163 |

Each row gives the best **single** reader per design, including the possibility of selecting the plan by reference. Newly feasible designs enter the sums in later rows. In the largest search the minimum-edit witnesses required 50 type corrections, nine direction corrections and 104 changes involving amounts alone. With separate readers per bundle the total fell from 163 to 159. The role-only objective, optimized separately with numerical repair free but feasibility still required, let six designs retain all roles under a single reader. The remaining 11 required two or more role changes. Mixing readers allowed seven to retain all roles. Multiple changes could reflect repeated instances of the same mistake. Their number alone does not establish that the groups share a variable. We [test the underlying dependencies](bundle-alias.md) on training data.

Use the [reader setup](port-readers-results.md) and run `twice scripts/audit_operation_distance.py "${d[@]}" "$paired" "$star" "$refs"`. Use `--published` for full replay. The receipts begin a5523794 and f3a86f28. Tables use `any` for one reader selected by reference and `mix` for selection per bundle. The counts of kind, direction and amount refer to the minimum full-distance solutions, with type taking precedence over direction and amount. Distinct tied witnesses can have different decompositions.
