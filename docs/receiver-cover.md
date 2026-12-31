# S435. Allocate a shared inventory by worst receiving-edge error

[S434](receiver-vector-budget.md) spent 13,933 vectors on 3,207 distinct location and label combinations. Even the improved reference-assisted outcome of 204/500 missed the 255 threshold. We test whether a uniform cap of 15 entries is a binding constraint on training coverage and whether reallocating the same total number of entries transfers to the development split. Equal entry counts allow unequal scalar storage, index lengths and search cost. Report these differences.

## Training-only construction

Use the same 10,000 training programs, 3,207 ordered labels and per-label pool of observed vectors plus the mandatory median. Preserve all correlations within a vector. Sort candidates lexicographically. Check coordinate monotonicity and reject any noninterval instance. For each training occurrence an acceptable candidate must pass on all receivers in the vector simultaneously. Compute errors in millimetres with the same decoded values as S434.

Remove intervals containing the mandatory median. Among remaining intervals take that with smallest right endpoint, add this endpoint and discard all intervals containing it. Repeat to exhaustion. Store the disjoint triggering intervals as a lower-bound certificate and verify coverage independently. The median plus the number of disjoint residual intervals is minimal at that threshold. Include the median even if another candidate alone suffices.

Measure the exact minimum at 3 mm and count labels requiring more than 15 entries. Then binary search the smallest feasible tolerance in **integer micrometres** at the S434 total entry budget, verifying the next tighter grid point if positive. If 3 mm already exceeds the budget, first double the upper bracket until feasible. Fill remaining places one at a time with the observed vector having the largest current maximum absolute log distance to its nearest selected vector within the same label. Resolve ties by ascending global bundle index, ordered type index and lexicographic candidate. Also construct a matched control taking the same number of vectors per label as this allocation but selecting them from the median by farthest-first sampling alone. Recheck all selected vectors, budgets and training errors. No validation information enters this stage.

## Separate reference-assisted check

With frozen training results, repeat S433's exact common correspondence test at 3 mm for the minimum training cover, the budgeted minimax allocation and the same-allocation farthest-first control. Preserve all S434 controls. Reuse cases whose result is forced by inclusion. Report the same populations, including the six separate count-assisted cases. Primary endpoint is retention of 126 of 140 possible numerical recoveries for the minimax allocation. If it passes, the next test is blind selection. Compare against matched farthest-first to tell whether the choice of representatives matters given the allocation. If it fails, quantify empirical coverage versus transfer before adding any selector. This experiment cannot demonstrate prediction from an image by itself.

Require synthetic brute-force tests, a small training probe, first-eight replay and full replay. Keep certificates, dictionaries and selected witnesses on the research server.
