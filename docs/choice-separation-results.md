# What changing classifier weights can recover

All 12 newly reachable designs admit a correct panel graph under the expanded menu. **None can win by reweighting the nine classifiers.** Giving each classifier a separate weight for panel masks and for links still excludes 10. The other two are unresolved. We therefore stop tuning these weights under the [registered decision](choice-separation.md).

| Nonnegative weights allowed per design | Excluded | One rival suffices | Inconclusive | Solver limit | Smallest certified margin |
|---|---:|---:|---:|---:|---:|
| Nine whole-model costs | 12 | 10 | 0 | 0 | 1.463667 |
| Eighteen panel and link costs | 10 | 10 | 2 | 0 | 0.207107 |

[Aggregate results](../reports/choice_separation.csv) · [Solver](../scripts/choice_separation.py) · [Blind comparison](second-choice-results.md). Margins are in summed logit regret units for weights normalized to sum to one, rounded down to six decimals. The population comes from the same 500 development images. Of 42 graphs absent from the training set, 11 were reachable by recombining first choices and 23 by including second choices. All three blind rules recovered seven graphs and missed all 12 added opportunities. Here novelty concerns the training graphs. Component-library coverage remains untested in this comparison.

## Why this covers a separate weight choice on every image

For each cost coordinate j, minimize over **all** feasible plans with the correct anonymous panel multigraph. Relaxing the target to this graph allows different panel labels and ignores geometry and edge order. Let L be the vector of lower bounds. Each coordinate can use its own target realization. The bound is therefore favorable to the target. The solver checked 324 integer optima and replayed their witnesses. Each bound uses the smaller of the dual bound and the replayed cost, reduced by 0.00001 times one plus the absolute cost.

Take the cost vectors of the nine original plans and three blind selections as rows of R. Find a probability distribution p over these feasible rivals that maximizes the smallest coordinate of L − pᵀR. Require every recomputed coordinate to exceed 0.0001. For any nonnegative weights w summing to one, the average rival cost pᵀRw is then strictly below Lᵀw, hence below every correct plan. At least one actual rival beats every correct plan for those weights. The rival can change with w. The average itself need never be a feasible garment.

This numerical test applies to linear combinations of the specified costs in the fixed menu. A failed test does not exhibit a winning set of weights. New observations, position-dependent costs, joint decisions, nonlinear objectives and retrained predictors are outside its scope. This diagnostic measures selection before geometry and cannot establish that executing a predicted rule improves sewing accuracy.

## Replay

Use the [private environment](typed-links-results.md#replay) after [second-choice evaluation](second-choice-results.md#replay). The first command runs two designs and then all twelve on a fresh archive. The last command checks saved results against the table.

```bash
twice scripts/choice_separation.py "${d[@]}" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/choice_separation.py "${d[@]}" "$star" "$paired" "$refs" --published
```
