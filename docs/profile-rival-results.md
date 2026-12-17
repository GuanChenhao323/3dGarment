# Distinct training rivals did not improve novel graph recovery

We applied the [rival training protocol](profile-rivals.md) to the same images. The reference cross entropy model reproduced all epoch losses, parameters and 500 plans. The two new heads used the same initialization and minibatches. Each candidate profile came from an actual training action sequence. All arms produced 500 plans.

| Rival selection | Multigraph / 500 | Order with flips / 500 | Exact / 500 | Novel graph / 42 | Novel exact / 42 | Excluded among original 36 misses |
|---|---:|---:|---:|---:|---:|---:|
| None | 322 | 307 | 182 | 8 | 4 | 28 |
| Cyclic | 324 | 309 | 182 | 8 | 4 | 25 |
| Closest image | 318 | 303 | 179 | 7 | 4 | 24 |

With closest versus cyclic rivals we gained zero incidence hits and lost six (−1.2 percentage points, paired design interval −2.2 to −0.4, graph interval −2.28 to −0.38). One loss was on a novel graph. The [weight bound](profile-obstruction-results.md) with identical feasible witnesses excluded fewer targets under either ranking loss. Leaving more targets theoretically possible did not translate to more correct graphs at the fixed weight. The bound here retains the original competitor set for comparability.

Neither arm met the drawing gate. End this training branch. [Scores](../reports/rival_scores.csv), [weight checks](../reports/rival_checks.csv), [paired differences](../reports/rival_pairs.csv) and [decisions](../reports/rival_decisions.csv).

Run after the [direct study](profile-head-results.md) and [weight check](profile-obstruction-results.md). Use separate training and prediction invocations before any scoring.

```bash
fit=(nice -n19 "$py" -B scripts/train_rivals.py "$features" "$data" "$serial" "$plain" "$root")
draw=(nice -n19 "$py" -B scripts/plan_rivals.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root")
grade=(nice -n19 "$py" -B scripts/grade_rivals.py "$root" "$paired" "$refs")
"${fit[@]}" --first
"${fit[@]}"
"${draw[@]}" --first
"${draw[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
```
