# Why scalar reweighting cannot repair most novel graph misses

We applied the [necessary weight test](profile-obstruction.md) to 42 targets. For a correct multigraph the panel degrees are fixed. The minimum local cost at that histogram is a lower bound even if the minimizing plan pairs the wrong panels. Compare this optimistic line with already feasible plans. We relax the inequality by 0.00001 × (1 + λ) in favor of the target, permit ties and allow every design its own nonnegative weight.

| Targets | n | Excluded by Joint alone | Excluded after all comparisons | Still possible |
|---|---:|---:|---:|---:|
| All novel | 42 | 26 | 28 | 14 |
| Original Joint misses | 36 | 26 | 28 | 8 |
| Remaining Profile misses | 34 | 26 | 28 | 6 |
| Remaining where true degrees recovered the graph | 28 | 21 | 22 | 6 |

All six remaining possibilities require a weight above one. There may be further untested competitors. The bound permits at most 14 of 42 graph hits with any scalar weighting of these frozen scores. It does not limit other models or different cost terms. The histogram was provided only to the diagnostic optimizer. [Counts](../reports/profile_obstruction.csv).

Stop scalar tuning. Test whether [training on rival profiles](profile-rivals.md) changes the ordering with unchanged image inputs. Use the [same model paths](profile-head-results.md) and both sealed privileged comparisons.

```bash
task=(nice -n19 "$py" -B scripts/profile_obstruction.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root")
"${task[@]}" --first
"${task[@]}"
"${task[@]}" --published
```
