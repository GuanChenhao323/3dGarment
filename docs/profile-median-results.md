# The independently chosen medians lose complete profiles

On the [frozen 500-image cohort](profile-prediction.md), summing absolute degree-bin errors gave 1320 for Joint and 1343 for the marginal medians. The mean paired increase was 0.046 panels per image (95% interval −0.096 to +0.192). The medians recovered one new complete profile and lost 69, a change of −13.6 percentage points (−16.8 to −10.6). All 500 original action streams and costs were checked before grading.

| Image condition | Mean absolute bin error summed over degrees | Exact histogram | Odd number of endpoints | Exact on 42 novel graphs |
|---|---:|---:|---:|---:|
| Joint | 2.640 | 316 | 0 | 6 |
| Marginal medians | 2.686 | 248 | 94 | 0 |
| Rotated images | 13.906 | 6 | 94 | 0 |
| Training medians | 9.690 | 0 | 500 | 0 |

The marginal predictions disagree with Joint on panel totals in 123 cases and endpoint totals in 196. The odd endpoint counts cannot be paired. Training medians form one constant histogram with odd sum. Across the 36 novel Joint misses the marginal predictions lower the summed error from 305 to 299, yet none recovers the correct profile. Both advancement conditions fail. Proceed to [direct image supervision](profile-heads.md).

[Counts](../reports/marginal_scores.csv) and [paired differences](../reports/marginal_pairs.csv) include all 111 unseen contours. Use the original Joint paths and one CPU thread.

```bash
draw=(nice -n19 "$py" -B scripts/marginal_draw.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root")
grade=(nice -n19 "$py" -B scripts/marginal_grade.py "$root" "$paired" "$refs")
"${draw[@]}" --first
"${draw[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
```
