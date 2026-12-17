# Does direct prediction recover unseen graph structure?

We trained the [matched profile, shuffled and totals heads](profile-heads.md) with 133 outputs per image, 18 identical epoch orders and 10,000 training images. For each integer count, crossing threshold j changes the expected absolute error by 1 − 2pⱼ. Sorting the tails makes these increments nondecreasing. A linear program within the discrete planner fills the highest probabilities first. For each count k it allocates at most k units to threshold variables bounded in [0,1]. This gives the exact discrete cost even when k exceeds the supervised range. The cover constraints remain on the binary mask and link choices.

All 500 designs returned plans in each condition. The reference histogram was withheld. The earlier Degree baseline supervises individual slots. Profile predicts counts without naming the slots. The shuffled head uses a fixed permutation of complete training labels.

| Planner | Correct counts | Correct degrees | Multigraph | Order with flips | Exact contour | Novel multigraphs / 42 | Novel exact / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint | 325 | 316 | 316 | 301 | 177 | 6 | 4 |
| Degree | 338 | 329 | 328 | 319 | 186 | 5 | 4 |
| Profile | 332 | 322 | 322 | 307 | 182 | 8 | 4 |
| Shuffled | 322 | 313 | 313 | 298 | 175 | 5 | 3 |
| Totals | 333 | 324 | 324 | 310 | 185 | 5 | 4 |

Profile changed 30 plans relative to Joint. It gained ten graph hits and lost four (+1.2 percentage points, 95% design interval −0.2 to +2.6, exact graph interval −0.21 to +2.67). Against Totals, the primary comparison, it gained eight and lost ten (−0.4 points, design −2.0 to +1.2, graph −2.11 to +1.27). Against Shuffled it gained 14 and lost five (+1.8 points, graph +0.19 to +3.52). This last comparison also includes any damage from shuffled predictions.

Profile recovered two additional graphs and two oriented orders on the 42 novel targets with no losses on these metrics. Neither became an exact signed contour. The unconstrained medians themselves were correct on two of the 42 and on 230 of 500. Ninety-four of 500 violated basic size or parity checks. Totals in the median table is evaluated only on two counts, so its errors have different units.

The registered drawing threshold required three net novel hits. The observed two do not qualify. Keep the earlier geometry experiments unchanged. [Scores](../reports/profile_scores.csv), [medians](../reports/profile_medians.csv), [paired intervals](../reports/profile_pairs.csv), [decision](../reports/profile_decision.csv).

## Reproduction

Use the [marginal study](profile-median-results.md) paths and the sealed historical planners. Use a fresh output location with the upstream records, one numerical thread and CPU inference.

```bash
fit=(nice -n19 "$py" -B scripts/train_profile.py "$features" "$data" "$serial" "$plain" "$root")
draw=(nice -n19 "$py" -B scripts/plan_profile.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root")
grade=(nice -n19 "$py" -B scripts/grade_profile.py "$root" "$paired" "$refs")
"${fit[@]}" --first
"${fit[@]}"
"${draw[@]}" --first
"${draw[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
```
