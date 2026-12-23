# S89. The range of predicted gather ratios excludes 32 recoverable designs

**Do not train a selector or interpolation model on these six outputs.** On the original plans, 55 additional designs could pass by changing gather ratios alone. Even with the target in hand, interpolation could recover at most 23 of them (41.8%). The [decision rule](gather-mixtures.md) requires half. The conclusion applies to these readers at these addresses. A model that produces a new value outside their range is not covered by this bound.

## What the evaluator can choose

For each first layout we retain the original partners, seam order, operation types, directions and ease limits. Single selects a complete list from Original, Frequency, Point, Direct, Fitted and Deleted. Select chooses separately on each gather. Blend permits any value between the smallest and largest of those six predictions per gather. Free can assign any gather ratio, including the declared value. Direction additionally ignores numerical ease limits.

| Generated layout and subset | Original | Single | Select | Blend | Free | Direction |
|---|---:|---:|---:|---:|---:|---:|
| Old/Old, 500 | 75 | 81 | 84 | 98 | 130 | 138 |
| Pair/Pair, 500 | 76 | 82 | 86 | 97 | 127 | 135 |
| Old/Old, 111 unfamiliar contours | 0 | 1 | 1 | 1 | 2 | 2 |
| Pair/Pair, 111 unfamiliar contours | 1 | 2 | 2 | 2 | 3 | 3 |
| Old/Old, 42 unfamiliar graphs | 0 | 0 | 0 | 0 | 1 | 1 |
| Pair/Pair, 42 unfamiliar graphs | 0 | 0 | 0 | 0 | 1 | 1 |

Only Original in this table is a single fixed prediction policy. Every later column permits reference assistance. On Old/Old, Blend recovered 14 more than Select. Allowing values outside the interval then added 32 designs, or 6.40 percentage points with a descriptive 95% interval of 3.85 to 9.01 over 10,000 draws of 325 reference groups. On Pair/Pair the corresponding counts were 11 and 30. These layouts share inputs.

## Requiring one consistent assignment

For a fixed assignment, a gather passes if the absolute ratio error times the reference receiver length divided by the target ratio is at most 3 mm. The ratio minimizing that error is the closest candidate for Select, the target clamped to the candidate range for Blend, or the target itself for Free. A wrong ease limit excludes the placement in all three searches. The search keeps both ends of each seam consistent and permits cyclic offsets and panel renaming. Every positive search reconstructed a full command list that passed the independent checker. No search reached its limit.

Under the single masked alignment from [S87](receiver-intervention-results.md), at least one reader was correct on 228 of 410 gathered seams on Old/Old. Of those 228, 163 were shared successes and 65 were unique to a reader, including 29 unique to Direct and six to Deleted. The remaining 182 had no successful candidate on this correspondence. These local counts use the 78 designs with correct directions and at least one gather. They cannot be summed to infer the number of complete programs.

See [ceilings](../reports/gather_mixtures.csv), [paired differences](../reports/gather_mixtures_pairs.csv), [shared hits](../reports/gather_mixtures_overlap.csv) and [decision](../reports/gather_mixtures_gate.csv).

## Reproduction

Start from [S88](deleted-gathers-results.md#implementation-and-replay). For a new run use `--first` and then no flag. To replay all sealed records and tables run

```bash
"${cpu[@]}" "$s/gather_mixtures.py" "$ft" "$star" "$paired" "$refs" --published
```
