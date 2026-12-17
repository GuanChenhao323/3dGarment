# Two totals recover 11 of 36 missing panel graphs

The [privileged diagnostic](count-conditioning.md) held the image scores and constraints fixed on all 42 development targets with panel multigraphs absent from training. Search received no panel correspondence. The control permuted the same count pairs by a half rotation of the selected ranks.

| Information | Valid | Correct totals | Correct multigraph | Order with flips | Exact contour |
|---|---:|---:|---:|---:|---:|
| Original image | 42 | 8 | 6 | 4 | 4 |
| Image and true totals | 42 | 42 | 17 | 11 | 6 |
| Image and shifted totals | 41 | 0 | 0 | 0 | 0 |

Correct totals preserve all six original graph hits by construction and add 11, below the specified 18-hit improvement. Among the 37 with familiar count combinations, incidence improved from 6 to 16. Of the five remaining targets one was recovered. The shifted comparison is a check on supplying incorrect information. Its totals never matched the target, so it cannot quantify the contribution of the image when counts agree. [Aggregate counts](../reports/count_conditioning.csv).

The first run halted on a HiGHS solution limit in the shifted arm. The corrected evaluation records a limit as a failure. All settings and rank pairings are unchanged. Exactly one shifted case reached the limit. The image-only counts are autonomous. All added recoveries in the true-count arm require reference information.

## Next diagnostic

Use the same 42 and start from the true-count solution. Give the solver only the unordered histogram of target panel degrees in addition to the two totals. A missing slot is distinct from a present isolated panel. A self-stitch contributes two. Require the histogram via equalities over panel masks while leaving every slot identity and partner to the image optimizer. Retain the count solution whenever it meets the histogram. Count infeasibility, limits, and the first remaining error among multiplicity, undirected sewing order, flip and full contour. If most graph errors are resolved, investigate prediction of the degree multiset without named slots. Check orientation and full contours before investing in downstream training.

## Reproduction

Use the original [planning](conditional-links.md) feature paths and trained bundle fit. Output goes to count_conditioning_v2. The script checks the original fit and the ordered 42 designs.

```bash
task=(nice -n19 "$py" -B scripts/count_conditioning.py "$features" "$data" "$serial" "$plain" "$archive/fit" "$root" "$paired" "$refs")
"${task[@]}" --first
"${task[@]}"
"${task[@]}" --published
```
