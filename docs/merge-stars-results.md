# Combining independent drawings supplies few new panel graphs

[Protocol](merge-stars.md) · [Counts](../reports/mergestars_counts.csv) · [Decision](../reports/mergestars_gate.csv)

Joint's first image prediction and the two 8B adapters supplied the local states. A part could also be absent. Each assembled design preserves each chosen panel's occupied slots and the ordering and orientation of the seams shared with each neighbor. Independent scoring checks whether **any** list entry matches. It cannot select the entry at inference time.

| Designs | Sources | Graph, intact → union | Sewn order | Full contour | Truncated |
|---|---|---:|---:|---:|---:|
| 500 | Same | 329 → 340 | 314 → 322 | 206 → 215 | 10 |
| 500 | Shifted | 317 → 318 | 301 → 302 | 177 → 178 | 3 |
| 111 unfamiliar contours | Same | 38 → 41 | 30 → 32 | 6 → 8 | 8 |
| 111 unfamiliar contours | Shifted | 37 → 37 | 29 → 29 | 6 → 6 | 1 |
| 42 novel multigraphs | Same | 6 → 6 | 4 → 4 | 4 → 4 | 5 |
| 42 novel multigraphs | Shifted | 6 → 6 | 4 → 4 | 4 → 4 | 0 |

Same-image lists contained 9,677 distinct named plans in total, including 1,167 intact plans. With both 8B inputs shifted one image, the totals were 5,444 and 1,279. The limits matched but the effective search sizes differed. The gains for each metric are counted separately. An input may already have the right sewn order, for example, and gain only a full-contour hit. Full contour here concerns cyclic edge structure and excludes coordinates.

On 29 of the 42 novel designs every target name could independently have the desired presence or absence. Only six could also have every desired degree at those names. Anonymous scoring permits relabeling. The named test alone cannot show that a graph is impossible. Neither promotion criterion was met. We defer drawing the combinations and [test this limitation without a search cap](star-assignment.md).

## Replay

Use the private paths from the [autonomous study](guarded-autonomous-results.md) and the 10,000-row paired stream at the structure-study root. With the same CPU environment, run each stage with `--first`, then without, then with `--published`.

```sh
python -B experiments/structure/study_merge_stars.py "$val" "$addr" "$star" "$paired" execute
python -B experiments/structure/study_merge_stars.py "$val" "$addr" "$star" "$paired" grade --refs "$refs"
```

Code 4adb7fdf, execution e4a8b60b, grades d29d42bf. All predictions including shifted inputs were sealed before comparing with targets.
