# Partner ambiguity persists with the correct panels

Of 59 development designs with correct named panels and incorrect anonymous adjacency, 47 had both the predicted and the target named adjacency in the training set for those same names. Six had the target alone, four the prediction alone and two neither. Including repeated stitches and self-stitches reduced the corresponding joint support to 36 of 59. The [protocol](partner-inventory.md) required 30 adjacency cases to investigate instructions as a source of disambiguation.

## How much does a frequency control explain?

The query uses predicted names only. It returns the most frequent named adjacency, then the most frequent full graph with that adjacency. Missing lists retain Joint. We score both outputs allowing arbitrary renaming. We keep every isolated panel throughout.

| Development subset | Training list found | Multiple anonymous adjacencies | Joint adjacency | Mode adjacency | Joint full graph | Mode full graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 500 | 485 | 207 | 340 | 316 | 316 | 188 |
| Correct panel names, 387 | 382 | 149 | 328 | 306 | 307 | 185 |
| Adjacency errors at correct count, 69 | 65 | 63 | 0 | 20 | 0 | 8 |
| Same errors with correct names, 59 | 57 | 57 | 0 | 17 | 0 | 6 |
| Unseen signed contours, 111 | 99 | 69 | 46 | 36 | 37 | 7 |
| Unseen full graphs, 42 | 35 | 23 | 12 | 6 | 6 | 1 |

On 25 of 500 queries, different named adjacencies represented at least one identical anonymous graph. On five of the 59 focal queries this also occurred, but none of the original 59 errors can be explained by relabeling. Across 500 images the frequency control fixed 20 adjacency errors and introduced 44. It fixed eight full graphs and lost 136. The lone full graph success on the 42 novel graphs came from the fallback, since none of their correct graphs occurs in the index.

These are structural diagnostics. A correct graph leaves continuous drawing and seam intent unresolved. The 47 cases were selected using reference mistakes and cannot independently estimate the benefit of a new method. Any blind intervention must also count the correct designs it changes.

[Totals](../reports/partner_inventory.csv) · [Decision](../reports/partner_decision.csv). The columns support, choices and classes sum counts per query and reuse training rows whenever different predictions have the same panel set. They do not estimate the number of unique training examples.

## Replay

Use the paths in the [replay notes](redraw-replay.md). Run on a fresh study output or verify existing tables with the last line.

```bash
twice scripts/partner_inventory.py "${d[1]}" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/partner_inventory.py "${d[1]}" "$star" "$paired" "$refs" --published
```
