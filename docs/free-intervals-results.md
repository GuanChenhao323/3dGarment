# S104. How often is a free interval in the wrong place?

[Protocol](free-intervals.md) · [Counts and locations](../reports/free_intervals.csv) · [Paired results](../reports/free_interval_pairs.csv) · [Code](../experiments/structure/free_intervals.py)

We traced every gap between corresponding sewn edges, starting from the actual [sewn-only geometric assignment](free-competition-results.md). Presence means at least one boundary edge intervenes before the next sewn edge. Two outputs can agree on presence but disagree on how many edges subdivide each interval. Neither property requires equal arc lengths. A panel with no stitches lacks an anchor. None occurred among the signed matches.

| Output group | Number | Equal counts everywhere | Same presence, different subdivision | Different presence |
|---|---:|---:|---:|---:|
| Geometry, all signed | 152 | 103 | 49 | 0 |
| Program, all signed | 139 | 90 | 48 | 1 |
| Geometry, newly matched | 11 | 0 | 11 | 0 |
| Program, newly matched | 13 | 1 | 11 | 1 |
| Geometry, newly verified | 5 | 0 | 5 | 0 |
| Program, newly verified | 8 | 1 | 7 | 0 |

The rows overlap. The unit here is a generator output, and the same image may contribute once to each generator. The sole position error involved two extra free intervals in a Program output. Both exceeded 3 mm. No alternative signed correspondence could remove that mismatch. It was among the five new Program matches that failed independent verification.

All 13 additional verified outputs retained the locations of the unsewn intervals along the cyclic sequence. Twelve had different subdivision counts. This meets the predeclared criterion to [compare complete free curves](interval-matching-results.md) while retaining their geometry. Requiring identical presence leaves the sewn-only verification totals at 84 for Program Emitted and 81 for Geometry Procedure. This result does not prove the shapes, placements in space or lengths agree.

## Reproduction

Use the [S103 inputs](sewn-verification-results.md#reproduction) with the original continuation audit. Omit `--published` for a fresh run. The private files record the ordered endpoints, numbers of intervening edges, total lengths, and identity of each input.

```bash
taskset -c 27 "$py" -B "$s/free_intervals.py" "$star" "$Continuation" "$Large/paired" "$Refs" "$Validation" --published
```
