# Image assignment is easier than recovering both graphs

[Protocol](graph-image-exchange.md) · [Script](../scripts/audit_graph_exchange.py) · [Scores](../reports/exchange_scores.csv) · [Tests](../tests/test_graph_exchange.py)

We compared the correct assignment of two images to their reference sewing graphs with the swapped assignment. The sum of the two correct margins cancels any fixed preference for one reference over the other. It can be positive even when both images independently favor the same graph. With the graphs supplied, this is a test of image sensitivity. It cannot establish that an image is sufficient for autonomous generation.

## Development results

For each anchor, compare every nearest graph in a given stratum. We first averaged these comparisons within each anchor, then over anchors and finally over fits. The three groups overlap. Each score is a percentage. The rotation shifts both images by half the development bank. Misses use the original anonymous graph check, so their membership varies by fit.

| Typed, three fits | Anchors / 500 | Comparisons | Equal totals | Correct assignment | Rotated | Both correct | Assignment on misses | Both on misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Different panels | 500 | 2,642 | 0.40 | 98.47 | 48.58 | 85.90 | 96.75 | 75.11 |
| Same panels, different active pairs | 319 | 2,547 | 2.14 | 89.95 | 53.04 | 78.85 | 77.79 | 55.06 |
| Same panels and pairs, different multiplicities | 80 | 124 | 0 | 89.14 | 48.71 | 41.32 | 80.48 | 16.65 |

All 500 reference graphs had local support at this coarse resolution. The nearest-image comparison was unavailable for 181 anchors with fixed panels and 420 with fixed panels and partners. In the 42 novel graphs these exclusions left only nine and two anchors. Equal totals means both panel and stitch counts match. The low rates in the table prevent attributing the assignment scores specifically to partner identification at fixed totals. A high score can arise from overall differences in the designs. Alternatives also recur across anchors.

| Assignment accuracy | Typed | Marginal | Shuffled |
|---|---:|---:|---:|
| Different panels | 98.47 | 98.40 | 98.52 |
| Different partners | 89.95 | 89.45 | 90.91 |
| Different multiplicity | 89.14 | 88.13 | 87.29 |

The other training arms also distinguish many image pairs. These results supply no consistent advantage for genuine instruction supervision.

## Decision

No stratum met the full screen. The first two assignment advantages over both-correct were 12.57 and 11.10 points, below 15. The multiplicity stratum had only 21, 19 and 21 Typed misses with comparisons, below the required 20 in one fit. Keep the gates unchanged. Before considering another training intervention, test [the errors the model actually made](realized-graph-errors.md). A reference chosen for a small edit distance can differ substantially from the structure that won the decoder.

## Replay

Use the [original environment](typed-links-results.md#replay) with all [nine archived runs](typed-repeat-results.md). The pilot evaluates 16 anchors using the full frozen bank. The complete comparison rechecks all nine sets of original scores, actions and operations.

```bash
twice scripts/audit_graph_exchange.py "${d[@]}" "$star" "$paired" "$refs"
```

For an existing archive recompute and compare the 500 records and published table in place.

```bash
nice -n19 "$py" -B scripts/audit_graph_exchange.py "${d[@]}" "$star" "$paired" "$refs" --published
```

Rates in the CSV are parts per million. A value of −1 denotes an empty denominator. The panel and pair columns score assignment using only the indicated factors. The same column counts strict preferences for one graph on both images.
