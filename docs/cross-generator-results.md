# Why 303 designs never reached complete matching

The [eight drawing schedules](typed-construction-results.md) shared their image-conditioned graph. At least one schedule achieved a complete assignment on 197 of 500 designs. The [cross-generator check](cross-generator-coverage.md) attributes the other 303 to the first structural disagreement, then replays independent alternatives on the same inputs.

| First difference from target | Designs |
| --- | ---: |
| Panel count | 91 |
| Stitch count at equal panel count | 84 |
| Degree multiset at equal counts | 9 |
| Pair multiplicities given degrees | 0 |
| Cyclic order or direction at matched incidence | 8 |
| Free boundaries after sewing order agrees | 62 |
| No difference in signed contour structure | 49 |

These are structural comparisons without evaluating coordinates. Of 119 misses with correct incidence, the original Free drawing had 87 [panel-level and 28 edge-level conflicts](neutral-correspondence-results.md). The remaining four originally matched and lost full matching under every one of the eight schedules. A cyclic map preserving partners and flips existed for 111, and was unique for 94. On 49 the exact signed contour graph agreed. Geometry and the transfer of declarations remain consequential even with identical structure.

## Is an alternative available?

Geometry uses the [training declaration lookup](paired8-results.md), Program uses emitted instructions. Either gives an upper bound with knowledge of the target for each endpoint. Each hit requires an entire passing candidate. These counts include generation failures. The two adapters have different drawings and both add generation cost.

| Subset | Source | Incidence | Complete | Verified | Joint | Exact and joint |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 303 misses | Geometry | 51 | 22 | 9 | 6 | 3 |
| | Program | 53 | 15 | 6 | 4 | 3 |
| | Either | 60 | 24 | 11 | 7 | 4 |
| 184 wrong graphs | Geometry | 9 | 7 | 2 | 2 | 2 |
| | Program | 11 | 7 | 2 | 1 | 1 |
| | Either | 13 | 9 | 3 | 2 | 2 |

Among 100 missed unseen signed contours, neither alternative completed a match. Of the 42 novel panel graphs, 41 were in the 303 misses. Neither 8B adapter recovered a correct graph among those 41. The [decision](../reports/cross_generator_decision.csv) leads to [redrawing the alternative graphs](redraw-drafts.md) with the common small network. There is no evidence here for deploying a selector.

[All counts](../reports/cross_generator_scores.csv) · [Free assignment](../reports/cross_generator_parents.csv)

## Replay

Use the [private paths](typed-links-results.md#replay) and separate 8B development root below. One training recipe differs from the other, while the ordered development geometry files must be identical. Both sets of per-image receipts and the original published 8B scores are checked. All individual records remain private.

```bash
z="$HOME/sim_outputs/stitch_8b_fb129a5"
val="$z/validation_0bdd7f0f"
adr="$z/address_65cde9b2/canonical_fd036c34"
twice scripts/cross_generator_coverage.py "$star" "$paired" "$refs" "$val" "$adr"
nice -n19 "$py" -B scripts/cross_generator_coverage.py "$star" "$paired" "$refs" "$val" "$adr" --published
```
