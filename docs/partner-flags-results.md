# Garment-wide operation flags did not identify the missing neighbors

The [same-panel inventory](partner-inventory-results.md) exposed 47 cases where the predicted and target partner configurations both appeared in training. We asked whether an image can distinguish them through three binary questions about the presence of ease, a 1.1 gather, or a larger gather. The [protocol](partner-flags.md) uses only training declarations. Each prediction averages the flag values among the 25 closest training images in the frozen feature space.

For flag probability p and candidate training fraction q, expected agreement is 1 − p + (2p − 1)q. The first two terms are common to every candidate. We compare the remaining term using exact rational arithmetic on the counts. Ties favor training frequency and then lexical order. Each flag gets one vote regardless of the number of seams that triggered it.

## Where the signal is lost

Only two of 47 pairs differed in training ease frequency by half or more. Neither gather flag separated any pair that strongly. The common gather score tied on 45 of 47 pairs. Comparing just the two candidates using all flags favored the reference 18 times and the incorrect prediction 24 times, with five ties. This comparison requires knowing the target and ignores additional proposals. The final decision can also depend on ties, so the difference between 18 and 17 cannot be attributed to a single third candidate.

## Blind selection

| Source | Correct adjacency / 500 | Gains | Losses | Correct / 47 | Unseen contours / 111 | Novel graphs / 42 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | 340 | 0 | 0 | 0 | 46 | 12 |
| Restricted frequency | 317 | 18 | 41 | 16 | 37 | 9 |
| Direct image neighbors | 326 | 20 | 34 | 19 | 39 | 9 |
| Next image's flags | 300 | 20 | 60 | 17 | 40 | 14 |
| Same image's flags | 297 | 20 | 63 | 17 | 39 | 12 |
| Ease alone | 299 | 19 | 60 | 16 | 39 | 13 |
| Gather at 1.1 alone | 320 | 19 | 39 | 17 | 37 | 9 |
| Larger gather alone | 300 | 17 | 57 | 13 | 37 | 10 |

The 47 cases were selected from Joint errors. All 500 form the denominator for assessing regressions. Restricted frequency retains the original choice when it is absent from the inventory. The earlier unrestricted control could also change those cases. The direct image control takes up to 25 closest training images among those matching the predicted names. All methods predict simple adjacency here. They receive no credit for seam count, order, drawing quality or instruction recovery.

The joint flags passed the ten-recovery threshold and matched Joint's total on the 42 novel graphs, with one gain and one loss. They missed the overall threshold against all three required controls. We stop before decoding these choices into full drawings. In particular, the equal counts on the shifted and aligned 47-case subsets do not establish that the methods recovered the same examples. The scope is limited to these operation summaries and this image readout. Spatially localized declarations can differ even when the global flags agree.

[Blind scores](../reports/flag_adjacency.csv) · [Candidate contrasts](../reports/flag_contrasts.csv) · [Decision](../reports/flag_decision.csv)

## Replay

Use the [private paths](redraw-replay.md) and the sealed [partner inventory](partner-inventory-results.md#replay). Only the second command reads development references. The last command checks archived aggregates.

```bash
twice scripts/partner_flags.py "${d[@]}" "$paired" "$star"
twice scripts/grade_partner_flags.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_partner_flags.py "$star" "$paired" "$refs" --published
```
