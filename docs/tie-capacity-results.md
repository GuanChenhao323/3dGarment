# Which previously passing requests must fail after sharing?

[Protocol](tie-capacity.md) · [Audit](../scripts/audit_tie_capacity.py) · [All plans and cohorts](../reports/tiecap_scores.csv)

Across three Typed runs on the same 500 development designs, sharing corrected 43 requests and lost 85 at named addresses. The losses occurred in 59 image and seed combinations. **All 2,397 previously correct linked requests could have been retained simultaneously on their respective plans.** We tested this by maximizing the overlap of the acceptance intervals of the old hits alone under each legal state, then verifying the resulting commands. This retention witness need not also attain the maximum total score.

Of 8,474 linked requests, 5,392 had matching addresses. All other linked requests count as misses. The table gives results within linked groups. The remaining 22,571 correct unlinked requests are unchanged. The denominator across the three runs is 42,798 target requests.

| Choices | 1212 | 1214 | 1215 | Total |
|---|---:|---:|---:|---:|
| Independent prediction | 768 | 789 | 840 | 2,397 |
| Tied prediction | 748 | 780 | 827 | 2,355 |
| Tied predicted state, reference selects scalar | 1,297 | 1,327 | 1,383 | 4,007 |
| Reference selects shared state and scalar | 1,767 | 1,776 | 1,835 | 5,378 |
| Reference selects state, separate scalars | 1,771 | 1,776 | 1,838 | 5,385 |

Removing the label ties or the mask gave the same maximum as separate scalars. Of 2,633 linked groups, 1,648 had all addresses matched. Independent got 510 entire groups right and Tied got 543, against a reference ceiling of 1,644. The observed tradeoff between entire groups and individual requests motivates a [direct test of joint prediction](joint-occurrences.md). The seven-hit ceiling cost is 0.13% of 5,385, meeting the screen together with zero forced losses. Reference access makes these ceilings diagnostic only. They say nothing about contours or unobserved designs.

With the [tied files](tied-bundles-results.md) fixed, run `twice scripts/audit_tie_capacity.py "$star" "$paired" "$refs" "${d[1]}"` or replay with `--published`. Receipts begin 225d82b3 and d9e88d08.
