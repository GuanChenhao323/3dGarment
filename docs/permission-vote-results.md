# Pre-solve length evidence did not reliably select the intended request

**Do not adopt the selector.** On the 111 unfamiliar contours, the number of correct directed requests changed from 151, 144 and 140 to 149, 150 and 145. One seed lost two. The pooled 444 was below 452 for switching every eligible bundle. Length met the other two screen criteria. Independent over-tolerance seams fell from 2,156 to 2,133 and whole-design verifications on 500 rose from 232 to 237 across three fits. Those five additional verifications involved only three distinct designs. The [existing unrestricted interval reader](interval-drawings-results.md) had 253 verifications and 234 joint successes across these same three fits.

| Designs / arm | Bundles changed | Directed correct | Gains / losses | Over 3 mm | Verified | Joint | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 / original | 0 | 1968 | 0 / 0 | 6398 | 232 | 224 | 0.739696 | 0.762689 |
| 500 / length | 266 | 2015 | 65 / 18 | 6300 | 237 | 225 | 0.739805 | 0.762308 |
| 500 / always | 575 | 2032 | 84 / 20 | 6325 | 237 | 225 | 0.739713 | 0.761624 |
| 500 / complement | 309 | 1985 | 19 / 2 | 6415 | 232 | 224 | 0.739628 | 0.761207 |
| 111 / original | 0 | 435 | 0 / 0 | 2156 | 0 | 0 | 0.656924 | 0.592129 |
| 111 / length | 144 | 444 | 21 / 12 | 2133 | 0 | 0 | 0.657025 | 0.594085 |
| 111 / always | 273 | 452 | 29 / 12 | 2154 | 0 | 0 | 0.656867 | 0.590133 |
| 111 / complement | 129 | 443 | 8 / 0 | 2170 | 0 | 0 | 0.656728 | 0.589428 |
| 42 / original | 0 | 136 | 0 / 0 | 1017 | 0 | 0 | 0.642752 | 0.533936 |
| 42 / length | 70 | 129 | 5 / 12 | 1020 | 0 | 0 | 0.643110 | 0.537155 |
| 42 / always | 133 | 129 | 5 / 12 | 1021 | 0 | 0 | 0.642904 | 0.536236 |
| 42 / complement | 63 | 136 | 0 / 0 | 1017 | 0 | 0 | 0.642488 | 0.533125 |

All 1,500 drawings in each arm were valid. There were 11,043 directed reference requests in all, 4,029 on unfamiliar contours and 1,920 on unseen multigraphs. Length reduced newly broken seams relative to the raw drawing from 280 to 250 across all designs. Cutting failures rose from 214 to 215. These shifts include changes in donor and amount when a whole bundle was replaced.

## What can a better selector recover?

On the 111, Length made 10 bundles better and four worse by directed request count, gaining 21 and losing 12 requests. The 12 losses all came from **one design** among the 42 unseen graphs. The 21 gains came from four designs. Two additional beneficial bundles left to Complement would have gained eight requests with no losses. This decomposition is retrospective. Picking the better of both vectors separately for each eligible bundle could achieve at most 435 + 29 = 464 correct directed requests on the fixed matches.

For complete programs sum the positive bundle differences per drawing. Equality positions are invariant, so this gives an attainable maximum number of correct requests before solving. A complete program also requires all stitches matched. The [bound check](../scripts/bound_permission_vote.py) checks this against every arm and counts distinct designs. It does not grant a new assignment or guarantee feasibility after solving.

| Designs | Complete matches | Original full requests | Best possible full requests | Distinct designs with best full requests |
|---|---:|---:|---:|---:|
| 500 | 549 | 283 | 287 | 102 |
| 111 | 14 | 9 | 10 | 4 |
| 42 | 0 | 0 | 0 | 0 |

On the 111, only seven distinct designs ever attained complete initial correspondence. A perfect choice adds at most one full program across 333 evaluations. The next intervention should target the geometry and pairing generated upstream. A correct graph under relabeling alone does not ensure complete matching on the drawing.

## Design and replay

[Protocol](permission-vote.md) · [Totals](../reports/permit_scores.csv) · [Paired changes](../reports/permit_changes.csv) · [Blind generation](../scripts/draw_permission_vote.py) · [Independent rematch](../scripts/grade_permission_vote.py) · [Aggregation](../scripts/report_permission_vote.py)

The choice uses two trained predictors on the same generated panel pairs. A bundle becomes eligible only when the equality positions agree and the two predictors disagree about at least one directed type. Length takes the second predictor's entire vector if it reduces total excess residual over 3 mm on the unsolved drawing by more than 3 mm. Complement takes the other eligible bundles. Always takes both groups. This partition is additive for commands on the initial matches. The projected coordinates are coupled, so it need not be additive for verification.

Every cohort uses the same designs for all three fits. The two smaller cohorts overlap with the 500. The tables pool observations without treating them as independent. The reference count includes every directed stitch, even when no generated match exists. Type, side and 3 mm request are nested. Verification also tests complete correspondence, rematching, cut geometry and independent residuals. Joint additionally requires correct requests and compliance with the emitted program. CSV distance, IoU and F1 fields are sums over designs in micrometres and parts per million, respectively. Divide by n for means. The peak field is a maximum in micrometres. In the changes table, gains on t1_fail mean *more* cutting failures.

Use the [interval drawing prerequisites](interval-drawings-results.md#reproduction) and run each line with `--first` before the full invocation. Keep the order below.

```sh
nice -n19 "$py" -B scripts/draw_permission_vote.py "$star"
nice -n19 "$py" -B scripts/grade_permission_vote.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/report_permission_vote.py "$star" "$paired" "$refs"
```

To recompute an existing archive use `--replay` for generation and verification and `--published` on the report. The report checks the archived full prediction digest. Pilot receipts start a92ae948, f5f8a7b8 and 20a02826. Full receipts start 44c58b94, 25e4646f and a24e1ab1. Run `nice -n19 "$py" -B scripts/bound_permission_vote.py "$star"` after the report to reproduce the ceilings and design counts.
