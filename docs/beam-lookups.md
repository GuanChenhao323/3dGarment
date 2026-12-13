# Can a stitch table recover the five beam gains?

Yes. All three training tables verify exactly the same 23 garments as the learned predictor. Each includes all five gains over equality. The learned predictor still reduces the number of individual seams over tolerance.

## Controlled comparison

We reused the global width-eight [contact-order search](contact-proposals.md). This is a development comparison on 112 internal images with repeated use of these cases. It is separate from the earlier [500-image Plain analysis](action-lookup.md). The formal 2,000 were held out. The [daily entry at 07:04](../reports/daily/2026-12-14.md) records the comparison before projection.

Each input keeps the selected generated actions, pairs and free-closure coordinates. The [blind stage](../scripts/project_contact_tables.py) builds Exact, Local and Backoff from 10,000 cached training programs. [Keys and voting](action-lookup.md#what-the-rule-reader-knows) are unchanged. Backoff uses the full action string when available and local neighborhoods otherwise. Both the equality and learned steps have to reproduce their archived solutions before scoring. The motion budget is 10 mm per vertex in L1 for this final projection. Tight interior targeting is enabled for programs containing non-equality instructions. Seven empty generations stay in the denominator.

The [independent stage](../scripts/grade_contact_tables.py) holds the initial seam addresses fixed when checking directed residuals above 3 mm. Whole-garment verification also requires complete initial matching, no cutting failure, stable rematching and the independent T2 check. A diagnostic replaces the predicted rule at every initially matched address with its reference declaration, including ease, preserving the learned rule elsewhere. This accesses reference information. Only 43 drawings have full correspondence. It gives one solver outcome with privileged inputs, without guaranteeing optimal verification.

## What changed

| Final projection | Verified / 112 | Over tolerance / 1,810 | Mean panel IoU | Mean stitch F1 |
|---|---:|---:|---:|---:|
| Equality (post) | 18 | 329 | 0.6783 | 0.6854 |
| Learned (fixed) | 23 | 278 | 0.6792 | 0.6873 |
| Exact | 23 | 301 | 0.6778 | 0.6818 |
| Local | 23 | 316 | 0.6770 | 0.6845 |
| Backoff | 23 | 295 | 0.6783 | 0.6836 |
| Matched declarations, diagnostic | 26 | 224 | 0.6814 | 0.6798 |

Relative to Backoff the learned program repairs 49 errors and introduces 32. The respective counts are 29 and 23 for equality, 9 and 1 for ease, 0 and 0 for gathers at 1.1, and 11 and 8 for other gathers. These are reference categories. Neighboring edges can move together, so an improved ease seam does not establish correct prediction of an ease instruction. The [paired seam counts](../reports/beam_lookup_moves.csv) refer to clustered observations within garments.

Among 43 fully matched drawings, the learned program and Backoff each verify 18 of 23 with no gathers, all five having only 1.1 gathers, and zero of 15 with at least one other gather ratio. The five gains are the five 1.1 cases. Substitution adds three in the last group. Of 18 target graphs unseen under the unsigned training key, only one achieves complete matching. None verifies under any arm.

With matched declarations, the [first failure](../reports/beam_lookup_scores.csv) is empty generation for seven designs, incomplete matching for 62 and residual error for 17. For the latter 17 we minimize the maximum motion needed to enforce all declared seams jointly at 3 mm tolerance. The [linear program](../scripts/free_boundary_lengths.py) allows unstitched straight edges to turn, fixes stitched directions, preserves curve shapes up to scale and enforces contour closure. Fourteen require more than 10 mm in this parameterization. Three fit the linear constraints. Feasibility alone does not ensure a valid cut or a stable match. Allowing different curves or rotations can change these conclusions.

The current evidence supports a local effect of the learned projection. Whole-garment gains on this set can be recovered from generated actions and simple training statistics. We retain Backoff in future comparisons and prioritize complete correspondence and feasible initial geometry alongside rule accuracy.

## Replay

After [contact replay](contact-proposals.md#replay), use a fresh private directory under the home directory. The same helper runs eight cases and then reuses those cases in the full pass.

```bash
both scripts/project_contact_tables.py "${args[1]}" "$Q/full" "$Q/draw" "$Q/tables"
both scripts/grade_contact_tables.py "$PAIR" "$REF" "$Q/draw" "$Q/geometry" "$Q/rank_grade" "$Q/tables" "$Q/table_grade" --workers 4
cmp "$Q/table_grade/all/scores.csv" reports/beam_lookup_scores.csv
cmp "$Q/table_grade/all/moves.csv" reports/beam_lookup_moves.csv
```

The support rows overlap. Seen and unseen partition all designs. Complete and incomplete partition valid drawings. The three gather strata partition complete drawings. Gains selects learned wins over equality. In the score file, gain and loss columns compare the indicated row to the named control. LP counts apply only to the diagnostic with complete correspondence and residual failure.

## Follow-up on the 17 residual failures

The [replay](../scripts/replay_beam_limits.py) separates obstacles at the same 10 mm radius. Ten of the 14 outside the budget fail even a relaxed test that allows each seam edge to move independently and rotate while retaining its length-to-chord ratio. None first fails at the tighter individual edge test. The other four require a joint test to expose the conflict. Compatible individual intervals do not establish a compatible closed drawing. These are conditional bounds for the specified geometry model.

For the three inside the budget, the minimum-radius drawing satisfies the linear residual check within 0.000001 mm numerical tolerance on reconstruction. One has a cutting failure. The [last control](../reports/beam_lookup_limits.csv) retries those three from the original drawing using the existing 2.99 mm optimization target for every seam, with the usual strict 3 mm evaluation. One verifies, one has a cutting failure and one retains three seam violations. The three were selected after scoring and use correct declarations. We leave all primary scores unchanged. In the table, only the inside row receives reconstruction and margin checks.

```bash
both scripts/replay_beam_limits.py "$PAIR" "$REF" "$Q/draw" "$Q/table_grade" "$Q/limits"
cmp "$Q/limits/all/limits.csv" reports/beam_lookup_limits.csv
```
