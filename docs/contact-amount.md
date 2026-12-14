# When should the generator use gather amounts?

We intervene on the [learned early policy](role-amount.md) at development ranks 113–500. We hold its selected graph, edge vectors and initial correspondence fixed. Of 388 garments, 17 lack a completed plan, 251 have incomplete correspondence and 120 have complete correspondence. All remain in the overall denominator. The checker evaluates directed residuals at the original addresses and independently rematches the final drawing. A verified design needs complete nonempty initial correspondence, no directed residual above 3 mm, acceptable cuts, a stable successful rematch and a T2 pass.

## Reference interventions

These diagnostic arms have access to program declarations. They cannot serve as blind generation baselines. At 480 matched gathers on 130 designs, the learned reader identifies the correct donor and the declared ratio differs from 1.1 by more than 0.000001. Late replaces only those ratios for the final projection. Early also uses them during polygon closure. All gathers supplies presence, direction and ratio for every matched stitch, treating ease as equality. Declared retains that closure and uses every matched declaration in projection. All arms retain the learned rules on unmatched stitches.

| Intervention | Target errors after projection | All directed errors | T2 | Verified | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 394 | 679 | 126 | 75 | .6648 | .6713 |
| Late | 117 | 401 | 147 | 87 | .6645 | .6693 |
| Early | 2 | 287 | 161 | 92 | .6646 | .6677 |
| All gathers | 2 | 9 | 190 | 107 | .6652 | .6599 |
| Declared | 2 | 9 | 190 | 107 | .6652 | .6601 |

Late gains 12 verified designs and loses none against Learned. Early gains another five against Late, correcting 115 residuals and introducing one outside the targets. All gathers gains 15 more but stitch F1 falls. Declared gives no additional verified designs in this experiment. The comparison with Learned isolates the potential value of accurate instructions on the same selected plans. It leaves open whether those amounts can be inferred at test time.

The 10 mm cap applies only to the **final projection**. Early changes the starting drawing on 130 designs, by over 10 mm on 68, reaching 63.824 mm. All gathers changes it by over 10 mm on 137, reaching 272.943 mm. Only Late compares corrections under a common initial drawing and cap with Learned.

## Why early closure helps

Only 39 of the 238 reference designs containing a nonmodal gather have complete initial correspondence. For each starting drawing we minimize the displacement radius needed to meet all matched declarations simultaneously in the linear model with fixed constrained-edge directions and free turning on eligible edges. This calculation omits the subsequent cut and rematch tests.

| Starting drawing | Feasible within 10 mm out of 39 | Verified out of 39 | Verified with correct roles out of 25 | Also exact signed graph out of 17 |
|---|---:|---:|---:|---:|
| Learned | 19 | 2 | 2 | 0 |
| Late | 19 | 14 | 14 | 9 |
| Early | 28 | 19 | 19 | 12 |
| All gathers | 37 | 28 | 19 | 12 |
| Declared | 37 | 28 | 19 | 12 |

The last two columns condition on the original predictions. Even on exact graphs with correct donors, the amount can prevent verification. Across all 388 inputs, 107 verified garments under privileged instructions still leave most designs unresolved. The next [blind experiment](amount-text.md) tests a source of amount information.

## Replay

Continue from [role and amount replay](role-amount.md#replay) with a new private directory P. The script checks the pilot, model, input and per-design hashes and reuses the archived learned projections.

```bash
both scripts/intervene_contact_amount.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$P/out" --workers 4
for f in scores moves; do cmp "$P/out/all/$f.csv" "reports/contact_amount_$f.csv"; done
python -B -m pytest -q -p no:cacheprovider tests/test_intervene_contact_amount.py tests/test_contact_amount_tables.py
```

[Scores](../reports/contact_amount_scores.csv) include the first failed check. [Paired changes](../reports/contact_amount_moves.csv) count residual repairs and newly introduced errors across valid pairs. The columns for linear feasibility count only the complete nonmodal subset within each row. IoU and F1 use millionths, distances use micrometers.
