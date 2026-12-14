# Choosing one amount for several gathers

The [grouping test](gather-bindings.md) found common feasible values for most sets of references, yet taking the median of the model's estimates lost correct requests. We now test whether the model's entire predicted distribution supports better choices. The [registered comparison](../reports/daily/2026-12-14.md) uses the same 388 image predictions, 17 empty plans and 0.95 group assignments. These development images have informed several decisions.

## Blind decisions

For a candidate p and predicted receiver length R from the free closure, add the conditional probability of each target bin t satisfying R |p/t − 1| ≤ 3. Both p and t use 129 uniform bins in removed fraction 1 − 1/r. **Single** maximizes this mass separately for each predicted gather. **Joint** maximizes the sum of log masses for one value per group, flooring the masses at 10⁻¹². This treats member evidence as independent, although the inputs come from the same image and backbone. **Sum** maximizes the sum of masses. **Shuffle** applies Joint after permuting the assignments within each design with seed 1212 plus rank. Ties within 10⁻¹² favor the original group median's nearest candidate, then the smaller value. Each variant preserves every generated address, role and side. No reference contributes to these choices.

## Fixed-address scores

Of the 1,706 emitted gathers, 570 have correct correspondence, type and donor on the original closure. The [independent grader](../scripts/score_shared_amounts.py) measures the requests at the reference receiver lengths on that fixed subset. Nonmodal excludes ratios within 10⁻⁶ of 1.1. A whole-program success requires a full match and all independent instructions within tolerance. Empty plans remain failures.

| Decoder | Variables | Correct / 570 | Nonmodal / 480 | Gained | Lost | Whole program / 388 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1,706 | 172 | 82 | 0 | 0 | 41 |
| Group median | 1,019 | 162 | 72 | 10 | 20 | 41 |
| Single | 1,706 | 146 | 69 | 41 | 67 | 39 |
| Joint | 1,019 | 141 | 63 | 40 | 71 | 39 |
| Sum | 1,019 | 143 | 65 | 41 | 70 | 39 |
| Shuffle | 1,019 | 134 | 56 | 32 | 70 | 39 |

The [full scores](../reports/shared_amount_scores.csv) fail the projection screen for both Single and Joint. We retained the original model. Joint improves the count on 19 designs and reduces it on 32 relative to Original. Its mean change is −0.080 hits per design (95% paired bootstrap interval −0.178 to 0.008). Relative to Shuffle the difference is 0.018 (−0.023 to 0.064). The [paired table](../reports/shared_amount_pairs.csv) resamples designs 10,000 times with seed 1212. Its sign tests count improved and worsened designs. Separate gains and losses in the table above count seams.

## Counterfactual receiver lengths

[Replay](../scripts/check_receiver_mass.py) first reproduced every blind decision. Then we changed only R for the 570 eligible addresses to the true receiver length, leaving all other members and roles untouched. The mean absolute receiver error there was 15.385 mm. Single recovered 28 hits and lost 16 for a total of 158. Joint recovered 27 and lost four for 164. Neither reached the original 172.

For each address, rank candidate values by Single's mass using the true receiver. Count the best rank among all candidates that meet the true requirement, allowing ties. All 570 requests have an acceptable grid point. Of the 480 nonmodal gathers, 68 have one in first place, 134 within five and 204 within ten. All 90 modal gathers have an acceptable first choice. Even perfect length information leaves 276 nonmodal requests outside the first ten. This [diagnosis](../reports/receiver_mass.csv) concerns ranking under this criterion. It cannot determine how much information other image features might supply. Columns best, five, ten and peak always describe Single, including when displayed next to Joint.

## Replay

Use the [role and amount paths](role-amount.md#replay), including the five arguments from [panel vectors](panel-vectors.md#reproduction), and the model and archives from [binding](gather-bindings.md#replay). Set U to a new private home directory. Use the same one-thread environment and pilot helper.

```bash
both_stages scripts/decode_shared_amounts.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$Z/draw" "$B/blind" "$U/pred"
both_stages scripts/score_shared_amounts.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$B/grade" "$U/pred" "$U/read"
both_stages scripts/check_receiver_mass.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$U/pred" "$U/read" "$U/known"
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{decode_shared_amounts,shared_amount_tables}.py
```
