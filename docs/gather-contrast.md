# Do comparisons within one sewing program improve amount prediction?

The [exchange study](assignment-intent.md) found a measurable association between image and gather amount within identical action and role sequences. We tested whether training on these differences improves the final pattern. This is an exploratory comparison on the same 500 development images. Training uses a single seed.

## Paired supervision

For donor length D and ratio r the requested receiver length is D/r. The model predicts u = 1/r from 392 features of the four directed endpoints using a 64-unit SiLU hidden layer and a sigmoid rescaled to [1/3, 1/1.10]. A group fixes the complete action sequence, every relation type and donor direction, and the stitch index. Among 55,096 training gathers from 10,000 designs there are 41,606 groups. We can pair 17,865 gathers with another observation in their group.

For each epoch we randomly cycle the members of each repeated group. Each observation is used once as an anchor and once as a partner. Write e and f for the two inverse-ratio prediction errors and H for smooth L1 with transition width 0.02. The absolute arm uses A = (H(e) + H(f))/2. The within arm uses (A + H((e − f)/√2))/2 on paired rows and A on singletons. The random arm uses the same mixed objective with a single shuffled cycle across the same eligible rows. Chance matches are allowed. All three use the same initialization, ordered batches, AdamW schedule and 18 epochs. The earlier independent model provides a historical comparison with a different loss and architecture.

The fixed projected image decoder generates actions and pairings. We replay its drawing and predicted relation roles before replacing only the predicted amounts. All arms share the 10 mm displacement budget. The checks use independent references and rematch after projection. The separate known-action probe runs after blind predictions have been sealed.

## Known actions and supplied donor direction

| Model | Hits on repeated nonmodal gathers / 164 | MAE (mm) | Hits on all nonmodal gathers / 2,463 | Correct directions / 125 |
|---|---:|---:|---:|---:|
| Earlier independent | 30 | 22.853 | 456 | 99 |
| Absolute | 26 | 23.591 | 445 | 96 |
| Random | 29 | 23.347 | 465 | 96 |
| Within | 29 | 23.193 | 439 | 95 |

A request hits if D times the absolute inverse-ratio error is at most 3 mm. Here D comes from the reference drawing. We exclude 1.10 in the nonmodal subset. With 15 repeated nonmodal program groups the within-minus-absolute difference is +1.83 percentage points (95% cluster bootstrap interval −3.08 to +5.68). Against random it is zero (−4.67 to +3.29). Across all 2,463 nonmodal gathers the latter difference is −1.06 points (−2.16 to +0.08), resampling contributing designs. Intervals use 10,000 paired resamples and are unadjusted.

For same-slot pairs with disjoint 3 mm intervals, predicted differences have the correct sign in 95 of 125 comparisons for within. Their mean absolute size is 0.1171 versus 0.1891 in the references. Pairs reuse designs and include all ratios. These comparisons describe ordering and scale only.

See [known-action results](../reports/gather_contrast_probe_500.csv), [paired changes](../reports/gather_contrast_probe_paired_500.csv) and [direction checks](../reports/gather_contrast_direction_500.csv).

## Generated drawings

The same 500 requests yield 498 usable raw drawings and 167 with complete initial correspondence. All 500 count for T2 and verification. Among 964 matched nonmodal gathers, 711 across 178 designs have the correct predicted type and donor. We hold these 711 seams fixed. For requests D now comes from the initial generated drawing. For realized hits we evaluate the independent rule on both solved lengths at the original correspondence. Invalid outputs receive zero hits. Whole-design verification additionally checks cutting, T2 and the stability of the correspondence.

| Rule | Requests within 3 mm | Realized hits | Both | T2 | Verified | All matched violations | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All equal | — | — | — | 138 | 79 | 1,473 | .71733 | .70915 |
| Predicted roles with fixed 1.10 | 16 | — | — | 158 | 102 | 1,385 | .71786 | .70886 |
| Earlier independent | 122 | 96 | 82 | 158 | 102 | 1,317 | .72022 | .70593 |
| Absolute | 127 | 100 | 84 | 158 | 102 | 1,310 | .72031 | .70140 |
| Random | 139 | 105 | 93 | 159 | 102 | 1,301 | .72039 | .70434 |
| Within | 130 | 107 | 91 | 158 | 102 | 1,301 | .72038 | .70311 |

Dashes denote inapplicable or unmeasured counts. All matched violations use the 8,947 original matches across all relation types. In the eligible subset 67 seams already met tolerance before projection. Within repaired 84 and lost 44, leaving 107 successes. Of its 130 correct requests, 39 failed after projection. Conversely 16 misses ended inside tolerance. Relative to random it gained 19 realized hits and lost 17, a paired difference of +0.28 percentage points (95% design bootstrap interval −1.40 to +1.99). Relative to absolute it gained 18 and lost 11 (+0.98 points, −0.28 to +2.27).

All four learned amounts and fixed 1.10 verified the **same** 102 designs. The 23 additional successes over equality are already present with predicted roles and a constant amount. None of the 57 completely matched designs with a nonmodal gather verified under any of these policies. These results do not justify adopting within-program supervision. The [earlier distributional readout](inverse-gather.md) also had more request hits. Further changes should address simultaneous satisfaction of neighboring seams and the available displacement on generated drawings. Report the reference-feasible subset separately and retain the full denominator.

See [whole-design results](../reports/gather_contrast_500.csv), [paired comparisons](../reports/gather_contrast_paired_500.csv), [seam transitions](../reports/gather_contrast_transfer_500.csv) and [paired seam changes](../reports/gather_contrast_transfer_paired_500.csv). The local paired table resamples contributing designs 10,000 times, recomputing ratios of sums. Positive rate differences favor the listed method. Negative error differences favor it. Rates use parts per million and distances use micrometres. The whole-design table stores total request error, while the transition table stores its mean.

## Reproduction

Use `py`, `Q`, `PAIR`, `REF` and `args` from [projected generation](reachable-vertex.md) and `Rcv` from [receiver training and scoring](receiver.md#reproduction). Choose a fresh private output directory. The full run first checks that the eight-case prefix can be replayed.

```bash
set -e
C="$Q/gather_contrast"
for part in small full; do
  flags=()
  if [[ "$part" == small ]]; then flags=(--small); fi
  d="$C/$part"
  "${py[@]}" scripts/train_gather_contrast.py "${args[@]}" "$d/fit" "${flags[@]}"
  for flag in --first ""; do
    if [[ "$part" == small && -z "$flag" ]]; then continue; fi
    "${py[@]}" scripts/predict_gather_contrast.py "${args[@]}" "$Q/full/decode/blind" "$Rcv/full/fit" "$Rcv/full/draw" "$d/fit" "$d/pred" --workers 2 $flag
    "${py[@]}" scripts/grade_gather_contrast.py "$PAIR" "$REF" "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" --workers 2 $flag
    "${py[@]}" scripts/probe_gather_contrast.py "${args[@]}" "$d/fit" "$d/pred" "$PAIR" "$Rcv/probe" "$d/probe" $flag
    "${py[@]}" scripts/audit_contrast_transfer.py "$Rcv/full/draw" "$Rcv/full/grade" "$d/pred" "$d/grade" "$d/audit" $flag
  done
done
```

The [follow-up projection and feasibility study](seam-trade.md) traces lost requests, tests two blind solver objectives and bounds the whole-design benefit of protecting predicted hits.
