# Can the network predict which gather amounts will meet a 3 mm tolerance?

The [error decomposition](amount-quantiles.md) found that the solver executed 479 of 480 requests on correctly predicted nonmodal donors, yet only 86 passed against the reference on the same geometry. We test whether changing the training signal, adding a direct path from the render, or supplying the correct seam graph can close that gap.

## Matched predictors

The [training script](../scripts/train_amount_hits.py) fits four models to 55,096 gathers in 10,000 training designs. Each gets the same 392 features from the ordered endpoints predicted under the training actions. A second branch receives 1,440 values. **Edge** repeats the standardized endpoint features and truncates them to that width. **Cells** uses a 12 × 12 grid from the same image, with darkness, local contrast and eight unsigned gradient bins per cell. It uses the [saved descriptors](../scripts/mate_image_features.py) and checks each block's ordered image digest. Both branches retain visual information through the original generator. Equal parameter counts do not imply equal input rank.

The two branches map to 96 and 32 features. After concatenation, SiLU and a 64-unit hidden layer with SiLU, the network predicts 129 logits on a uniform grid of removed fractions u = 1 − 1/r, with ratios between 1.1 and 3.

- **Law** interpolates each target onto neighboring bins, minimizing cross entropy plus five times the mean squared difference of the cumulative distributions scaled by the fraction range. The decoder uses the median. [Imani et al.](https://www.jmlr.org/papers/v27/24-0260.html) study the broader idea of histogram cross entropy for regression.
- **Hit** gives a bin a positive label if D |u − uₜ| ≤ 3 mm. D is the training donor length computed from the target contour by the existing [curve length routine](../scripts/train_receiver.py), and uₜ comes from the program declaration. The decoder selects the highest logit after training with binary cross entropy over all bins. The model never receives the true D as an input. All-negative targets remain in the loss. They occur at 232 of 55,096 donors, even with ratios in range.
- **Shift** uses the frozen Cells weights with the preceding image in the direct branch, wrapping within the 388 designs. The endpoints, original feature path, actions and donor roles are unchanged.

All fits start from seed 1212. Each uses 18 epochs of the same ordered batches of 256 gathers, 3,888 AdamW updates, gradient clipping at 1 and cosine decay from .003 to .0003. The first 128 training designs have a separate two-epoch pilot.

## What the comparison holds fixed

[Generation](../scripts/draw_amount_hits.py) starts with the same width-eight search and selected plan as the [role study](role-amount.md). We retain ranks 113–500, including 17 failed generations. Each policy sees the original generated image features, free panel vectors, stitches and predicted donor sides. We change the amounts at **all** predicted gathers, recompute closure and apply the final 10 mm per-vertex L1 projection from each policy's own closed geometry. Reference addresses and declarations are absent from inference.

The [grader](../scripts/grade_amount_hits.py) independently matches each closed drawing, tests the directed requirements, checks cuts and rematches after solving. T2 can pass with partial correspondence. Strict adds complete nonempty matching, and verification further requires directed success, valid cutting geometry and stable rematching. Another diagnostic pins the original 648 nonmodal matched gathers, including incomplete designs. Raw requests require correct direction and Dᵣ |1/p − 1/t| ≤ 3 mm, with reference donor length Dᵣ, prediction p and declaration t. All policies identify the same 480 correct directions on 130 designs. Projected hits use the actual solved lengths. The [registration](../reports/daily/2026-12-14.md) requires gains on both requests and verification for the training change. A replacement must also beat the historical learned policy.



## Development results

Each row in the [drawing scores](../reports/amount_hits_results.csv) includes the same 388 designs. The 371 valid generations all complete the numerical pipeline. Complete counts designs with complete correspondence. Verified adds the independent checks above. The last two columns count hits after projection, first on the 480 correctly directed donors, then on all 648 pinned gathers. The raw count and mean absolute error use the 480.

| Policy | Complete | T2 | Strict | Verified | Exact verified | IoU | Pair F1 | Raw hits | MAE mm | Post 480 | Post 648 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical learned | 120 | 126 | 77 | 75 | 50 | .664795 | .671297 | 86 | 18.465 | 86 | 89 |
| Edge Law | 120 | 124 | 74 | 73 | 50 | .664757 | .672444 | 86 | 18.486 | 90 | 93 |
| Cells Law | 118 | 127 | 78 | 76 | 51 | .664684 | .670399 | 98 | 16.478 | 101 | 104 |
| Edge Hit | 119 | 127 | 77 | 76 | 51 | .663116 | .668292 | 93 | 23.640 | 98 | 101 |
| Cells Hit | 118 | 128 | 78 | 76 | 50 | .663651 | .668807 | 75 | 22.347 | 79 | 82 |
| Shift Law | 120 | 126 | 75 | 73 | 50 | .662890 | .668584 | 38 | 37.786 | 39 | 42 |
| Shift Hit | 118 | 126 | 76 | 75 | 51 | .663411 | .672097 | 57 | 38.173 | 53 | 56 |

**The registered training change failed.** With the direct image branch, Hit lost 23 raw hits relative to Law. The [paired difference](../reports/amount_hits_cluster.csv) was −4.79 percentage points (95% bootstrap interval by design −11.65 to +2.16). Mean absolute error increased by 5.869 mm (2.288 to 9.885). Verification [gained one design and lost one](../reports/amount_hits_paired.csv). With repeated endpoint features, Hit gained seven raw hits and three verified designs over Edge Law, while increasing mean absolute error by 5.154 mm. The effect depends on the features and metric.

**Image alignment matters for this predictor.** Cells Law gained 60 raw hits over Shift Law (+12.50 points, 5.18 to 19.78). Its advantage over Edge Law was smaller and uncertain (+2.50 points, −5.36 to 10.57). Shifting creates inconsistent inputs, so this control alone cannot establish the benefit of adding the image branch. Cells Law gained three verified designs over each of these controls. Against the historical policy the gain was just one design (+0.26 points, 0 to 0.77, paired p = 1), with two fewer complete matches and slightly lower F1. These comparisons share a development set and a single training seed.

Cells Law verified 3 of 238 designs with a nonmodal gather, compared with 2 for the historical policy. All seven policies verified 1 of 76 designs with unseen graphs. Only Cells Law produced a clean drawing in the [36-design invariant subset](../reports/amount_hits_invariant.csv), with one success. We retain the historical comparator and treat Cells Law as a candidate for further study. No garment-level improvement is established.

## Why changing the decoder is insufficient

The [readout diagnostic](../reports/amount_hits_readouts.csv) holds the 480 addresses fixed. For Law we sum the predicted mass within 3 mm of the selected bin using the initial generated donor length. For Hit we take the sigmoid at the chosen bin. We measure outcomes using the reference length. This difference in lengths can contribute to the discrepancy between predicted and observed probabilities.

| Decision | Predicted hit rate | Observed | Brier score | Hits |
|---|---:|---:|---:|---:|
| Edge Law median | 20.51% | 17.92% | .1265 | 86 |
| Cells Law median | 45.73% | 20.42% | .2669 | 98 |
| Cells Hit | 36.77% | 15.63% | .1893 | 75 |

Selecting the bin with the most probability mass inside its tolerance window gives 87 hits for Cells and 99 for Edge. Taking the mode gives 90 and 91. Cells Hit trails the Cells window by 2.50 points (−8.29 to 3.53). On 90 correctly directed gathers with the common ratio 1.1, all medians and Hit decisions succeed and each window rule gets 77. These alternate decisions were scored before closure. They supply no additional verification counts.

![Confidence and masking results](../paper/amount_hits.svg)

## Supplying actions and regularizing the image branch

In a [diagnostic with supplied actions](../reports/amount_hits_actions.csv), the model receives the correct anonymous structure, pairings and donor sides. The backbone still predicts endpoints. Target coordinates and ratios remain hidden from the predictor. We evaluate the first 388 training designs in sample and the 388 development designs. Each column counts correctly requested nonmodal gathers.

| Predictor | Train, 2,053 | Development, 1,930 | Matched generated actions, 480 | Matched supplied actions, 480 |
|---|---:|---:|---:|---:|
| Edge Law | 516 | 404 | 86 | 86 |
| Cells Law | 1,047 | 405 | 98 | 86 |
| Edge Hit | 559 | 415 | 93 | 99 |
| Cells Hit | 924 | 403 | 75 | 71 |

On the same selected donor addresses, supplying actions [gains eight and loses twenty](../reports/amount_hits_action_pairs.csv) for Cells Law (−2.50 points, −5.02 to −0.22). This subset already requires a matched seam with the right predicted direction. We cannot extrapolate the effect to unmatched seams. The training advantage of Cells Law over Edge Law largely disappears on development even with correct structure.

We therefore [trained two more Law predictors](../scripts/train_amount_mask.py) with identical initialization, batches and schedules. During training each example loses either all ten features of a cell together or each scalar independently with probability .5. Retained values double. Inference uses all features. We recorded blind decisions before the supplied-action evaluation.

| Mask | Train hits | Supplied development hits | Blind hits | Blind MAE mm |
|---|---:|---:|---:|---:|
| None | 1,047 | 405 | 98 | 16.478 |
| Cell | 744 | 441 | 95 | 15.823 |
| Scalar | 752 | 421 | 94 | 16.354 |

[Cell masking](../reports/amount_hits_mask.csv) increased supplied-action hits by 1.87 points (−1.62 to 5.34) and reduced mean error by 2.426 mm (0.646 to 4.216). With generated actions the [paired effects](../reports/amount_hits_mask_pairs.csv) were −0.63 points (−8.88 to 7.86) and −0.655 mm (−3.052 to 1.680). The registered gate required both more blind hits and lower blind error, plus more supplied-action hits. We stopped before any new solves.

The next comparison should test the paired generators on the same prompts, including all rejected generations. This study reused a single generated plan per design. It leaves the benefit of generating executable relations jointly with free contours unresolved. The reserved 2,000 inputs remain untouched.

## Replay

Use the [role exchange setup](role-amount.md#replay), the [structural bounds](contour-audit.md#replay) and the [cell descriptor directory](spatial-ratio.md) CELL. Let B be a fresh study directory below the home directory. The shared argument array ends with the relations directory. Keep individual designs, images, probabilities and weights private.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
brun() {
    "$PY" -B "$@" --first
    "$PY" -B "$@"
}
brun scripts/train_amount_hits.py "${args[@]}" "$CELL" "$B/fit"
brun scripts/draw_amount_hits.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$CELL" "$B/fit" "$Z/draw" "$B/draw" --workers 3
brun scripts/grade_amount_hits.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$B/draw" "$V/bounds" "$B/grade" --workers 3
brun scripts/read_amount_hits.py "${args[@]}" "$CELL" "$B/fit" "$Z/draw" "$B/draw" "$B/decisions"
brun scripts/score_amount_hits.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$B/draw" "$B/decisions" "$B/readouts"
brun scripts/probe_amount_actions.py "${args[@]}" "$CELL" "$B/fit" "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$B/readouts" "$B/probe"
brun scripts/train_amount_mask.py "${args[@]}" "$CELL" "$B/fit" "$B/masked"
brun scripts/probe_amount_mask.py "${args[@]}" "$CELL" "$B/fit" "$B/masked" "$Z/draw" "$B/decisions" "$PAIR" "$REF" "$Z/graded" "$B/readouts" "$B/check"
for f in results paired invariant; do cmp "$B/grade/all/$f.csv" "reports/amount_hits_$f.csv"; done
for f in readouts cluster; do cmp "$B/readouts/all/$f.csv" "reports/amount_hits_$f.csv"; done
for f in actions action_pairs; do cmp "$B/probe/all/$f.csv" "reports/amount_hits_$f.csv"; done
for f in mask mask_pairs; do cmp "$B/check/all/$f.csv" "reports/amount_hits_$f.csv"; done
"$PY" -B scripts/plot_amount_hits.py
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{amount_hits,amount_mask,amount_hit_tables}.py
```

The original grading process exited after rank 328. We validated all 216 existing rows against the original protocol and input hashes, then ran the same assessor on the outstanding 172 designs and rebuilt the tables from all 388 in order. A fresh run uses the regular commands above.
