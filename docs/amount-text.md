# Does a design description specify the gather amount?

The [reference intervention](contact-amount.md) gives the early closure an accurate amount at correctly directed, nonmodal gathers. It improves verification by 17 garments. To test whether a description contains useful information about that amount, we fixed the predicted plans, stitch addresses, equality decisions and donor sides. The description can only affect the proposed ratio at an already predicted gather. Neither training labels nor evaluation correspondences are inputs at generation time.

## Development protocol

We reused the project's 10,000 training images and development ranks 113–500. The GCD-MM split differs from this split. The [join](../scripts/encode_amount_text.py) accepts only a unique identifier and an exact normalized path in the snapshot's train or validation list. It excludes test entries, checks for repeated IDs, and queries only the index and descriptive text columns. A heuristic screens for explicit ratios and measurements. The vocabulary omits tokens containing digits. These filters cannot establish that descriptions were authored independently of the pattern program. This experiment tests an optional input on the project split.

Descriptions are available for 7,556 training designs and 337 of 388 development designs. Only 246 and nine respectively include a substring from gather, ruffl or pleat. Missing descriptions receive a zero vector. A training-only vocabulary of up to 2,048 unigrams and bigrams uses binary occurrence with inverse document frequency and unit normalization. See [coverage](../reports/amount_text_coverage.csv).

The [three new readers](../scripts/train_amount_text.py) start with identical parameters and train on the same 55,096 labeled donor examples in the same order. Each combines a directional visual and action feature of length 392 with the text vector. The target is a linearly interpolated distribution over 129 evenly spaced values of 1 − 1/r for ratios r between 1.1 and 3. Training minimizes cross entropy plus five times the integrated squared CDF error. We use AdamW, batch size 256, 18 epochs, seed 1212 and a cosine schedule from 0.003 to 0.0003. The median bin determines the amount.

- Silent uses zeros throughout.
- Caption uses the aligned text when available.
- Shuffled rotates the available training texts by half their count and evaluates on aligned text.
- Shift evaluates the Caption model with the available development texts rotated by half their count.
- Learned reuses the original image reader as context. Its training differs from these controls.

The [blind drawing step](../scripts/draw_amount_text.py) changes ratios on all predicted gathers, even unmatched ones. It applies them during closure and the final projection. The [grader](../scripts/grade_amount_text.py) then uses the original Learned correspondence for all arms. It checks the donor against the independent declaration and evaluates the same 480 correctly directed nonmodal gathers on 130 designs. A raw hit means the difference in requested receiver length D |1/p − 1/t| is at most 3 mm with reference donor length D, predicted ratio p and declared ratio t. A projected hit evaluates the actual solved edge lengths. A missing solution cannot earn a projected hit.

The [07:56 decision rule](../reports/daily/2026-12-14.md) requires gains over Silent in **both** raw hits and verified garments, with evidence that the alignment matters. This is a single-seed development comparison on reused ranks. No part of the reserved 2,000-input comparison was used.

## Result

| Reader | Raw hits / 480 | Mean error (mm) | Projected hits / 480 | Verified / 388 | T2 / 388 | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learned | 86 | 18.465 | 86 | 75 | 126 | .6648 | .6713 |
| Silent | 89 | 17.958 | 97 | 74 | 125 | .6649 | .6724 |
| Caption | 70 | 25.073 | 72 | 75 | 125 | .6630 | .6722 |
| Shuffled | 66 | 26.663 | 73 | 75 | 125 | .6639 | .6688 |
| Shift | 64 | 25.877 | 68 | 74 | 125 | .6630 | .6658 |

Caption fails the raw hit criterion. Compared with Silent it gains two verified designs and loses one. The estimated difference is +0.26 percentage points with a paired 95% interval of −0.52 to +1.29 points. Across all matched seams Caption repairs 41 residuals and introduces 66. Shuffled reaches the same verification total. Relative to Shift, aligned descriptions gain six raw hits but the interval for the mean change spans zero (−0.062 to +0.093 hits per design).

Missing text does not account for the shortfall. On the 415 target seams with available descriptions, Caption hits 55 and Silent hits 86. On the remaining 65, Caption hits 15 and Silent hits three even though both receive zeros there. Their trained weights differ. Shift exactly reproduces Caption on missing descriptions. A comparison restricted to the 76 unseen reference graphs gives 23 versus 15 hits on 97 targets but both verify just one garment.

We retain the original image policy. This study rules out adopting this particular text reader under our decision rule. It cannot resolve whether a richer description or a different encoder can identify the required amount. Even the privileged ratio intervention leaves 251 plans with incomplete correspondence. Improving coverage of the required connections remains a separate priority.

## Replay

Continue from the [role exchange](role-amount.md#replay) with DuckDB 1.4.2 available, the read-only GCD-MM snapshot in MM and a new private output folder T under the home directory. Run the pilots before their respective full stages. Only the encoding stage reads the shared snapshot.

```bash
both scripts/encode_amount_text.py "$PAIR" "$MM" "$T/text"
both scripts/train_amount_text.py "${args[@]}" "$T/text" "$T/models"
both scripts/draw_amount_text.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$T/text" "$T/models" "$Z/draw" "$T/draw" --workers 3
both scripts/grade_amount_text.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$T/draw" "$T/check" --workers 4
cmp "$T/text/all/coverage.csv" reports/amount_text_coverage.csv
for f in scores moves; do cmp "$T/check/all/$f.csv" "reports/amount_text_$f.csv"; done
python -B -m pytest -q -p no:cacheprovider tests/test_{encode,train,grade}_amount_text.py tests/test_amount_text_tables.py
```

The [paired table](../reports/amount_text_moves.csv) uses 10,000 paired percentile resamples of designs, seed 1212. The mean and 95% limits are in millionths of a unit per design. Local hit effects count seams per design. For binary outcomes the effects are differences in proportions. The intervals exclude training variability. The [score table](../reports/amount_text_scores.csv) reports mean raw errors in micrometers and IoU and F1 in millionths.
