# S88. Smaller gather errors did not yield more complete programs

The [registered reader](deleted-gathers.md) did not reach the coordinate stage. It improved 3 mm gather hits from 105 to 135 of 410 on the direction-matched Old/Old subset. It recovered one complete list and lost one among all 500 designs. The net change was zero percentage points with a descriptive 95% interval from −0.62 to +0.53 points over 10,000 draws of 325 reference groups.

## Aligned visual evidence

We used the same two frozen layouts per image in all seven conditions. The training-only rule permitted changing 2,224 of 2,375 generated gather commands for Old/Old and 2,283 of 2,439 for Pair/Pair. All other commands, contours and partners stayed fixed. The 16 pilot outputs were reproduced in the full 500 before independent grading.

| Prediction | Old/Old complete / 500 | Pair/Pair complete / 500 | Old/Old gather hits / 410 | All gathers / 78 | Mean discrepancy (mm) |
|---|---:|---:|---:|---:|---:|
| Original | 75 | 76 | 105 | 22 | 22.55 |
| Frequency | 74 | 75 | 106 | 21 | 32.94 |
| Point | 75 | 76 | 137 | 22 | 14.18 |
| Direct | 78 | 79 | 136 | 25 | 19.15 |
| Fitted | 76 | 77 | 144 | 23 | 14.31 |
| Deleted | 75 | 76 | 135 | 22 | 15.11 |
| Shift | 74 | 75 | 92 | 21 | 27.35 |

Only the last three columns condition on correct direction and the presence of a gather. They use one correspondence from [S87](receiver-intervention.md), chosen before revealing amounts or lengths. The independent whole-program check can use any consistent cyclic assignment and requires correct ease limits as well. The discrepancy is the implied receiver error at the reference request. It does not measure the displacement of a sewn garment.

Direct gained four and lost one relative to Original on Old/Old. Its +0.60 point difference had a descriptive interval of −0.21 to +1.53 points. Neither it nor another control met the five-design threshold. On 42 unfamiliar graphs, Deleted produced zero complete programs on each generator. We retain the original reader and end the signed error comparison. The next question is whether combinations of these methods could ever close a substantial part of the numerical gap.

## Implementation and replay

For training Gram matrix K let A be the inverse of K + 0.05 I, b = A1 / (1ᵀA1) and P = A − b1ᵀA. The full query weights are w = kᵀP + bᵀ. The estimated log ratio plus transferred signed error for case i is w y + (1 − wᵢ)(P y)ᵢ/Pᵢᵢ. The test suite compares this identity with separate refits and the voting implementation with explicit enumeration.

See [counts](../reports/deleted_gathers.csv), [paired comparisons](../reports/deleted_gathers_pairs.csv) and [decision](../reports/deleted_gathers_gate.csv). Use the [S87 environment](receiver-intervention-results.md#reproduction). For a fresh prediction omit `--published`, then grade with `--first` and again with no flag. To replay all sealed records run

```bash
"${cpu[@]}" "$s/predict_deleted_gathers.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_deleted_gathers.py" "$ft" "$star" "$paired" "$refs" --published
```
