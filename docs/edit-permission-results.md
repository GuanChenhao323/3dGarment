# Using predicted allowance distributions for a specific edit

The [predeclared development rule](edit-permission.md) keeps the original Separate approvals. When a proposed size change violates an equal-length request, it queries the probability that the predicted donor and allowance jointly cover the new lengths. Across all such requests, the sum of unsupported mass must be at most 0.05. This number is a model score. We have no calibration guarantee.

The first [point estimate test](panel-edit-screen-results.md) motivated this follow-up on the same 115 verified parents from 500 generated patterns. The 2,432 proposals include 555 allowed by the reference. Each model makes the same gather decisions. A rejection of an allowed proposal is a miss.

| Screen | Correct approvals | False approvals | Misses | Mean error per parent |
|---|---:|---:|---:|---:|
| Separate | 513 | 0 | 42 | 1.65% |
| Interval point estimate | 544 | 19 | 11 | 1.22% |
| Interval direction alone | 530 | 7 | 25 | 1.36% |
| Interval direction and amount | 529 | 0 | 26 | 1.10% |
| Categorical direction and amount | 529 | 0 | 26 | 1.10% |
| Measured direction and amount | 529 | 4 | 26 | 1.45% |
| Histogram direction and amount | 522 | 0 | 33 | 1.33% |
| Ease count direction and amount | 522 | 0 | 33 | 1.33% |

[All thresholds](../reports/edit_support_scores.csv) · [paired differences](../reports/edit_support_pairs.csv) · [independent graph counts](../reports/edit_support_signs.csv)

The two prespecified bootstrap checks passed. Mean error fell by 0.54 percentage points against Separate (95% paired interval −1.25 to −0.05, graph interval −1.35 to −0.05) and by 0.23 against Ease count (−0.49 to −0.03, graph interval −0.53 to −0.03). Direction alone admitted seven additional invalid edits and one valid edit. The measured model without frequency matching admitted four invalid edits, with a total error interval reaching zero relative to Interval. At 0.01 Interval recovered just five extra valid proposals over Separate. At 0.20 it reproduced every decision from 0.05.

## Why the result remains provisional

All 16 gains over Separate occurred in **four parents with four different reference graphs**. The largest contributed six. Only four of 55 graphs also differed from Ease count. A supplemental exact two-sided sign test on non-tied graph means gives p = .125 for each comparison. It asks how often the direction favors the method across graphs. A percentile bootstrap on means can exclude zero even with so few non-tied graphs when every nonzero observation favors one method. We retain this screen for follow-up on new structures. The evidence remains too sparse to claim reliable out-of-sample improvement. Categorical reproduced all Interval decisions, so these results give no support for the extra training loss.

## Reproduction

Use the [same private inputs](joint-ease-results.md) and sealed panel screen. The first script uses only image features, generated actions, frozen model parameters and predicted rules. The grader checks the frozen per-edit point decisions before computing new outcomes.

```bash
cpu=(nice -n19 "$py" -B)
predict=(scripts/predict_edit_mass.py "$features" "$data" "$serial" "$plain" "$relations" "$trained" "$histogram" "$ease_count" "$root")
"${cpu[@]}" "${predict[@]}" --first
"${cpu[@]}" "${predict[@]}"
"${cpu[@]}" scripts/grade_edit_support.py "$root" --first
"${cpu[@]}" scripts/grade_edit_support.py "$root"
for check in grade_edit_support audit_edit_support
do
  "${cpu[@]}" "scripts/$check.py" "$root" --published
done
```
