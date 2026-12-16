# Can a stored constraint screen a proposed edit?

The [frozen protocol](panel-edit-screen.md) calls for screening size changes on the same generated parent. Among 500 generated patterns, 115 passed the independent starting checks. The other 385 provide no verified starting point. The 115 span 55 exact reference graphs and supplied 2,432 proposed panel edits. Of those edits, 555 preserved all reference operations at 3 mm. None failed the cut check. The correspondence is inherited from the parent.

| Policy | Correct approvals | False approvals | Passing edits rejected | Mean error per parent |
|---|---:|---:|---:|---:|
| Reject all | 0 | 0 | 555 | 26.36% |
| Accept if cuttable | 555 | 1,877 | 0 | 73.64% |
| Preserve observed ratios | 513 | 11 | 42 | 1.99% |
| Separate | 513 | 0 | 42 | 1.65% |
| Lookup | 544 | 25 | 11 | 1.34% |
| Lookup with fixed cap | 544 | 58 | 11 | 2.58% |
| Measured | 542 | 20 | 13 | 1.30% |
| Histogram | 529 | 6 | 26 | 1.27% |
| Ease count | 528 | 7 | 27 | 1.36% |
| Categorical | 542 | 19 | 13 | 1.28% |
| Interval | 544 | 19 | 11 | 1.22% |

[Counts](../reports/panel_screen_scores.csv) and [paired intervals](../reports/panel_screen_pairs.csv) report raw edit totals and parent-weighted error fractions. The program comparisons share predicted gathers. Proportional uses only measured parent lengths.

## Decision

Interval admitted 31 additional correct proposals compared with Separate. It also admitted 19 incorrect ones. Thirteen parents improved in total error and 13 worsened. Taking one mean per parent, the difference in error was −0.42 percentage points (95% paired interval −1.36 to +0.41, graph-cluster interval −1.52 to +0.43). The false approval fraction increased by 0.74 points (graph interval +0.23 to +1.38). The mean error difference against Ease count was −0.13 points (graph interval −0.71 to +0.37).

The prespecified test failed against all three required comparators. Keep the original Separate screen for automatic decisions in this development setting. Zero observed false approvals on these verified parents does not guarantee safety. The study tests changes in panel dimensions at known stitch addresses. It says nothing about draped fit and does not validate approval on a new population.

## Why the model admitted bad edits

Replaying every disputed edit and comparing the failing instructions at the same addresses explains all 19 false approvals by Interval. Five relaxed an equality, seven reversed the side carrying ease, and seven predicted too large an allowance on the correct side. For the 11 false rejections, two omitted the permission, five reversed the side, three missed the amount and one had both a side and an amount error. Each edit counts once even if multiple stitches fail. [Attribution](../reports/panel_screen_causes.csv) uses the original local lengths, signs and reference assignments.

## Reproduction

Use the same private root and frozen design lists as in the [instruction study](joint-ease-results.md). Run the first two commands only when building a new archive. All scripts use a single CPU thread in the research environment.

```bash
screen=(python -B scripts/screen_panel_edits.py "$root" "$paired" "$refs")
"${screen[@]}" --first
"${screen[@]}"
"${screen[@]}" --published
python -B scripts/explain_panel_screen.py "$root" --published
```
