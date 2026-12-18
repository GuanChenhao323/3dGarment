# How much can an ease permission change on the same pattern?

When [directly constructing lengths](program-edge-balance-results.md), drawing zero excess at an ease stitch often satisfied the independent geometry test. The [counterfactual experiment](program-ease-edits.md) asks a different question. On exactly the same parent and proposed edit, does knowing which side may carry excess help decide whether a change can be made without correction?

## Primary comparison

Of 500 scheduled designs, 59 Program drawings passed independent verification after an equality-only projection. The starting solver used neither the stored instructions nor the training lookup. The remaining 441 did not provide parents for this comparison. Each policy received identical proposals, using four small edits per stitched panel. The verifier used the original independent declarations and fixed correspondence. The 888 attempts included 28 directions with zero vertex span and one cutting failure, blocked for every policy. The independent check allowed 242 edits.

| Policy | Correct approvals | False approvals | Missed edits | Mean error per parent |
|---|---:|---:|---:|---:|
| Emitted, remove ease permissions | 199 | 0 | 43 | 5.93% |
| Emitted, reverse ease direction | 201 | 8 | 41 | 6.43% |
| Emitted | 234 | 11 | 8 | 2.01% |
| Procedure | 234 | 9 | 8 | 2.01% |
| Prior | 234 | 11 | 8 | 2.01% |
| Preserve measured length ratios | 212 | 81 | 30 | 12.85% |

Adding the stored ease instructions allowed 35 additional correct proposals across 16 parents and incorrectly approved eleven across eight parents. Total error improved on 14 parents and worsened on six. The mean paired error change was −3.92 percentage points, with a 95% bootstrap interval of −6.64 to −1.34 by parent and −8.33 to −0.65 by the 21 distinct named stitch graphs. False approvals rose from zero to a mean of 1.17%. This failed the rule requiring no increase in false approvals. Excluding the 28 unavailable attempts from the within-parent denominators gave 2.12% instead of 2.01% error for Emitted and 5.97% instead of 5.93% without ease permissions.

Emitted and Procedure have the same parent-weighted error to the reported precision, even though raw totals differ by two. Relative to Procedure, Emitted improved on two parents and worsened on three. The paired 95% interval for the difference ranged from −0.85 to +0.74 percentage points by parent and −0.93 to +0.89 by graph. Emitted passed the comparison against the proportional control. This supports recording more than the measured ratio on this cohort. It gives no advantage over a training lookup.

## Dependence on the parent

When the solver itself used Emitted, 76 verified parents supplied 1,232 attempts. Switching on the emitted ease permissions at screening time added 103 correct and ten incorrect approvals. For the 73 verified Procedure parents the corresponding numbers were 97 and ten among 1,160 attempts. These groups overlap and depend on the solver. They cannot be pooled or used to infer the effect of changing the solver.

The [pilot amendment](program-ease-edits.md#pilot-amendment-before-the-expanded-run) records an issue with curved panels. Nonzero outline extent does not guarantee nonzero vertex span. We do not claim a fit improvement, a successful repair or a physical manufacturing result from a passed edit screen.

## Reproduction

Reuse the [Prior archive](program-number-results.md#reproduction). Run the following command with `--first`, then without flags and then with `--published`. The first eight inputs have no eligible parents. The pilot includes a separate replay of the first eligible parent of each projection. The completed study uses the private `ease_edits_v2` directory. The incomplete first pilot never produced a full estimate.

```bash
nice -n19 "$py" -B scripts/program_ease_edits.py "$Validation" "$Draw" "$Peers"
```

[All policies](../reports/program_ease_edit_scores.csv) · [Paired changes](../reports/program_ease_edit_pairs.csv) · [Additional approvals](../reports/program_ease_edit_extras.csv) · [Decision checks](../reports/program_ease_edit_gate.csv)

Rates and paired differences in the CSV files use parts per million. Positive differences mean more errors. The parent and grouped intervals each use 10,000 resamples with seed 1212. The same proposal can never become invalid under the predicted residual solely by replacing an equality with a nonnegative ease allowance. The script checks this inclusion for all three stored programs.
