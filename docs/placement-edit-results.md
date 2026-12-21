# A correct initial drawing can carry an incorrect permission

**We retain the training mode as the comparison policy for accepting edits.** On identical drawings selected and projected with the mode, the predicted list admitted two more useful edits in total but introduced six false approvals. The [development rule](placement-edits.md) required fewer errors without increasing false approvals. The result qualifies the [S31 finding](shape-execution-results.md) that some correctly predicted commands already hold on the original coordinates.

## Primary comparison

Of 500 scheduled images, 90 had independently verified mode drawings. The remaining 410 lack a valid starting point for this experiment. For every stitched panel we increased and decreased each span by 5% with at most 10 mm of vertex displacement. The 1,812 attempts included two cut failures and no zero spans. The original independent requests under the fixed correspondence allowed 250 proposals. A decision covers every stitch in the design. No solver moves other panels after the edit.

| Decision policy | Correct approvals | False approvals | Missed edits | Mean error per parent |
|---|---:|---:|---:|---:|
| Predicted requests | 242 | 6 | 8 | 0.83% |
| Training mode | 240 | 0 | 10 | 1.06% |
| Equality | 159 | 0 | 91 | 6.58% |
| Predicted with ease removed | 188 | 0 | 62 | 4.70% |
| Predicted with ease reversed | 188 | 2 | 62 | 4.79% |
| Measured length ratios | 181 | 259 | 69 | 19.86% |

Against the mode, prediction gained eight correct approvals and lost six. Its error fell for six parents and rose for six. Weighting each parent equally gave a difference of −0.23 percentage points (95% interval −1.49 to +1.04, 36 contour groups). Counting individual edits instead gave 14 errors against ten. These summaries weight designs with many stitched panels differently. Neither supports switching policies.

## Which permissions changed?

On the 11 drawings that gained a full program by changing the list alone on the modal selection, 152 proposals yielded seven additional valid approvals and no additional errors. This subgroup uses reference knowledge. We cannot identify it from self-satisfaction. The six false approvals came from six other parents, all satisfying their own predicted requests before the edit. The six lost valid approvals came from one further parent whose drawing already violated the predictions.

A [post hoc audit](../experiments/structure/audit_placement_edits.py) repeated the six false approvals. They shared one contour group. Counting every violation on each attempted edit yielded 26 seam violations, including 11 with the wrong ease amount, six with the wrong donor, and nine where the reference required equality. The prediction allowed ease in all 26 and the mode rejected all 26 using equality. These are repeated observations across edits. Their concentration limits generalization. A check of the initial residual alone would have retained all six false approvals. A useful next control would require independent evidence for both donor and allowance before relaxing equality.

## Sensitivity to the starting drawing

| Selection and projection | Verified parents out of 500 | Attempts | Reference allows | False approvals, predicted / mode | Misses, predicted / mode |
|---|---:|---:|---:|---:|---:|
| Mode | 90 | 1,812 | 250 | 6 / 0 | 8 / 10 |
| Equality | 79 | 1,668 | 269 | 5 / 3 | 13 / 47 |
| Predicted | 89 | 1,804 | 262 | 1 / 0 | 2 / 40 |

The last two cohorts show fewer missed edits under prediction and still more false approvals. The sets of parents overlap and change with verification. Only comparisons within each row use the same edits and coordinates. None measures drape, fit or the possibility of redrafting the rest of the garment.

[Counts](../reports/placement_edits.csv) · [Paired differences](../reports/placement_edit_pairs.csv) · [Transitions](../reports/placement_edit_changes.csv) · [Decision](../reports/placement_edit_gate.csv)

## Reproduction

Use the [S31 private archives and environment](shape-execution-results.md#reproduction). The primary evaluation at d622cc3f produced pilot 6bde3c53 and full receipt 5ed0663f. The diagnostic at 10ec9cdc verifies the parent records, recomputes the four aggregate tables and replays the additional false approvals. To start a fresh private stage, run the first command with `--first` in place of `--published` and then without either flag.

```bash
"${cpu[@]}" experiments/structure/placement_edits.py "$star" "$paired" "$refs" --published
"${cpu[@]}" experiments/structure/audit_placement_edits.py "$star" "$paired" "$refs"
```
