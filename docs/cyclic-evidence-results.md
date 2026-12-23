# S81. Image evidence affects the choice on a fixed local bank

[Protocol](cyclic-evidence.md) · [Totals](../reports/cyclic_evidence.csv) · [Paired changes](../reports/cyclic_evidence_pairs.csv) · [Witness comparisons](../reports/cyclic_evidence_gaps.csv) · [Decision](../reports/cyclic_evidence_gate.csv)

Old is the [S79 Balanced](boundary-beam-results.md) image-only generator. In the first four rows of the table, every method has the same panels available. The objective image is either the current one or the one 250 positions away. The anchor, allocation, topology constraints and post-selection command readout still use the original inputs. Cycle pools regression weights for training-local states with the same cyclic boundary including free positions and seam ordinals. Rebuild applies the new scores earlier, during allocation as well as final selection.

| Scoring rule | Supported / 500 | First graph | First exact contour | First direction | First amount | First exact / 42 unfamiliar graphs |
|---|---:|---:|---:|---:|---:|---:|
| Old | 319 | 315 | 187 | 138 | 75 | 1 |
| Old shifted | 319 | 203 | 86 | 69 | 50 | 0 |
| Cycle | 319 | 316 | 180 | 130 | 71 | 0 |
| Cycle shifted | 319 | 204 | 87 | 69 | 47 | 0 |
| Rebuild | 316 | 314 | 180 | 130 | 71 | 0 |

With Old, using the correct image for scoring recovered 116 exact contours and lost 15 relative to Shift. The difference was 20.2 percentage points, with a descriptive 95% interval of 14.68 to 25.31 across 325 design groups. The conditional test shows that image information still matters after the proposals are fixed. It cannot measure the full contribution of the image because the proposals already depend on it.

Cycle gained 16 contours and lost 23 relative to Old. Its −1.4 point difference had an interval of −3.95 to +1.08. The first numerical program gained once and regressed five times. Rebuild supported eight of 42 unfamiliar targets and placed none first. Neither intervention passed its decision rule. We keep Old. These scores refer to discrete boundary and instruction recovery before any projection or simulation.

## Why can a reachable target lose?

For each of the 132 reachable Old failures we used the same independently found S79 assignment and the actual winning assembly. No witness tied the winner. In 91 pairs both occupied exactly the same named slots. Summing the difference separately over slots present on both sides and those present on only one side, the witness lost on shared slots alone in 93 cases, exclusive slots alone in eight and both in 31. Among 552 differing slot choices the witness scored higher on 84 and lower on 468.

Compared with the shifted objective, the true image improved the witness margin on 34 pairs and reduced it on 98. The winner in every such pair was selected using that very image and the sample consists exclusively of failures. This comparison is selection-biased by construction. It does not contradict the improvement measured on all 500 inputs. Cycle put the fixed witness ahead of the original winner in 16 pairs. Another candidate could still win. A single witness need not be the best correct assembly.

## Reproduction

Start with the [S79 environment and sealed receipts](boundary-beam-results.md#reproduction). For a fresh prediction run omit `--published` on the first line. Grade once with `--first` and then with no flag. For replay use

```bash
"${cpu[@]}" "$s/cyclic_evidence.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_cyclic_evidence.py" "$ft" "$star" "$paired" "$refs" --published
```
