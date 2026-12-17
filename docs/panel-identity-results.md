# Relative shape change predicts instability but discards improvements

The [reference-free test](panel-identity.md) selected NoEase on 294 of 500 images. It cut the number of changed stitch assignments but also discarded useful deformations. Both [decision rules](../reports/identity_gate.csv) failed. We stop this selector without tuning the cutoff.

## Warning about panel assignment

| Score | AUROC | Within the same panel count | Changes detected / 208 | False alarms / 292 | F1 losses intercepted / 103 | F1 gains discarded / 103 |
|---|---:|---:|---:|---:|---:|---:|
| Relative change | .824 | .608 | 186 | 108 | 92 | 87 |
| Maximum movement | .759 | .575 | 167 | 127 | 88 | 78 |
| Panel count | .896 | .500 | 190 | 104 | 90 | 93 |

All three rows flag the same number of images. The first uses a fixed cutoff and the controls use the top 294, breaking ties by hashed rank. Of the 60,736 positive-negative comparisons for assignment change, 3,252 contain equal panel counts. Within those comparisons the relative score exceeds .60, but the panel count control performs better overall. [Rank and alert counts](../reports/identity_auc.csv) include half credit for ties.

## Whole-design impact

| Choice | Complete | Safe | Clean | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| NoEase | 181 | 173 | 111 | 89 | .7402 | .7729 |
| Strong | 180 | 180 | 118 | 60 | .7477 | .7694 |
| Relative change | 185 | 177 | 115 | 86 | .7429 | .7740 |
| Maximum movement | 184 | 177 | 113 | 84 | .7425 | .7775 |
| Panel count | 180 | 175 | 115 | 84 | .7431 | .7689 |

Every row includes all 500 initial drawings and uses the previously sealed, independently rematched scores. Safe requires complete matches and passing cuts. Clean adds all directed seam tolerances. Relative gained four clean designs and lost none versus NoEase. Three gains came from incomplete matching and one from length. The difference of +0.8 percentage points has a 95% interval from +0.19 to +1.61 by signed contour group. On 10,148 stable addresses, three length violations were corrected and one introduced. [Scores](../reports/identity_scores.csv) · [Changes](../reports/identity_flows.csv) · [Paired intervals](../reports/identity_effects.csv)

The gate failed on two counts. Mean F1 fell .003449 below the movement control. There was no gain in safe designs on 111 unseen signed contours, where Relative used NoEase 96 times. It used NoEase 41 times on 42 new panel graphs and achieved zero clean designs. The score signals complexity and instability more readily than it identifies the intended panel. The next comparison uses additional image-conditioned predictions to test the direction of the change.

```bash
python -B scripts/panel_identity.py "$star" --first
python -B scripts/panel_identity.py "$star"
python -B scripts/grade_panel_identity.py "$star"
python -B scripts/grade_panel_identity.py "$star" --published
```
