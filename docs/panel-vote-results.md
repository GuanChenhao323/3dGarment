# Additional image predictions recover all available clean gains but lose to a distance control on stitch F1

In the [planned follow-up](panel-vote.md), we compared NoEase and Strong using two independent decodes of the same image. We chose NoEase when it agreed with more of their stitched panel pairs. A tie used Strong. No eligibility filter or new inference was applied.

| Choice | NoEase chosen | Safe | Clean | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| NoEase | 500 | 173 | 111 | 89 | .7402 | .7729 |
| Strong | 0 | 180 | 118 | 60 | .7477 | .7694 |
| Both models | 84 | 182 | 119 | 65 | .7460 | .7735 |
| Wrong image | 109 | 180 | 118 | 67 | .7459 | .7706 |
| Distance only | 117 | 182 | 118 | 63 | .7467 | .7752 |
| Geometry alone | 59 | 180 | 118 | 63 | .7465 | .7709 |
| Program alone | 71 | 183 | 119 | 63 | .7466 | .7724 |

Safe requires a complete assignment and valid cuts. Clean adds all independent seam checks. All 500 remain in every row. The two models share an 8B backbone. Geometry abstained on 26 invalid drafts and Program on 32. A further five and three valid drafts respectively had no alternative in their count group for the wrong-image control. [Availability](../reports/vote_availability.csv) and [scores](../reports/vote_scores.csv) include all strata.

## Direction and magnitude

Among the 206 designs whose stitch F1 changed, both models together favored the higher score on 79, the lower on 65 and tied on 62. The corresponding counts for wrong images were 74, 79 and 53. A positive excess of votes does not account for the size of changes. Mean stitch F1 for the primary policy fell .001671 below the distance-only control (95% grouped interval −.008080 to +.004787). This fails the [decision rule](../reports/vote_gate.csv). We stop additional-generator voting. The interval spans zero, so this does not show a reliable advantage for the distance control.

Of the 119 clean designs, eight were gained over NoEase and none lost. This reaches the two-drawing ceiling of 111 original passes plus the eight gains available under Strong. The gain versus NoEase was +1.6 percentage points (95% grouped interval +.61 to +2.76). On 9,522 stable matches, 37 violations were repaired and ten introduced. On 42 unseen multigraphs, the method satisfied its own instructions 30 times, matched all seams once and passed all independent checks zero times. These outcomes measure selected initial drawings with additional inference costs. They establish neither final verification nor a gain from emitting constraints.

[Vote directions](../reports/vote_direction.csv) · [Address changes](../reports/vote_flows.csv) · [Intervals](../reports/vote_effects.csv)

## Reproduction

Use the frozen 8B development directory and the paired training archive from the covariance experiment. Both validation geometry files must have the same digest. The pilot reads the full bank of predictions to assign the count-matched cyclic control. Only the sixteen pilot decisions are sealed at that step.

```bash
python -B scripts/contour_witness.py "$star" "$validation" "$paired" --first
python -B scripts/contour_witness.py "$star" "$validation" "$paired"
python -B scripts/grade_contour_witness.py "$star"
python -B scripts/grade_contour_witness.py "$star" --published
```
