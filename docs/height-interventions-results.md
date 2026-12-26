# S247. Supplying correct sewing commands helped only on familiar contours

[Protocol](height-interventions.md) · [Reproduction](height-intervention-replay.md) · [Starting errors](../reports/height_intervention_cases.csv) · [All policies](../reports/height_intervention_scores.csv) · [Paired effects](../reports/height_intervention_pairs.csv) · [Decision](../reports/height_intervention_gate.csv)

**Reference-assisted experiment.** The generator saw a development image and selected its own panels, sewn edges and coordinates. We supplied reference instructions only during this diagnostic and only on the 189 designs with complete initial matches. The other 311 retained their generated outputs and failures. The independent check uses the original geometric assignment and rematches after projection. The [autonomous comparison](height-drawings-results.md) remains unchanged.

## How much did coordinate changes contribute?

We replaced every command by its exact declaration on matched designs. Attaching those commands to the already projected output increased joint passes from 78 to 83. Executing them from the raw coordinates increased that count to **104**. Execution added 21 passes with no losses over attachment, a difference of 4.2 percentage points (95% interval 1.58 to 7.35). Compared with the original generated commands, the full procedure gained 26 and lost none (+5.2 points, 2.36 to 8.39). We resampled 325 reference contour groups 10,000 times with seed 1212. This intervention measures the value of correct requests on those drawings. It does not demonstrate that image inference can recover the requests.

| Policy | Entire command set | Joint | Verified | T2 | Cutting failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | — | — | 0 | 0 | 81 | .746837 | .766135 |
| Original | 96 | 78 | 83 | 111 | 73 | .744510 | .769274 |
| Attach exact list | 189 | 83 | 83 | 111 | 73 | .744510 | .769274 |
| Repair role sites | 120 | 88 | 93 | 119 | 73 | .744750 | .769045 |
| Repair amount sites | 143 | 91 | 93 | 119 | 73 | .744810 | .769691 |
| Repair both sets | 189 | 104 | 104 | 128 | 73 | .745061 | .769462 |
| Execute exact list | 189 | 104 | 104 | 128 | 73 | .745053 | .769462 |

The exact list reduced IoU by 0.001784 and increased F1 by 0.003327 relative to raw, within the registered development margins on the means. With the same 10 mm motion cap it repaired 4,759 initial seam errors and introduced 49. Original repaired 4,612 and introduced 85. Both counts use all matched seams, including those on unchanged incomplete designs. Rematching after the exact intervention lost 464 matches and reassigned 287. There were no generation rejections, instruction rejections or solver errors. Of the 189 designs with complete assignments, 106 met all directed requirements, 105 also passed cutting and 104 passed verification.

## Does one kind of error dominate?

We marked a wrong operation type or donor as a role error and supplied the whole command at that site, including its number. An amount error requires an already correct type and side but exceeds 3 mm on the independent receiver. Both replaces only these two sets. Exact also replaces values already within tolerance. The two policies produced identical joint outcomes, with a slight difference in mean IoU.

| Starting condition | Designs | Role sites | Amount sites | Joint originally | Joint with attachment | Joint with exact execution |
|---|---:|---:|---:|---:|---:|---:|
| Incomplete match | 311 | — | — | 0 | 0 | 0 |
| All commands within tolerance | 96 | 0 | 0 | 78 | 78 | 78 |
| Role sites only | 24 | 104 | 0 | 0 | 2 | 10 |
| Amount sites only | 47 | 0 | 203 | 0 | 3 | 13 |
| Both error types | 22 | 65 | 66 | 0 | 0 | 3 |

Repairing role sites alone added 10 passes (+2.0 points, 0.42 to 4.01). Repairing amount sites alone added 13 (+2.6 points, 1.04 to 4.23). Their difference was −0.6 points (−2.71 to 1.59). The joint interaction was three designs (+0.6 points, 0.00 to 1.25). All three came from the 22 designs with both kinds of errors. These comparisons support addressing both error types. They provide little evidence for prioritizing only one.

## Unfamiliar contours

Of 111 unfamiliar contours, 104 were missing a complete initial correspondence. Of the seven remaining designs, four had correct commands and three needed both repairs. No design passed all directed length requirements after exact execution. Just one of the 42 new panel graphs received an intervention. It needed one role and 13 amount changes. The zero joint count on this group cannot show whether a new solver would suffice because the intervention reached so few drawings.

First-eight and full Height receipts start with `d872cf923305fe77` and `af1e2106d8742ee8`. The Direct control uses independently generated drawings and requires its own completed grade.
