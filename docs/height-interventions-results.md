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

First-eight and full Height receipts start with `d872cf923305fe77` and `af1e2106d8742ee8`.

## Transfer to Direct with training lookup

[Direct scores](../reports/direct_intervention_scores.csv) · [Categories](../reports/direct_intervention_cases.csv) · [Paired changes](../reports/direct_intervention_pairs.csv) · [Decision](../reports/direct_intervention_gate.csv)

We repeated the intervention on the [Direct planner's own drawings](height-supervision-drawings.md). Direct trained only on layout and retrieved its command list after decoding. The same independent matching rule admitted 192 of 500 drawings. The other 308 retained their original failures. Before intervention, 93 lists were correct, 53 had only role errors, 22 had only amount errors and 24 had both. Role and amount errors occur on different distributions of drawings here and in Height.

| Joint passes on the same 500 images | Original | Attach | Role | Amount | Both | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Height, predicted | 78 | 83 | 88 | 91 | 104 | 104 |
| Direct, lookup | 75 | 86 | 92 | 82 | 102 | 102 |

On Direct, changing only the command list on the existing projection gained 11 joint passes. Executing exact instructions gained another 16 (+3.2 points over attachment, 95% interval 1.30 to 5.35). Relative to the original output, exact execution gained 27 with no losses (+5.4 points, 2.13 to 9.36). The extra role intervention gains over amount repair were uncertain (+2.0 points, −0.95 to +6.20). Correcting both sets gave three additional passes beyond their sum, all on mixed errors. In both planners the exact and both policies passed the same designs.

Exact execution on Direct reduced mean IoU from 0.747146 raw to 0.745385 and increased stitch F1 from 0.766288 to 0.769987. Cutting failures fell from 78 raw to 72, one more than with the original projection. T2 increased from 107 under lookup to 123 under exact execution. Corrected and newly broken seam counts moved from 4,665 and 112 to 4,787 and 73 respectively. Rematching lost 424 matches and reassigned 274.

On the 111 unfamiliar contours Direct had ten complete initial assignments. One joint success with lookup rose to two with exact attachment and stayed at two after projection. The 42 new panel graphs again had only one complete match and zero joint successes. The diagnostics support the value of executing correct commands on familiar drawings. They do not show how to infer missing commands or generate unfamiliar connectivity.

The [Direct replay](height-intervention-replay.md#direct-with-instructions-from-the-training-lookup) starts with the sealed S246 score archive. The first-eight and full Direct receipt hashes begin with `9d058c7ede16695c` and `f195def3e20b8831`.
