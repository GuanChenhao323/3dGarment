# S463. From a simulated gather response to a generated drawing

The [registered test](gather-drawings.md) follows the [same 500 images and frozen queries](one-gather-results.md) into Coupled. All supplies one rounded answer to every predicted variable gather. Tied restricts sharing to positions consistently associated in training. Both are privileged diagnostics. There are 154 responses. The original predictor determines all stitch partners and directions. A missing or declined question must leave the drawing, solution and scores unchanged.

## Reading the comparisons

The first letter selects the program used to draw the coordinates. The second selects the requests given to the endpoint solver. H uses Height. A uses the single response and frozen destinations. HA and HH share an identical starting geometry. AA and HA send the same requests to projection but start from separately generated coordinates. AH applies the old requests to the new drawing. Projection allows 10 mm of L1 displacement per endpoint relative to its own starting drawing. This limit does not bound the distance between two generator outputs.

An independent geometric assignment transfers target declarations to generated stitches. It can differ from S462's named-edge check. Verified requires complete initial correspondence, the seam and cutting checks and stable directed correspondence after rematching. Joint additionally requires correct instructions and compliance with the issued requests. The T2 column uses the original unmatched-seam fallback. These are development comparisons and leave the [reserved test](reserved-e1.md) unchanged.


## From a response to a complete pattern

All is the original primary policy and Tied the prespecified secondary policy. Denominators include all 500 designs. Each arm generated and projected 500 patterns. All 346 unanswered cases exactly reproduced HH. The [full scores](../reports/one_gather_draw_scores.csv) include the initial drawings and reproduce HH, training mode and equality from S324.

| Policy | Use | Complete map | Correct program | Self pass | Verified | Joint | T2 | Cut failures | IoU | Stitch F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Neither | HH | 196 | 96 | 477 | 103 | 96 | 164 | 86 | .74357 | .76192 |
| All | HA | 196 | 101 | 377 | 103 | 96 | 166 | 83 | .74330 | .76206 |
| All | AH | 197 | 96 | 379 | 103 | 96 | 164 | 86 | .74149 | .76846 |
| All | AA | 197 | 102 | 475 | 109 | 102 | 172 | 87 | .74303 | .76147 |
| Tied | HA | 196 | 99 | 410 | 104 | 97 | 167 | 84 | .74363 | .76668 |
| Tied | AH | 194 | 96 | 412 | 103 | 96 | 164 | 84 | .74328 | .76213 |
| Tied | AA | 194 | 100 | 476 | 107 | 100 | 169 | 86 | .74425 | .76052 |

With All at both stages, eight designs gained Joint success and two lost it relative to HH (+1.20 percentage points, paired 95% interval 0.00 to +2.57). Three new cutting failures outweighed two repairs. Both outcomes prevent a recommendation under the [registered decision](../reports/one_gather_draw_decision.csv). Using All at projection alone gained two and lost two (0.00 points, −0.79 to +0.78).

Tied at both stages gained four and lost none (+0.80 points, +0.19 to +1.68). This secondary comparison passed its criteria for further downstream study. Two new cutting failures offset two repairs. IoU rose by .000686 and stitch F1 fell by .001397. With Tied at projection alone the gain was one with no losses (+0.20 points, 0.00 to +0.65). Intervals use 10,000 paired resamples of 325 contour groups. The [paired table](../reports/one_gather_draw_pairs.csv) reports each policy against its controls. The comparisons do not establish that one policy is superior to the other.

## Did the same designs benefit?

All had [15 newly correct named programs](one-gather-results.md), of which eight passed jointly with AA. The remaining seven lacked complete geometric correspondence. With HA only two of the 15 passed, eight lacked correspondence and five failed verification after recovering the commands. One of the two Joint losses under All also lost its correct named program. The other failed the named check both before and after.

Of six new named programs for Tied, four passed jointly with AA and the other two lacked correspondence. One passed with HA. Three of the four AA gains had unchanged initial correspondence. Two of the four retained or improved both IoU and stitch F1. Two gains were on unfamiliar contours, raising that count from five to seven of 111. Neither AA policy passed jointly on any of the 42 unfamiliar graphs. See the [named transitions](../reports/one_gather_trace.csv) and [correspondence splits](../reports/one_gather_draw_changes.csv).

## When to use the answer

Compared with HA, AA gained six Joint successes for All (+1.20 points, +0.39 to +2.18) and three for Tied (+0.60 points, 0.00 to +1.38), without losses. Both added cutting failures on balance. For Tied, stitch F1 also fell by .006156 relative to HA. Neither passes the separate [timing criteria](../reports/one_gather_draw_gate.csv). Keep the original image model.

The [drawing transitions](../reports/one_gather_draw_maps.csv) include 93 changes of initial assignment for All and 65 for Tied. Peak displacement between the two initial drawings exceeded 10 mm on 138 and 110 designs respectively. The largest values were 510.929 and 128.886 mm. The two generations can therefore differ substantially even though each subsequent projection respected its 10 mm budget. This rules out interpreting the score gain as the result of a small local edit.

## Reproduction

Use the [S324 inputs](count-conditioned-drawings-results.md#reproduction), [one-thread environment and paths](sewn-spacing-replay.md) and the [run_stage function](repeated-presence-results.md#reproduction) on the research server. Retain the S462 questions and response archive. Each command runs the first eight with replay before the 500 and replay. The trace checks the case hashes and links the geometric results back to the named-edge interventions.

```bash
DRAW=3e648368dcafd0cf728265c64ae286484e92559e581894953cc765ac5d9c2c60
GRADE=11f44024703d2bfaf716cda8fe8e7ffb2699a63bca03e828cd8c33bfad6e7577
run_stage experiments.structure.draw_gather_answer "$ft" "$data" "$serial" "$plain" "$relations" "$receiver/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star" "$paired"
run_stage experiments.structure.grade_gather_answer "$star" "$paired" "$refs" "$DRAW"
python -B -m experiments.structure.trace_gather_answer "$star" "$GRADE"
python -B -m experiments.structure.trace_gather_answer "$star" "$GRADE" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_gather_answer.py tests/test_gather_answer_tables.py
python -B paper/plot_one_gather.py
```

Protocol 10127450. The first drawing entry at 222110b1 encountered a protected December archive before writing any case. The dedicated output name at 1b00fdaa preserved that study. Independent scoring 8b92bc54, descriptive trace 9eba65c4. The independent [replay](../experiments/structure/replay_gather_answer.py) at e021ba95 reconstructed all 500 grades and six private tables. The released tables at e673cb49 were checked against the sealed grades. Per-image outputs and identifiers remain in the private server archive.
