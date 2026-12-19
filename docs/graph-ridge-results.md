# An independent linear score lost to voting on the generated graphs

[Protocol](graph-ridge.md) · [Selection](../scripts/select_graph_ridge.py) · [Evaluation](../scripts/grade_graph_ridge.py) · [Checks](../tests/test_graph_ridge.py)

We used the same nine whole plans per image. The selector chose a complete plan before evaluation, including its instructions. It could not draw a missing candidate. At 330 correct graphs out of 500, voting on the named panel sets and stitch multiplicities outperformed the linear readout by 18. The improvement over the first fit did not extend to a higher number of complete named instruction programs.

## Blind choice

Training used 10,000 images and 826 indicator targets drawn from panel degrees and stitch multiplicities. The features were the same 1,440 standardized image channels supplied to the planner. The ridge penalty was 9,998.836. No validation labels entered the fit. Voting picks the most common named graph among the nine, then takes its first occurrence in the fixed ordering. Repeated votes are correlated. This comparison holds the candidate bank fixed across selectors. The first plan alone requires only one fit.

| Policy | Graph / 500 | Gains / losses vs first | Oriented | Signed contour | Named rules | Graph / 111 unseen | Graph / 42 novel |
|---|---:|---:|---:|---:|---:|---:|---:|
| First Typed | 308 | 0 / 0 | 296 | 180 | 72 | 29 | 5 |
| Plurality | 330 | 30 / 8 | 311 | 189 | 72 | 35 | 8 |
| Training mean | 303 | 24 / 29 | 292 | 177 | 70 | 24 | 3 |
| Rotated image | 307 | 26 / 27 | 294 | 175 | 69 | 25 | 4 |
| Ridge | 312 | 25 / 21 | 299 | 182 | 70 | 27 | 1 |
| Reference-assisted best per metric | 380 | 72 / 0 | 366 | 243 | 85 | 49 | 11 |

[All paired counts](../reports/ridgegraph_scores.csv). The final row may choose different plans for each metric. No plan in this nine-candidate bank passed the full named instruction check on any of the 42 novel graphs. This concerns the exact named addresses and these fixed readers. It does not test geometric reassignment, or designs outside a component library. The 42 are included in the 111 and the 500.

## Do the image features distinguish the actual confusions?

After sealing choices we supplied each true graph alongside the wrong graph produced by a given fit. In the [counterpart comparison](realized-graph-errors-results.md) a second image has the predicted named graph as its reference. Both images must individually choose their own graph. Each anchor receives equal weight irrespective of the number of counterparts.

| Typed seed | Wrong graphs | Ridge prefers truth | Rotated prefers truth | Matched errors | Both correct, original | Both correct, ridge | Both correct, rotated |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1212 | 192 | 56 | 71 | 67 | 4.48% | 6.97% | 8.29% |
| 1214 | 185 | 56 | 66 | 72 | 5.56% | 13.19% | 7.48% |
| 1215 | 187 | 60 | 70 | 67 | 0.75% | 14.35% | 6.36% |

[Diagnostic scores](../reports/ridgegraph_diagnostic.csv). Both-correct rates averaged 3.59%, 11.50% and 7.38% respectively. The independent readout often disagreed with the original winner, but replacing its image by an unrelated one made it prefer the reference more frequently on these selected errors. Neither the blind selection test nor the ten-point conditional improvement test passed.

## Decision

Keep voting as a comparison. Do not integrate the ridge score in the solver. Test a different feature source for resolving the observed confusions. For the novel designs, improving instruction recovery also requires changing which proposals or instructions are generated. Even a selector with the answer could not pass that check. These development diagnostics do not change E1.

## Replay

Start after the [realized graph diagnostic](realized-graph-errors-results.md) using the [original variables and twice function](typed-links-results.md#replay). On a new study output directory run the selection and grading stages in this order.

```bash
twice scripts/select_graph_ridge.py "${d[@]}" "$star" "$paired"
twice scripts/grade_graph_ridge.py "$star" "$paired" "$refs"
```

To verify an existing archive, refit the linear readout, compare all decisions, and check the grades and published tables.

```bash
nice -n19 "$py" -B scripts/select_graph_ridge.py "${d[@]}" "$star" "$paired" --replay
nice -n19 "$py" -B scripts/grade_graph_ridge.py "$star" "$paired" "$refs" --published
```
