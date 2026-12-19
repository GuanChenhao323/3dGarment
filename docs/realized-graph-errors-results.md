# The model rarely prefers the reference to its own error

[Registered comparison](realized-graph-errors.md) · [Audit](../scripts/audit_realized_graphs.py) · [Overall](../reports/realized_scores.csv) · [Error types](../reports/realized_slices.csv)

On the same 500 development images, we scored the true graph and the one the decoder actually produced. The score sums the local log masses of panel degrees and pair multiplicities, including absences. The two named graphs are supplied for diagnosis. Correctness of the original prediction was checked separately up to graph isomorphism, so a different choice of names alone did not constitute an error.

| Typed seed | Graph errors | Roster | Partners | Multiplicity | True score higher | With counterpart | Assignment | Rotation | Nearest on same anchors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1212 | 192 | 112 | 65 | 15 | 7 | 67 | 74.25% | 41.72% | 77.92% |
| 1214 | 185 | 110 | 61 | 14 | 7 | 72 | 73.03% | 48.60% | 77.10% |
| 1215 | 187 | 110 | 61 | 16 | 6 | 67 | 71.21% | 46.38% | 78.88% |

These are repeated predictions on the same cohort. Of 564 Typed errors, 20 favored the reference and none tied. There were 32 errors with both totals correct. Only one of those had a development image with exactly the predicted named graph. Among 43 correct anonymous graphs with different named structures, all favored the predicted naming. On novel graphs the reference won zero of 37, 36 and 37 errors.

## What the comparison can identify

The assignment column covers only the cases with a real counterpart in this bank of renders. A counterpart has the exact predicted named panel set, active pairs and multiplicities. If several images qualify we average within the anchor. The nearest control uses the previous [exchange](graph-image-exchange-results.md) on those same anchors, in the same error stratum.

Assignment averaged 72.83% against 45.57% after rotation. The contributions differed. When the panel set was wrong, assignment reached 86.86%, 85.70% and 81.25%. With the right panels and different partners, it reached only 50.00%, 39.47% and 43.86% on 19 eligible errors per fit. That last subset is small and selected by model failure. The results cannot establish ambiguity of the original images.

Neither the 25% preference test nor the 75% assignment test passed. We keep all baseline scores unchanged and [test a separate readout of the frozen image features](graph-ridge.md). In particular, the near-90% partner assignment on alternative reference pairs did not extend to the partner errors with counterparts.

## Replay

Use the [same variables](typed-links-results.md#replay) after the graph exchange. On a new analysis directory run the pilot and full analysis with the first command. For archived work use only the second command.

```bash
twice scripts/audit_realized_graphs.py "${d[@]}" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/audit_realized_graphs.py "${d[@]}" "$star" "$paired" "$refs" --published
```

In the aggregate CSVs, rates are parts per million, with −1 for unavailable comparisons. Each of the first three error slices and the separate equal/unequal partition uses the original prediction. Matched counts include every eligible anchor irrespective of score.
