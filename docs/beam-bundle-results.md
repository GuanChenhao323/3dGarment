# S80. Recovering vacant panel positions does little for the first prediction

[Protocol](beam-bundle.md) · [Totals](../reports/beam_bundle.csv) · [Paired comparisons](../reports/beam_bundle_pairs.csv) · [Decision](../reports/beam_bundle_gate.csv)

Both variants reserve all the [Balanced](boundary-beam-results.md) panels that survived pruning. Refill adds one panel if its contacts are already supported. Bundle can reserve multiple new panels together. A reciprocal option is necessary for a seam but cannot certify that one complete layout satisfies all seams together. We checked that every earlier state remained present and reran the independent witness search for all 500 inputs.

| Allocation | Retained panels | Supported contours | In first four | First exact | First numerical program | Support on 42 unfamiliar graphs |
|---|---:|---:|---:|---:|---:|---:|
| Balanced | 10,887 | 319 | 234 | 187 | 75 | 8 |
| Refill | 11,758 | 324 | 233 | 187 | 75 | 9 |
| Bundle | 11,967 | 323 | 233 | 187 | 75 | 8 |

Bundle used 1,080 of 1,705 vacant positions and added four supported contours. The gain was 0.80 percentage points with a descriptive 95% group bootstrap interval of 0.18 to 1.72 points. All four gains occurred on familiar graphs. Refill used 871 places and added five supported contours. Neither method changed a single first-output success indicator for graph, contour, direction or numerical program. The best four lost one exact contour and one numerical program with each allocation. Expanding a set can displace an earlier candidate in the first four even if the correct layout remains feasible.

There were no empty lists, search caps or unresolved witnesses. The number of short lists fell from 32 to 23 with Refill and 21 with Bundle. Among the 42 unfamiliar graphs, Bundle retained 278 additional local options but still supported only eight exact contours. Both variants recovered one exact first contour and no complete first numerical program on those inputs. The advance condition failed. We stop filling spare positions.

Two separate obstacles remain in Balanced. For 34 of 42 unfamiliar graphs no assignment within the retained alphabet matches the contour. Of the eight reachable targets, seven lose to a different first output. The score for a complete assignment sums panel evidence, so a poor ranking may reflect the image signal, the decomposition of that score or both. A useful next test would measure whether a correct local configuration wins against the incompatible alternatives when the input image changes, using training-only evidence and the same fixed allocation. The support findings alone do not establish that better geometric execution can recover these designs.

## Reproduction

Use the [S79 environment and receipts](boundary-beam-results.md#reproduction). Omit `--published` from the first command to make fresh predictions. For a fresh evaluation run the second with `--first` then without a flag. The evaluator repeats the S79 baseline, including its reference-only witnesses.

```bash
"${cpu[@]}" "$s/beam_bundle.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_beam_bundle.py" "$ft" "$star" "$paired" "$refs" --published
```
