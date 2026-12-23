# S84. Separating which panels are available from which assembly wins

[Protocol](ring-cross.md) · [Nine policies](../reports/ring_cross.csv) · [Best possible first-output selection](../reports/ring_cross_union.csv) · [Decision](../reports/ring_cross_gate.csv)

The three banks contain the local panel options selected in [S83](ring-credit-results.md). Old scores exact matches. Plain rewards adjacent contacts without an operation label in either overlap term. Pair uses adjacent contacts with and without the directed operation. The final command readout is identical once an assembly is chosen. Plain still inherits a typed anchor. Each method starts from the same image and receives no reference at inference.

We vary the final scoring rule within a row and the proposal bank within a column. Every diagonal must reproduce its previous predictions, scores and support witnesses. The [all-image](../reports/ring_cross_pairs_all.csv), [unfamiliar-contour](../reports/ring_cross_pairs_unseen.csv) and [unfamiliar-graph](../reports/ring_cross_pairs_novel.csv) comparisons use matched inputs and resample reference groups. Each table contains all 36 policy pairs and nine metrics.

## Results on 500 development inputs

Each cell gives the number of first outputs with an exact discrete contour, followed by the number also recovering all numerical commands. The availability column is a separate reference-assisted bound on exact contours.

| Proposal bank | Available | Old score | Plain score | Pair score |
|---|---:|---:|---:|---:|
| Old | 319 | 187 / 75 | 189 / 75 | 187 / 75 |
| Plain | 347 | 187 / 75 | 188 / 75 | 189 / 76 |
| Pair | 345 | 187 / 75 | 188 / 75 | 189 / 76 |

The prespecified Plain bank with Old scoring added 42 available contours and removed 14, a net improvement of 5.6 percentage points (descriptive 95% group bootstrap interval +2.64 to +9.03). Only four of the 500 selected plans changed. No first-output contour success or numerical program success changed on any image. The Pair bank with the same score also changed four plans, with no changes in either success indicator.

Changing both the bank and score to Pair corrected 22 first contours and lost 20. Of the 22 gains, 20 were already feasible with the original bank. All 20 losses remained feasible in the new bank. This is consistent with a change in which assemblies win. The two newly feasible gains were necessary contributions from the proposal change. The primary comparison failed and no crossed method was advanced to coordinates.

## Limit of switching among the nine policies

Even with a separate reference-informed choice for each input, at most 212 first outputs would recover an exact contour and 80 would recover all numerical instructions, up from 187 and 75 under Old/Old. The numerical upper bound is **exactly** the five-hit improvement threshold. Achieving it would require retaining every baseline numerical success and finding all five additional ones. No fixed policy exceeded 76.

For the 42 unfamiliar graphs, 16 correct contours were possible somewhere in the three banks. Among the nine actual first outputs per image, only three designs had an exact contour, two had an exact contour with the required directions, and none recovered every numerical instruction. Even a perfect selector over those nine first outputs cannot solve the unfamiliar numerical cases. This ceiling does not cover lower-ranked feasible assemblies, alternative numerical readouts, or other generators.

We stop changing the local proposal banks. A more informative next comparison should test the availability of the directed operations and numerical commands on reachable assemblies. It should use the same image-conditioned readout and a separate reference-only bound. The answer determines whether to learn a new assembly score, improve the command readout or change both.

## Reproduction

Start with the [S83 predictions and verified scores](ring-credit-results.md#reproduction). The first command regenerates both diagonal and crossed predictions, comparing them with the sealed files. The second recomputes first-choice and first-four results as well as the complete matrix of paired changes. For a fresh run remove `--published` during prediction, then grade with `--first` and again without a flag.

```bash
"${cpu[@]}" "$s/ring_cross.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_ring_cross.py" "$ft" "$star" "$paired" "$refs" --published
```
