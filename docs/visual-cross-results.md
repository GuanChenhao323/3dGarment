# S98. Changing visual similarity trades layouts without improving numerical recovery

[Protocol](visual-cross.md) · [All combinations](../reports/visual_cross.csv) · [Paired comparisons](../reports/visual_cross_pairs.csv) · [Seam confusion](../reports/visual_cross_confusion.csv) · [Upper bounds](../reports/visual_cross_limits.csv) · [Decision](../reports/visual_cross_gate.csv)

Product and Mean each recovered **75 complete numerical programs in 500 first predictions**. Each succeeded on four designs the other missed. The difference was 0.00 percentage points, with a descriptive 95% bootstrap interval of −1.10 to 1.15 over 325 reference groups. All proposals returned within the search cap. No alternative met the coordinate screen.

![Crossed layout and instruction results](../paper/visual_cross.svg)

## Independent generation from the same image

Every row below uses one visual comparison for both stages. Cells uses local contrast, darkness and gradient statistics. Vision uses four frozen vision embeddings. Mean averages the channel similarities before fitting, Product multiplies them, and Square squares the average. The latter controls for increased selectivity. Every model uses 10,000 training designs. Search selects first layouts of training-local panel states, then the [S94 conditional reader](adjacent-roles-results.md) supplies commands. The graph score ignores names. Exact boundaries also require the correct cyclic placement of free and sewn edges with flips. All later checks require one consistent mapping.

| Comparison | Graph | Boundary | Type | Direction | Within 3 mm | Within 3 mm on 111 unfamiliar contours | Within 3 mm on 42 unfamiliar graphs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 328 | 188 | 148 | 136 | 75 | 1 | 0 |
| Cells | 269 | 148 | 121 | 116 | 59 | 1 | 1 |
| Vision | 316 | 179 | 141 | 130 | 71 | 1 | 0 |
| Product | 328 | 189 | 146 | 135 | 75 | 2 | 1 |
| Square | 327 | 187 | 144 | 133 | 73 | 1 | 0 |

Product added 11 exact boundaries and lost ten versus Mean. With Product layouts, shifting the reader query by 250 reduced the number of type-complete designs from 146 to 105 and numerical hits from 75 to 70. Cells reached 76 numerical hits on either Mean or Product layouts. These were the highest totals among the 25 aligned combinations. The extra hit with Cells on Mean came without a loss, but it is a single development case among multiple comparisons. No coordinate or verification gain follows from this result.

## Correct layouts supplied separately

On the intended boundaries with strict edge identities, Cells raised type-complete designs from Mean's 305 to 315, gaining 30 and losing 20. The difference was 2.00 percentage points, with interval −0.60 to 4.47. Both reached 135 numerical matches. These inputs already supply the partners and edge positions. The comparison cannot establish autonomous recovery.

Of the 835 seams on which all five [S97](reader-overlap-results.md) readers missed the type, 205 had a correct prediction in at least one new arm. Independent reference choice per seam across both studies raised the number of type-complete designs from 319 to 353, and numerical recovery from 136 to 139. On 42 unfamiliar graphs, 46 of 213 shared type errors were recoverable. Only three additional designs then had every type available, raising the bound from nine to 12. Numerical availability stayed at two. We stop choosing among these scores for this subset. The [stage audit](visual-stages-results.md) localizes the seven extra generated numerical matches achievable through reference selection.

## Reproduction

Use the [S97 setup](reader-overlap-results.md#reproduction). For fresh predictions omit `--published`, then grade with `--first` and again with no flag. The autonomous predictions are sealed before loading validation geometry for the supplied condition. The 128-example kernel check precedes the 10,000-program fit. Both archives reproduce their own 16 pilot cases. Replay using

```bash
"${cpu[@]}" "$s/predict_visual_cross.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_visual_cross.py" "$ft" "$star" "$paired" "$refs" --published
```
