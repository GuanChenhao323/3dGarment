# S86. Joint votes from partial training programs

**Retain the original reader.** The [registered test](partial-vote.md) failed. Joint improved complete numerical hits by two on both frozen generators. It also lost 39 net direction hits on Old/Old. Shifting the image or omitting image information produced more complete hits in this sample. This comparison does not establish a benefit from the aligned image.

## Same layouts, different commands

All 500 inputs had a first plan in each generator. The cyclic contour and stitch layout were identical within each comparison. Old/Old recovered 187 contours and Pair/Pair recovered 189. These are discrete matches before drawing or solving. Each column counts entire designs out of 500. A numerical hit also requires a correct contour, kind and direction.

| Reader | Old/Old kind | Direction | Numerical | Pair/Pair kind | Direction | Numerical |
|---|---:|---:|---:|---:|---:|---:|
| Original | 150 | 138 | 75 | 147 | 135 | 76 |
| Joint | 103 | 99 | 77 | 106 | 102 | 78 |
| Marginal | 98 | 92 | 75 | 99 | 93 | 76 |
| Numbers | 150 | 138 | 77 | 147 | 135 | 78 |
| Shift | 114 | 111 | 80 | 117 | 113 | 82 |
| Structure | 108 | 102 | 79 | 110 | 104 | 81 |

Relative to Original, Joint corrected five complete programs and spoiled three on Old/Old. The net change was +0.40 percentage points with a descriptive 95% interval of −0.62 to +1.51 from 10,000 bootstrap draws of 325 reference groups. At the direction stage it corrected nine and spoiled 48, a net −7.80 points with interval −11.07 to −4.68. On Pair/Pair the numerical comparison was seven gains and five losses. Numbers tied Joint on totals with different successes. Neither reader demonstrated the required gain.

## What the objective measured

Joint improved the weighted simultaneous training vote over Marginal on 226 Old/Old designs and 229 Pair/Pair designs. In each case it sacrificed individual hits. No solve hit the 20,000 node limit. The largest visited count was 297. Of 32,000 selected training charts per generator, 20,836 and 20,234 respectively covered every requested address. Coverage does not ensure the same intended operation.

Even using the reference to choose among the six predicted lists for each image would yield 87 and 90 complete hits. On these **same first layouts**, reference choice of training amounts with Original roles could reach 138 and 135, or 182 and 185 with flexible roles as well. These are two distinct ceilings. The candidate lists miss many admissible values. On the 42 unfamiliar graphs only one and two layouts respectively matched. No list achieved numerical success there. We stop optimizing the partial vote. Neither this result nor the reference ceilings establish what is identifiable from an image.

See [counts](../reports/partial_vote.csv), [paired changes](../reports/partial_vote_pairs.csv), [support](../reports/partial_vote_support.csv) and [decision](../reports/partial_vote_gate.csv). E1 remains separate.

## Reproduction

Use the [S85 inputs](bank-readout-results.md#reproduction) and keep the private predictions on the research server. For a new run omit `--published` for prediction and run grading with `--first` followed by grading without flags. Replay both sealed stages with

```bash
"${cpu[@]}" "$s/predict_partial_vote.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_partial_vote.py" "$ft" "$star" "$paired" "$refs" --published
```
