# Balancing counts leaves the wrong pieces connected

[Registration](structural-frequency.md) · [Why we tested counts](native-matching-results.md) · [Decode](../scripts/decode_structural_frequency.py) · [Grade](../scripts/grade_structural_frequency.py) · [Audit](../scripts/audit_frequency_choices.py)

**Keep the original generator.** On 42 development designs with a sewing multigraph absent from training, changing the prior recovered one more graph in one Typed fit and none in the other two. Marginal lost one in total. Even perfect selection among the four candidates per design and fit could recover only one extra graph on average for Typed. The registered threshold was three.

## Intervention and data

We reused the same projected image features, the [Typed and Marginal fits](typed-links-results.md) for seeds 1212, 1214 and 1215, and the same exact cover solver. We estimated frequencies from 10,000 training programs with half an observation added per fine option. Following the post hoc idea of [Menon et al.](https://arxiv.org/abs/2007.07314), we subtracted half the log frequency from each local structural score. The effects on a constrained graph must be tested empirically.

Count pools options by the number of occupied edges on a panel and the number of seams on a pair. Absence and a present panel with zero occupied edges have separate scores. Detail adjusts conditional frequencies within the bucket. Fine adds both adjustments. Operation selection stayed fixed for a given structural option. The decoder replayed the original Base objectives and actions. Reference programs entered at scoring only. The 16-design pilot is part of the 500. All 12,000 plans across the four policies and six fits returned a result.

## Registered comparison

Each cell gives the number of designs passing, in seed order. The subsets overlap. Unseen concerns a signed contour signature and novel concerns the sewing multigraph. Neither certifies a design outside the component library. Signed contour is a structural signature, not a geometric distance. Named checks the entire rule program at named addresses separately from graph matching.

| Typed metric | Base | Count | Detail | Fine |
|---|---:|---:|---:|---:|
| Novel graph / 42 | 5, 6, 5 | 5, 7, 5 | 5, 6, 3 | 5, 8, 4 |
| Unseen graph / 111 | 29, 26, 29 | 27, 26, 26 | 28, 25, 26 | 27, 27, 26 |
| Graph / 500 | 308, 315, 313 | 306, 310, 299 | 304, 312, 304 | 304, 303, 292 |
| Oriented order / 500 | 296, 303, 305 | 292, 297, 291 | 291, 298, 293 | 288, 288, 282 |
| Signed contour / 500 | 180, 187, 188 | 177, 182, 178 | 164, 179, 175 | 162, 170, 168 |
| Named / 500 | 72, 70, 69 | 68, 68, 67 | 67, 67, 66 | 65, 65, 64 |

Marginal went from 8, 3, 4 novel graphs to 6, 4, 4 with Count. Across all 500, Typed graph recovery changed by −1.40 percentage points (95% contour bootstrap interval −2.95 to +0.07). Oriented recovery changed by −1.60 points (−3.13 to −0.18). We averaged the three paired differences per image before 10,000 resamples, keeping designs with the same signed contour together in the grouped analysis (325 groups). These are development estimates conditional on the fits. The decision follows the registered thresholds. We did not draw new geometry or promote a secondary policy.

[All scores](../reports/frequency_scores.csv) · [Paired changes](../reports/frequency_pairs.csv) · [Image and grouped intervals in parts per million](../reports/frequency_effects.csv)

## Where the apparent improvement went

For this accounting only, sum three runs over the same 500 inputs. Negative signed error means underproduction. Absolute error sums the magnitude per prediction before pooling.

| Typed total | Base | Count |
|---|---:|---:|
| Predictions with too few panels | 208 | 154 |
| Predictions with too many panels | 85 | 141 |
| Signed panel error | −356 | 0 |
| Absolute panel error | 780 | 810 |
| Signed stitch error | −1,017 | −280 |
| Absolute stitch error | 2,463 | 2,514 |

Count activated 360 panel slots and dropped four. It activated 662 pairs carrying 838 stitches and dropped 100 pairs carrying 119 stitches. Multiplicity changes on pairs active in both plans added a net 18 stitches. Thus 719 of the 737 net additions involved a change in which pairs were active.

In a [post hoc partition](../reports/freqaudit_changes.csv), assign each prediction to the first applicable row. Panel changes can include rewiring and multiplicity changes. These are observed transitions, not isolated causal effects.

| First difference from Base | Predictions | Graphs gained | Graphs lost |
|---|---:|---:|---:|
| Active panel set | 149 | 23 | 31 |
| Active pair set on unchanged panels | 37 | 6 | 12 |
| Multiplicity on unchanged pairs | 15 | 0 | 7 |
| Remaining action changes | 0 | 0 | 0 |
| Unchanged | 1,299 | 0 | 0 |

## Can a selector do better?

For each design, fit and metric, ask whether any of its four sealed plans passed. This deliberately uses the answer and can choose different plans for different metrics. It bounds reranking of these four plans only. In [the audit](../reports/freqaudit_ceiling.csv), `both_added` requires that one plan both recovers a missed graph and passes named verification. `kept_named` allows a continued named failure if Base already failed.

On the novel 42, the Typed graph ceiling was 5, 8, 6 and none of the four plans passed named verification on any design in any fit. Across all 500, the graph ceilings were 325, 329, 324. Of the 17, 14, 11 potentially new correct graphs, only 1, 1, 2 also had a complete named program on that same plan. This limits the case for a selector. Future work should test whether the image supports the joint choice of panels and their partners before investing in another geometric correction.

## Replay

Use the [original environment and variables](typed-links-results.md#replay), including the single-thread settings and `twice` function. With both archived training families and their repeat predictions available, run once in a fresh output location under the same study root.

```bash
twice scripts/decode_structural_frequency.py "${d[@]}" "$paired" "$star"
twice scripts/grade_structural_frequency.py "$star" "$paired" "$refs"
twice scripts/audit_frequency_choices.py "$star"
```

For existing runs, verify the tables against the sealed private records in place.

```bash
nice -n19 "$py" -B scripts/grade_structural_frequency.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/audit_frequency_choices.py "$star" --published
```

To recompute plans against the archived predictions, use the decode command once with `--replay` in place of the pilot and full run. [Tests](../tests/test_structural_frequency.py) cross-check the published transitions and bounds.
