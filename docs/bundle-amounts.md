# What prevents a complete set of numerical instructions?

The [Joint image decoder](boundary-bundles.md) proposed 10,835 links for 388 development images. Geometric matching recovered 7,843 of the 11,013 reference seams and yielded 136 complete pairings. The program reader recovered every type and donor on 104 designs. Of those, 61 recovered every numerical value within the 3 mm tolerance. We investigate the remaining 43. All blind comparisons below retain 388 inputs, the same generated drawings and the same independent initial mapping. No solver is involved in these scores.

## Holding roles and directions fixed

A [first intervention](../scripts/pin_bundle_amounts.py) uses training declarations at the same anonymous stream position and predicted role, normalized for endpoint order. When fewer than two training records qualify, it uses the local context from the [five-role lookup](boundary-bundles.md#can-the-selected-pair-predict-an-executable-instruction). It requires at least two records for a replacement. We count repetitions in the training archive's float32 log coordinates. The registered candidate substitutes a strict majority and keeps the model value otherwise. Of 2,795 non-plain requests, 346 had unanimous values, another 140 a strict majority, 2,241 no majority and 68 insufficient records.

| Policy | All requests on a design | Correct seams | Correct ease | Correct gathers at 1.1 | Correct gathers at other ratios |
|---|---:|---:|---:|---:|---:|
| Original program | 61 | 6,623 | 297 | 85 | 155 |
| Unanimous | 62 | 6,652 | 307 | 104 | 155 |
| Strict majority | 62 | 6,651 | 306 | 104 | 155 |
| Conditional median | 65 | 6,571 | 310 | 104 | 71 |
| Global median per type | 48 | 6,459 | 297 | 0 | 76 |

The [failure partition](../reports/bundles_pinned_scores.csv) separates the 43 failures into 26 with only nonmodal gather errors, 12 with only ease errors, four with both modal and nonmodal gather errors, and one with ease and modal gather errors. Strict majority gained one design without a loss versus the original model. Against the five-role Anonymous reader it [gained four and lost four](../reports/bundles_pinned_pairs.csv). It did not meet the registered requirement to beat both controls. The conditional median comparison illustrates how a design count can improve while errors on variable gathers increase.

## Is the target value present in training?

The [coverage test](../scripts/bundle_amount_support.py) uses reference values to decide whether an eligible candidate exists. For a target ratio $t$ and reference receiver length $R$ in mm, an acceptable proposal $p$ satisfies $R|p-t|/(t+c)\leq3$, with $c=0$ for gathers and $c=1$ for ease caps. The selection is privileged and provides no prediction result. Each row relaxes the previous restriction.

| Allowed source of numerical values | All 104 role-correct designs | 43 original failures | 30 failures including a nonmodal gather |
|---|---:|---:|---:|
| One complete training vector with same stream and all roles | 70 | 15 | 5 |
| Independent sites from those same vectors | 78 | 23 | 12 |
| Same stream and site role, other roles unrestricted | 81 | 24 | 12 |
| Local anonymous context and role | 95 | 36 | 23 |
| Local context plus the model's own proposal at each site | 99 | 38 | 25 |

A matching training vector exists for 41 of the 43 failures before checking amounts. On 15, one such vector meets all numerical requirements. Permitting local values and the original model proposal increases coverage to 38. The [remaining 12 unsupported individual requests](../reports/bundles_support_scores.csv) on five designs are all nonmodal gathers. The bound applies only to choosing stored values or the original proposal. Interpolation, other contexts or additional information could change it.

## Can the image select among local amounts?

The [blind voting experiment](../scripts/retrieve_bundle_amounts.py) uses local contexts, predicted roles and the same projected image features used by Joint. It never consults the reference receiver. Each eligible training design receives weight $(1+r/8)^{-2}$ at zero-based cosine similarity rank $r$ within the context. Duplicate observations in a training design share its weight. Each training value $t$ votes for candidates within the interval above using the **generated** receiver length. Among observed values and the model proposal, we maximize total votes, breaking ties by proximity to the model value and then lower value. The implementation accumulates interval endpoints and is checked against exhaustive scoring.

The uniform control gives every eligible design equal weight. The shifted control circularly shifts the training similarity vector by one position before ranking. The other two controls replace only one type. These are paired interventions on every design.

| Policy | All requests | Gains / losses vs original | Correct ease | Correct gathers at 1.1 | Correct gathers at other ratios |
|---|---:|---:|---:|---:|---:|
| Original | 61 | — | 297 | 85 | 155 |
| Image-ranked | 67 | 7 / 1 | 312 | 104 | 106 |
| Uniform | 66 | 6 / 1 | 313 | 104 | 98 |
| Shifted | 65 | 4 / 0 | 310 | 104 | 113 |
| Ease only | 66 | 6 / 1 | 312 | 85 | 155 |
| Gather only | 62 | 1 / 0 | 297 | 104 | 106 |

The image-ranked policy improves whole-design recovery by 1.55 percentage points versus the program, with an unadjusted two-sided exact p of .070. It recovers only one more design than uniform voting. The [paired nonmodal change](../reports/bundles_ranked_pairs.csv) is −49 correct requests, or −0.126 per image (95% paired bootstrap interval −0.247 to −0.015). The [complete results](../reports/bundles_ranked_scores.csv) show that 29 of 37 remaining numerical failures involve only nonmodal gathers. The registered candidate had to improve on both readers and retain at least 155 nonmodal hits. It failed the latter requirement. The ease-only outcome is exploratory. We retain the original reader for the ongoing geometric evaluation.

## Reproduction

Use the variables and the two-stage shell function from the [matched image experiment](boundary-bundles.md#reproduction). All sample records remain private. The numeric scores refer to development ranks 113–500. Neither amounts nor projections were selected with the reserved test split.

```bash
twice pin_bundle_amounts "${Roots[1]}" "$B" "$B/pinned"
twice grade_pinned_amounts "$Pair" "$Ref" "$B" "$B/pinned" "$B/amounts"
twice bundle_amount_support "${Roots[1]}" "$Pair" "$Ref" "$B" "$B/support"
twice retrieve_bundle_amounts "${Roots[@]}" "$B" "$B/ranked"
twice grade_retrieved_amounts "$Pair" "$Ref" "$B" "$B/ranked_scores"
python -B -m pytest -q -p no:cacheprovider tests/test_{pin_bundle_amounts,retrieve_bundle_amounts,bundle_numeric_tables}.py
```
