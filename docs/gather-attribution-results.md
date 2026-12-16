# Which improvement requires predicting the amount of fabric?

We changed only the requested relations on 500 image-generated Conditional plans. [The protocol](gather-attribution.md) fixes the unclosed drawing, stitch addresses, placement, controls and projection budget. All four policies use equality on non-gathers and lack an explicit ease request. The solver never sees the reference declarations. A whole design succeeds jointly when it passes independent geometric verification, recovers every reference instruction within tolerance and satisfies its own instructions.

## Whole designs

| Policy | Complete | T2 | Verified | Joint success | Joint and exact contour | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal | 186 | 225 | 94 | 40 | 28 | 86 | .729074 | .767278 |
| Fixed 1.10 | 182 | 179 | 111 | 57 | 46 | 79 | .734894 | .764068 |
| Local lookup | 182 | 184 | 114 | 55 | 45 | 94 | .729973 | .755439 |
| Separate | 182 | 179 | 113 | 59 | 46 | 77 | .742217 | .770378 |

Fixed takes the predicted gather locations and directions from Separate. Replacing its constant ratio by the prediction gained two joint successes with no losses. This primary contrast is +0.4 percentage points, with 95% intervals of 0 to +1.0 by image and 0 to +1.03 by target graph. The same two gains account for the verification difference. Neither increases the count of exact and successful designs. T2 gained two and lost two. The mean IoU difference was +.007322 (paired interval .005323 to .009413) and stitch F1 changed by +.006310 (−.001792 to +.014275).

Local uses the training set to infer both roles and ratios from local structure. Separate gained four joint successes and lost none against Local (+0.8 points, cluster interval +0.19 to +1.63), but gained four and lost five verifications (−0.2 points, −1.46 to +1.06). The prespecified criterion for a whole-design advantage fails on both the lower interval endpoint against Fixed and the verification count against Local. Keep both controls.

## Where the 26 gains came from

Group each image by its **reference** gathers. In the middle row, every gather in a design has ratio 1.10. The final row includes any design with at least one other ratio. The last two columns count overlap with the original gains relative to Equal.

| Target group | Designs | Separate gains / losses in verification | Gains also verified by Fixed | By Local |
|---|---:|---:|---:|---:|
| No gathers | 162 | 0 / 7 | 0 | 0 |
| Only 1.10 | 35 | 24 / 0 | 24 | 23 |
| Other ratios present | 303 | 2 / 0 | 0 | 0 |

On the seven losses, Fixed also failed all seven and Local verified five. All 18 joint gains on the 1.10 group were shared with Fixed. Two of the 303 designs with other ratios passed verification under Separate, and both achieved joint success. None in this group verified under the other three policies. The gains are selected after observing the outcomes and describe overlap only.

## Local benefits survive the controls

Of 2,463 target gathers with ratios other than 1.10, 1,172 have an address in Separate's initial matching. Use exactly these addresses throughout this diagnostic. Check either the predicted instruction on the reference receiver or the realized length relation on the final geometry. Both checks require the correct side. They need not succeed together.

| Fixed addresses | Correct instruction at 3 mm | Correct donor and realized geometry at 3 mm |
|---|---:|---:|
| Equal | 0 | 0 |
| Fixed 1.10 | 28 | 26 |
| Local | 48 | 47 |
| Separate | 159 | 168 |

Relative to Fixed, Separate improves the realized count on 58 designs and worsens it on six. The change is +.284 hits per input design (graph interval +.184 to +.395). Against Local it improves 52 and worsens 17 (+.242, +.149 to +.344). Counts of correct instructions also rise by .262 and .222 per design respectively. These are absolute changes averaged over all 500 inputs. Most nonmodal target gathers remain unrecovered.

On 111 unseen target contours, Separate and Fixed each verify six and achieve three joint successes. On the earlier 34 targets with novel panel multigraphs all four methods have zero complete matches. These are exploratory development results. No reserved inputs enter the analysis.

[Scores](../reports/gather_attribution_scores.csv) · [paired changes](../reports/gather_attribution_pairs.csv) · [graph intervals](../reports/gather_attribution_clusters.csv) · [overlap](../reports/gather_attribution_overlap.csv) · [reproduction](check-plan-evidence.md)
