# Where recovered connections stop helping

[Analysis plan](plan-rule-transfer.md) · [original topology comparison](conditional-link-results.md)

## Independent check on the 500 development images

Each planner predicts a diagram from the image. All rows use Separate, the same frozen image readout for equality and directed gathers, the same two-pass closure and the same final projection. Joint in the first column denotes the original planning method. The success column requires verification, recovery of the complete reference program and satisfaction of the emitted instructions. The reader maps non-gathers to equality, so the distinction matters whenever the reference permits ease.

| Planner | Multigraph | Full match | T2 | Verified | Satisfies own requests | Full program | Success | Success and exact graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint | 316 | 184 | 181 | 115 | 475 | 61 | 60 | 46 |
| Half | 317 | 182 | 180 | 113 | 475 | 60 | 59 | 46 |
| Conditional | 318 | 182 | 179 | 113 | 475 | 59 | 59 | 46 |
| Weight | 321 | 183 | 184 | 113 | 475 | 61 | 60 | 45 |
| Degree | 328 | 180 | 183 | 112 | 477 | 59 | 57 | 45 |

The two new fits yielded 500 valid drawings each. Degree versus Weight gained three verified designs and lost four (−0.2 percentage points, paired 95% bootstrap interval −1.2 to +0.8). Versus Joint it gained five and lost eight (−0.6 points, −2.0 to +0.8). Relative to Joint, panel IoU moved from .740994 to .740436, and stitch F1 from .769419 to .766108. Degree and Joint each had 80 designs with cutting failures. We retain the original Joint planner in this comparison.

For Degree the 55 verified designs missing the full program all have at least one type error. This first-error count does not rule out other errors on those designs. On 111 unseen contours, Joint and Degree obtained four and three joint successes respectively. Requiring the exact contour as well leaves one and zero.

[Garment scores](../reports/degree_garments_scores.csv) · [garment differences](../reports/degree_garments_pairs.csv) · [rules by planner](../reports/intent_links_scores.csv) · [paired changes](../reports/intent_links_pairs.csv) · [rules by fit](../reports/intent_degrees_scores.csv) · [paired changes](../reports/intent_degrees_pairs.csv)

## New multigraph hits only

Rows can overlap. Counts refer to the first system on designs where only its multigraph is correct. Correct contour and complete match need not be nested. The matcher assigns panels and then edges by shape, while contour comparison tests graph structure.

| Comparison | New multigraph hits | Exact contour | Full match | Verified | Success |
|---|---:|---:|---:|---:|---:|
| Conditional vs Joint | 11 | 5 | 4 | 1 | 0 |
| Degree vs Joint | 24 | 15 | 5 | 3 | 1 |
| Degree vs Weight | 19 | 7 | 3 | 0 | 0 |

Of the 12 designs where Joint alone recovered the multigraph against Degree, four had a complete match, one verified and one met all requirements. Among the 304 multigraphs recovered by both, Degree gained two verifications and lost seven. Thus the 24 new multigraph hits alone give a misleading picture of the paired change. Across all 500 the success contrast for Degree versus Joint was one gain and four losses. We next examine [panel and edge assignment costs](edge-assignment-gap.md) on the incomplete cases.

[Planner transitions](../reports/intent_links_transitions.csv) · [training transitions](../reports/intent_degrees_transitions.csv)

## Reproduction

Follow the [mask training protocol](mask-degrees.md) with the original image scores and drawing heads. Run the first 16 replay cases and then all 500 in each stage. Use `trace_plan_rules.py PAIRED REFS ROOT links` and `trace_plan_rules.py PAIRED REFS ROOT degrees` with `--first` and then without it after both sets of grading archives have sealed. The evaluator verifies the index, action and drawing dependencies, then recomputes type, donor and amount from the archived drawing and independent matching proof. Individual cases stay on the research server.
