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

## Holding the generated plan fixed

![Conditional plans under two request policies](../paper/plan-transfer.svg)

Equal, Separate, Coupled and Measured use the same Conditional actions, unclosed vectors, curve controls and placement. Their emitted requests can change how the panel closes. Each final projection is bounded by 10 mm L1 per vertex. Both the initial reference match and final rematch are computed independently of the predicted labels. The diagram's rule checks require full recovery and self-compliance in addition to verification.

| Instructions | Complete | T2 | T2 and complete | Verified | Success | Exact and successful | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal | 186 | 225 | 97 | 94 | 40 | 28 | .7291 | .7673 |
| Separate | 182 | 179 | 115 | 113 | 59 | 46 | .7422 | .7704 |
| Coupled | 179 | 178 | 115 | 113 | 59 | 46 | .7420 | .7691 |
| Measured | 182 | 174 | 113 | 111 | 57 | 44 | .7437 | .7682 |

Separate versus Equal gained 26 verifications and lost seven (+3.8 percentage points, 95% paired interval +1.6 to +6.0). For joint success the counts are 20 gains and one loss (+3.8 points, +2.2 to +5.6). Panel IoU increased .0131, while the interval for the .0031 increase in F1 spans zero. T2 fell by 46 designs. That net change combines 64 fewer incomplete T2 successes with 18 additional complete T2 successes. The unqualified T2 metric and the composite endpoint answer different questions. These observations leave the original reserved primary endpoint unchanged.

For the [matched training objective](signed-feed.md), Coupled uses program labels and Measured uses length-derived labels. Coupled gained three verifications and lost one (+0.4 points, −0.4 to +1.2). It gained two joint successes with no losses. On nonmodal gathers, Coupled versus Measured recovered 155 versus 147 instructions under each method's own initial matches. Pinning both to Separate's matches gave 150 versus 152, with the same 2,463 target gathers in the denominator. Thus the sign of the small difference depends on assignment. On 111 unseen contours all four approaches verified six designs and achieved three joint successes, one also exact. We cannot attribute the advantage over all-equality to program supervision alone.

[Independent scores](../reports/conditional_controls_scores.csv) · [paired differences](../reports/conditional_controls_pairs.csv) · [rule recovery](../reports/intent_rules_scores.csv) · [paired rule differences](../reports/intent_rules_pairs.csv) · [why full correspondence fails](edge-assignment-results.md)

For replay, use the controls archive from `verify_conditional_links.py --extra` then run `trace_plan_rules.py PAIRED REFS ROOT rules` in pilot and full mode. Fixed counts compare instruction content on Separate's initial address mapping only. They never supply instructions to a solver.

## Do the gains depend on assignment or repeated designs?

This post hoc check uses the [same 500 evaluation records](../scripts/cluster_plan_rules.py). We compare the ordered pair of reference edge addresses for every predicted stitch. In 174 cases both Separate and Equal had complete and identical initial correspondence. In two more both were complete with different addresses. Only Separate was complete in six, only Equal in ten, and neither in 308. **Every one of the 26 verification gains and seven losses occurred on the 174 with identical initial matches.** This rules out a change in the initial addresses as the explanation for those discordances. The post-generation groups are descriptive. The full 500 remain the denominator.

The comparison of supervision sources behaves differently. Of the three Coupled verification gains against Measured, two occurred with identical complete initial addresses and one with a complete assignment only under Coupled. The single loss had identical complete addresses. See [paired strata](../reports/plan_strata.csv).

We then grouped targets by the canonical signed contour graph, which ignores dimensions and panel names. We sampled 325 graphs with replacement 10,000 times (seed 1212), keeping all images of a sampled graph together and dividing by the number of images drawn. This targets the design-weighted contrast. The last column gives a different estimand, weighting each distinct graph equally.

| Separate minus Equal | Net designs | Positive / negative graphs | Largest gain from one graph | Cluster interval, percentage points | Equal graph weights, points |
|---|---:|---:|---:|---:|---:|
| T2 | −46 | 10 / 68 | 11 | −15.95 to −1.64 | −16.83 |
| Verified | +19 | 6 / 5 | 11 | −0.84 to +9.74 | +0.55 |
| Joint success | +19 | 7 / 1 | 11 | +0.42 to +8.88 | +1.07 |
| Exact and successful | +18 | 5 / 0 | 11 | +0.40 to +8.61 | +1.04 |

Removing any one graph leaves at least eight net gains in verified designs, yet the magnitude depends strongly on the frequency of a few graphs. Merging free-edge runs gives 267 groups and a verification interval of −0.83 to +10.11 points. Under exact-graph clustering Coupled versus Measured has a verification interval of −0.38 to +1.23 points. These [sensitivity intervals](../reports/plan_clusters.csv) do not account for previous model or experiment selection. The present evidence is strongest for recovering instructions in a few recurring structures. It cannot support an across-topology verification claim.

Run `cluster_plan_rules.py PAIRED REFS ROOT` first with `--first`, then without it. This analysis uses only previously sealed drawings, initial matches, outcomes and the development reference graph. No new predictions or selection by reference enter the comparison.
