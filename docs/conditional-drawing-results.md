# Can a predicted ratio guide the drawing?

On the 500 development designs, joint ratio prediction lost two correct instruction lists. Conditioning the initial vertices on the predicted requests yielded the same three new verified designs as taking a simple midpoint. We therefore retain the earlier reader and drawing selector.

## S52. A joint error model for gather ratios

The [earlier intervention](bound-role-results.md) supplied hidden values. To predict those values, we fit the image regressor to log ratios and added its leave-one-out errors as joint vectors. All ratios in a vector share the same training design. This lets errors correlate across panel pairs. [The decision rule](residual-gathers.md) chooses either one vector or one value at a time from the same scenarios and candidate values. The scenarios are a heuristic for ranking candidates. They do not provide calibrated uncertainty.

Use Coupled's graph, Program's roles and directions, and the S29 Mode-selected raw drawing. This is a different choice of coordinates and a different reader from the two S51 interventions. Of 354 designs with predicted gathers, 284 had at least 16 training garments covering every requested donor–receiver pair. All methods retain Program on the remaining 216 inputs, including designs without gathers. Each pair receives a single number. Frequency uses the empirical joint distribution with no query image for this step. The upstream graph and roles still depend on the input image.

| Reader | Correct matched gathers | Cyclic lists | Lists on the geometric match | Joint on fixed Program solution |
|---|---:|---:|---:|---:|
| Program | 249 | 113 | 92 | 84 |
| Image center | 267 | 115 | 90 | 82 |
| Marginal | 256 | 110 | 89 | 82 |
| Joint | 249 | 111 | 90 | 82 |
| Shifted image | 226 | 110 | 89 | 82 |
| Frequency | 260 | 116 | 94 | 82 |

Joint and Marginal differed on 155 designs. Against Program, Joint gained one complete matched list and lost three. The difference is −0.40 percentage points (95% interval −1.18 to +0.40, paired resampling of 325 contour groups). On the 42 unfamiliar multigraphs no reader recovered a complete list. The numerical change cannot repair missing stitches. [Counts](../reports/residual_gathers.csv) · [Paired contrasts](../reports/residual_gather_pairs.csv) · [Decision](../reports/residual_gather_gate.csv)

Of the six designs with correct Program lists that the Program solution itself violated, five violated equality and one violated a gather. The corresponding five for Joint all violated equality. This [post hoc breakdown](../reports/residual_gather_failures.csv) motivated applying drawing conditioning to all seam types.

## S53. Conditioning a panel on both heads

![Initial proposals surviving independent checks](../paper/conditional_drawings.svg)

The [structured decoder](condition-vertices.md) interpolates between Free and Direct at a separate weight per panel. To choose the weights, it linearly interpolates seam lengths, penalizes deviations from the predicted intervals and favors a midpoint. The actual curve lengths can differ from this approximation. We therefore project using the decoded geometry and independently rematch all accepted replacements. A guard keeps the 198 original solutions satisfying their own commands. Each of the remaining 302 designs gets one attempt per policy and falls back to the original Program on rejection.

The first letter selects the drawing and the second specifies the executed commands. B is the original Mode choice. M takes the midpoint and E uses equality guidance. P, J and F denote Program, Joint and Frequency. The denominator includes all 500 attempts including unchanged results. "Accepted" counts replacements meeting their own instructions and cut checks. "Joint" requires independent verification and a correct, satisfied list. "Within" additionally rejects any replacement whose final vertices are more than 10 mm in L1 from B.

| Policy | Accepted | T2 | Cut failures | Mean IoU | Stitch F1 | Joint | Within |
|---|---:|---:|---:|---:|---:|---:|---:|
| BP | 0 | 140 | 63 | .74161 | .76085 | 84 | 84 |
| MP | 24 | 146 | 63 | .74156 | .75983 | 87 | 84 |
| EP | 21 | 146 | 63 | .74168 | .76092 | 87 | 84 |
| PP | 37 | 147 | 63 | .74159 | .75911 | 87 | 84 |
| JJ | 55 | 147 | 62 | .74199 | .76100 | 87 | 84 |
| FF | 38 | 149 | 62 | .74176 | .75961 | 88 | 84 |

The primary PP policy gained three joint passes versus BP (+0.60 points, 95% interval 0 to +1.39), with identical per-design joint outcomes to MP and EP. There were 30 incomplete assignments and 22 wrong lists among the 55 accepted JJ replacements. Its three new joint passes were the same as PP. Crossed execution PJ and JP also reached 87. Frequency was included after observing its S52 result. BF on unchanged coordinates gained one design. None of the new conditional policies reached the five-design criterion. Earlier Program selection scored 86 and [discrete panel selection](panel-source-choice-results.md) scored 87.

Projection moved vertices at most 10 mm from each proposed drawing, but the JJ raw drawing itself could differ from B by up to 150.177 mm at one vertex. The additional total-motion diagnostic checks vertices only. None of the gains shown in the figure survives that check. On 111 unfamiliar contours, each displayed replacement policy yielded two joint successes instead of one. All six rows had zero successes on 42 unfamiliar multigraphs. These subsets overlap.

[All 11 policies](../reports/condition_vertices.csv) · [Paired contrasts](../reports/condition_vertices_pairs.csv) · [Decision](../reports/condition_vertices_gate.csv)

## S54. Can all target seams be expressed on the raw panels?

[Seam correspondence reconstruction](https://arxiv.org/html/2607.21213v1) starts with flat panels and infers connectivity and seam correspondence. Our panels are image predictions. We tested how far perfect wiring can go with these shapes and our fixed matching procedure. The [inverse assignment test](inverse-ports.md) holds all vertices and curve definitions fixed before projection. It uses target information and cannot select a generated sample.

| First condition on the original assignment | All | Unfamiliar contour | Unfamiliar multigraph |
|---|---:|---:|---:|
| Already complete | 179 | 7 | 0 |
| Missing a sewn target panel | 58 | 28 | 14 |
| Assigned panel has fewer edges than required | 88 | 35 | 14 |
| Edge assignment omits a required endpoint | 65 | 17 | 5 |
| All endpoints exist, sewn set must change | 59 | 17 | 8 |
| Same sewn set, wrong partners | 51 | 7 | 1 |

The first three failure categories account for 211 of 321 incomplete designs. They describe the current geometric assignment. A different assignment could change the counts. The final two rows admit an exact inverse wiring. We replaced every stitch with its reference counterpart, including reference flags. All 110 had stitch F1 of 1 before projection. This metric ignores flips and cannot validate assembly orientation.

With this privileged wiring, equality and exact declarations each yielded the same three verified designs, all in the partner-only group. On the 59 requiring a new sewn set, no design passed verification. T2 alone rose from 6 to 10 across the 110 when switching from equality to declarations. The declared projection corrected 1,452 reference violations and introduced none, versus 1,328 corrections and 40 new violations under equality. This reduction did not produce more verified garments. Adding the three recoveries to the 115 from [S44](declared-projection-results.md) gives 118 of 500 under this reference-assisted procedure. This is neither a learned result nor an upper bound on other drawings.

[Coverage](../reports/inverse_ports.csv) · [Solutions](../reports/inverse_port_solves.csv)

## S55. Where the motion budget binds

The [feasibility screen](inverse-limits.md) replays the length violations and cut checks, then solves for the minimum required radius under the linear model. Among the 110 rewired designs, 99 exceeded 10 mm or were infeasible. In 89, at least one seam still failed the necessary interval condition when endpoints and Bézier controls could move independently within L1 diamonds. This relaxation preserves edge families and numbers of controls. Of those 89, 61 had obstructed equal seams, 20 had obstructed ease and 57 had obstructed gathers. One garment can have several types.

Six more designs failed an individual seam test with direction-preserving edges only. The remaining four required several simultaneous requests to expose the obstruction. Of the 11 inside the linear screen, three verified, one had residual length errors and seven passed T2 but lost matches on reassignment. All nine rewired unfamiliar multigraphs were outside the screen. [Motion limits](../reports/inverse_limits.csv)

## S56. Can a smaller projection preserve the edge assignment?

We compared two targets on the same 11 cases. The original objective favors zero error on directed requests. The boundary variant allows a small residual on every seam. We also shortened each solution along the segment back to its raw prediction until the next reduction would fail a request. The [choice rule](short-wiring.md) selects the lowest peak vertex displacement among cut-safe candidates satisfying the supplied commands. It never sees the final reference assignment. Every candidate still uses the reference wiring and declarations.

| Projection on the 11 | T2 | Lost at least one match | Verified |
|---|---:|---:|---:|
| Original | 10 | 8 | 3 |
| Shortened original | 10 | 8 | 3 |
| Boundary | 9 | 6 | 4 |
| Shortened boundary | 9 | 7 | 4 |
| Selected by motion | 10 | 7 | 4 |

The selector retained all three passes and gained one. The union of all four candidates also contains four, so further selection among these exact candidates cannot meet the five-gain criterion. With the other 99 unchanged this gives four verified rewired garments in 110. [Paired solver outcomes](../reports/short_wiring.csv)

**Decision.** Keep the original prediction and projection policy. Even a supplied wiring left 99 cases outside the current linear motion budget. A new generator should address panel inventory, edge allocation and the length compatibility of the raw shapes before assigning individual seam commands. The next comparison should measure coverage of reference endpoints and raw length feasibility alongside independent joint success. The 500 development images have informed many decisions and do not replace the reserved test.

## Reproduction

Use the [private server setup](heldout-choice-replay.md#commands-on-the-research-server) and the sealed [S42](visual-seam-vote-results.md) and [S44](declared-projection-results.md) inputs. As in S42, `v` is the frozen visual run directory. Run in order. On fresh outputs replace each `--published` invocation with two calls, first with `--first`, then with no flag. Individual designs remain on the server.

```bash
s=experiments/structure
ft="${args[0]}"
"${cpu[@]}" "$s/residual_gathers.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_residual_gathers.py" "$ft" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/condition_vertices.py" "$ft" "$star" "$paired" --published
for step in grade_condition_vertices inverse_ports inverse_limits short_wiring
do
  "${cpu[@]}" "$s/$step.py" "$ft" "$star" "$paired" "$refs" --published
done
python -B -m experiments.structure.plot_conditional_drawings
```

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| S52 reader | cabbf039 | 477523e9 | c4928b89 |
| S52 score | 41ad2921 | db36e79a | bd83ce52 |
| S53 drawing | 56189cc8 | d3994f9f | 379f464f |
| S53 score | e9a6caad | af932e98 | 4614ccd1 |
| S54 inverse wiring | bf3f961c | 3e30ad18 | 6dc1c149 |
| S55 limits | 59446ad9 | 4c435bdc | 56de4e11 |
| S56 shortened solutions | 7ff0121b | a432a200 | 9797b0e6 |
