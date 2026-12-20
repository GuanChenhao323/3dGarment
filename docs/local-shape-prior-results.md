# A local shape prior reduces cutting failures on generated outlines

[Initial drawing protocol](local-shape-prior.md) · [Execution protocol](local-shape-execution.md) · [Initial counts](../reports/shapeprior_counts.csv) · [Paired effects](../reports/shapeprior_effects.csv) · [First failures](../reports/shapeprior_stages.csv)

## What changed in the generator?

Each of the 500 development images supplies its own Typed Sum plan, predicted stitch partners, vertices and commands from fit 1212. **Free** uses the original vertex decoder. **Geometry** uses the same predicted drawing and a bank of 10,000 training garments. It estimates which combinations of vertex positions vary together on panels with the same cyclic sewing slots, flips and self joins. **Role** also asks for matching operations and donors. The generator uses named panel slots. The local estimator ignores names. It changes only vertex positions. No validation correspondence, target command or target coordinate is available at decoding.

For a generated panel, subtract its centroid and divide by the RMS vertex radius. Align compatible training panels by cyclic shifts and choose the nearest 32, with at most one shift per source panel. Given mean μ, sample covariance C and normalized query x, return

```math
x' = x - 0.05^2 (C + 0.05^2 I)^{-1}(x-μ).
```

This moves low-variance directions more strongly toward the training mean. Average across equivalent query starts, then restore centroid and radius. Use at least eight sources. Of 4,975 panels, 4,818 had a role pool, 114 fell back to Geometry and 43 stayed unchanged. In the pilot the decoder gave the same geometry after renaming panels and shifting boundary origins. Neither new decoder changes the size of the topology vocabulary.

## Before independent projection

Each column concerns the same 500 images. All generated. We recomputed geometric correspondence separately for each decoder. A recovered program requires all predicted instructions to agree with independent targets at 3 mm. Feasibility additionally requires that the model's own inequalities can be met within the 10 mm L1 cap in the linear motion model. This last test omits cutting, rematching and T2.

| Initial decoder | Complete matches | Recovered programs | Feasible programs | Cutting failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Free | 184 | 95 | 76 | 77 | .74219 | .76174 |
| Geometry | 184 | 94 | 85 | 33 | .74665 | .75866 |
| Role | 185 | 94 | 85 | 32 | .74692 | .76134 |

Role gained 12 feasible programs and lost three compared with Free, +1.80 percentage points [0.19, 3.67]. Of the 12 gains, ten had already recovered the intended instructions and two acquired complete matches. Of the losses, one exceeded the movement budget and two lost complete matches. Role also removed 47 cutting failures and introduced two, −9.00 points [−12.16, −6.32]. Holding Free's original correspondence fixed, it corrected 2,364 seam violations and introduced 900. These intervals use 10,000 paired bootstrap draws over the 325 reference contour groups and are conditional on this fit.

The two variants had **exactly the same 85 feasible designs**. Geometry lost .00308 mean F1 against Free, beyond the .002 margin. Role lost .00040 and satisfied the other screening criteria. Only Role advanced. We cannot credit its extra information with the feasibility gain.

On the 111 unseen signed contours the methods had four, six and five complete correspondences and zero, one and one feasible programs. Role lost .00817 in mean stitch F1 on this subset. The nested 42 novel multigraphs had zero complete matches in all arms. Their improved cutting scores cannot resolve missing partners.

## Are the coordinates still close to Free?

The [motion audit](../reports/shapemotion_counts.csv) found a mean within-design vertex L1 change of 7.67 mm for Role. At least one vertex moved over 10 mm on 455 of 500 designs. This is an initial generation intervention. The subsequent 10 mm movement cap is relative to each decoder's own output. There is no shared 10 mm bound relative to Free across both steps.

The median panel maximum was 9.52 mm and the 99th percentile was 65.10 mm. Fifteen panels in 14 designs exceeded 100 mm. The largest change was 509.991 mm on a nine-vertex panel with RMS radius 346.148 mm. It had 163 compatible training panels, yet the nearest normalized RMS distance was 0.611. The scale restoration factor was 0.9996. Little of the displacement came from that final rescaling.

We [integrated signed area](../scripts/audit_shape_area.py) along the actual curves using Green's theorem. The [panel transition counts](../reports/shapemotion_area.csv) separate endpoint polygons from sewn outlines. All 19 endpoint sign reversals retained the sign of the curved boundary, including the largest displacement. A different panel changed curved area sign and failed cutting both times. Signed area alone cannot establish a valid winding for a self-intersecting outline. Of the 4,975 panels, 78 changed from cutting failure to pass and three from pass to failure. In the table, fail_10 denotes a failure before and pass after. A garment can contain several affected panels.

## After projection

![Initial matches and execution on the two starting geometries](../paper/local_shape_prior.svg)

[Full counts](../reports/shapeexec_counts.csv) · [Paired differences](../reports/shapeexec_effects.csv) · [First failed checks](../reports/shapeexec_changes.csv)

Each solver receives its own initial drawing and the same 10 mm per-vertex L1 limit. All policies within Role share its original prediction-conditioned coordinates, including the control policies. In both decoders, the operation source varies only at projection. The raw drawings have no instructions to score. Declared supplies reference instructions to the solver and serves only as a diagnostic. There were no generation rejections, relation rejections or solver exceptions.

| Drawing | Requests | T2 | Verified | Joint | Cutting failures | Fixed seams | New violations |
|---|---|---:|---:|---:|---:|---:|---:|
| Free | Raw | 0 | 0 | — | 77 | 0 | 0 |
| Free | Equal | 101 | 66 | 35 | 76 | 4,610 | 94 |
| Free | Mode | 110 | 84 | 74 | 71 | 4,620 | 92 |
| Free | Typed | 114 | 77 | 74 | 70 | 4,666 | 83 |
| Free | Declared | 146 | 103 | 103 | 76 | 5,012 | 0 |
| Role | Raw | 5 | 5 | — | 32 | 0 | 0 |
| Role | Equal | 124 | 76 | 37 | 31 | 3,466 | 122 |
| Role | Mode | 126 | 92 | 80 | 31 | 3,481 | 140 |
| Role | Typed | 134 | 88 | 83 | 31 | 3,575 | 101 |
| Role | Declared | 180 | 121 | 121 | 31 | 3,889 | 0 |

**Better initial shapes improve execution on familiar designs.** With Typed instructions Role gained 14 independent verifications and lost three, +2.20 points [0.43, 4.13]. It gained 12 joint successes and lost three, +1.80 [0.19, 3.68]. Ten of these 12 gains arose where Free failed to satisfy its own requests. The other two came from an incomplete assignment and a cutting failure. Mean post-projection IoU improved by .00484. Mean stitch F1 fell by .00144. Cutting failures fell by 39 net. Free started with 6,668 wrong seams under its initial matching and ended with 2,085. Role started with 5,199 and ended with 1,725 on its own matching.

**The result does not establish an instruction advantage over Mode.** On the Role drawing, Typed had four more joint successes and one loss against Mode, +0.60 points [−0.21, 1.50]. Verification gained four and lost eight, −0.80 [−3.65, 1.19]. With equality the corresponding differences were +9.20 [4.81, 14.61] and +2.40 [−1.26, 7.69]. Changing Free to Role also helped Mode (+8 verified) and equality (+10 verified). The same 85 programs passed the two initial feasibility screens. The tested comparisons support the coordinate intervention on this development fit and leave the source of any specific role benefit unresolved.

**No expansion to other fits.** Role with Typed verified zero of the 111 unseen contours, missing a required criterion. Just five drawings had complete initial correspondence. One met every reference length, its own requests and T2 but failed cutting. A [post hoc check](../scripts/check_local_shape_cuts.py) restored its projected coordinates and found self-intersection on a panel already failing for that reason in Free. Of all 85 attainable and correct Role programs, 83 passed jointly. The other two met their own requests and T2, yet both retained a self-intersection and one also retained a spike. Feasibility alone misses these defects. The primary obstacle on the unseen subset remains the absence of a complete initial match in 106 of 111 designs.

## How much can another coordinate decoder recover?

The [post hoc bound](../reports/shapeexec_limits.csv) removes the geometric cost, cyclic order, free edges, placement and seam flip requirements. Allow any bijection of panels with sewn edges and any bijection of their sewn edges. Every complete match from the independent checker must induce such a bijection. We first require equal numbers of stitches, active panels and the same multiset of sewn endpoint counts per panel. Then require the same panel multigraph, including loops and parallel seams. We add operation, donor and 3 mm agreement in sequence. At each level a single map must satisfy all requirements. Parallel seams between a matched panel pair use a one-to-one assignment. Two edges of a self seam may swap. Matching the numerical parameter uses the reference receiver length from the independent checker.

| Subset with incomplete initial correspondence | Designs | Wrong stitch count | Further panel or degree mismatch | Further incidence mismatch | Wrong operation | Wrong donor | Wrong amount | Still possible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 315 | 180 | 12 | 0 | 57 | 5 | 38 | 23 |
| Unseen contours | 106 | 76 | 6 | 0 | 18 | 0 | 5 | 1 |
| Novel graphs | 42 | 35 | 2 | 0 | 5 | 0 | 0 | 0 |

Each row partitions its own designs at the first failing requirement. On the 106 unseen misses, 50 had too few stitches and 26 too many. Another four had the wrong number of active panels and two the wrong degree multiset. Only 24 could possibly match every stitch under a coordinate change. With the emitted instructions frozen, at most **one** of those 24 could recover the entire program. A compatible abstract assignment need not be achievable by drawing the panels. The relaxation is an upper bound, with access to the references, for these fixed graph and command predictions. It does not constrain a generator allowed to add or remove stitches. The [test suite](../tests/test_bound_shape_partners.py) compares the result against enumeration of all panel and seam permutations on 150 small graph pairs.

### Verification history

Original generation and independent initial grading receipts start with ac47cd01 and fce29dd2. The first projection receipt caefc895 was sealed before verification. The first verification pilot stopped at rank 2 because the two evaluations used different assignments for the auxiliary list of old errors. The corrected evaluator uses the original Free assignment for that list and each drawing's own independent assignment for the evaluated seams. We recomputed all 500 solution records under the new protocol (9d0dceb5) and compared every field except the protocol hash with the original. They agreed. We also reproduced the previous Free projections and grades for the 16 pilot cases. The corrected pilot and full grading receipts begin fa2beeaa and 5c958874. No failed pair was removed. All grading, movement and outcome tables were checked against the seals.

## Reproduction

Use the [Typed study paths](typed-links-results.md#replay) and the [completed forest drawing and verification archives](native-forest-results.md). The original drawing records include both Free geometry and the already emitted operations. Only the training split supplies local examples. The initial geometry is sealed before opening any development references.

```bash
twice scripts/local_shape_prior.py "$star" "$paired"
twice scripts/grade_local_shape_prior.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/report_local_shape_prior.py "$star"
twice scripts/execute_local_shape_prior.py "$star" "$paired" "$refs"
twice scripts/execute_local_shape_prior.py "$star" "$paired" "$refs" --grade
nice -n19 "$py" -B scripts/report_local_shape_execution.py "$star"
nice -n19 "$py" -B scripts/audit_shape_motion.py "$star" "$paired"
nice -n19 "$py" -B scripts/audit_shape_area.py "$star"
nice -n19 "$py" -B scripts/check_local_shape_cuts.py "$star"
nice -n19 "$py" -B scripts/bound_shape_partners.py "$star" "$paired" "$refs"
"$py" -B scripts/plot_local_shape_prior.py
"$py" -B -m pytest -q -p no:cacheprovider tests/test_local_shape_prior.py tests/test_local_shape_report.py tests/test_local_shape_execution.py tests/test_shape_area.py tests/test_bound_shape_partners.py
```

The `twice` function runs ranks 1–8 and 113–120 with `--first`, then the entire 500. For a saved study, verify in place as follows. Dropping `--first` on the second line repeats all geometric assignments.

```bash
nice -n19 "$py" -B scripts/local_shape_prior.py "$star" "$paired" --published
nice -n19 "$py" -B scripts/grade_local_shape_prior.py "$star" "$paired" "$refs" --first --replay
nice -n19 "$py" -B scripts/report_local_shape_prior.py "$star" --published
nice -n19 "$py" -B scripts/report_local_shape_execution.py "$star" --published
nice -n19 "$py" -B scripts/audit_shape_motion.py "$star" "$paired" --published
nice -n19 "$py" -B scripts/audit_shape_area.py "$star" --published
nice -n19 "$py" -B scripts/bound_shape_partners.py "$star" "$paired" "$refs" --published
```

For initial drawings the counts table sums all columns except `max_um`, which is the largest motion across the subset. `mean_um` sums per-design mean vertex L1 changes, `peak_um` sums per-design maxima and `peak_gt_10mm` counts maxima above 10 mm after rounding to micrometres. Support is a property of the available bank repeated for each arm. In effects tables, binary outcomes are in percentage points, IoU and F1 are parts per million, and other differences are means in the original units. Independent geometric scores use the updated mapping. The two fixed columns count seam changes under Free's original mapping. The stages table partitions gains and losses in feasible programs by the first unmet condition on the other side. A loss in `feasible` there is specific to the movement constraint after earlier stages passed.

[Joining consecutive stitches](continuous-contacts-results.md) checks whether different subdivision explains the apparent need to change partners.
