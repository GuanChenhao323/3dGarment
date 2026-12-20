# Matching more stitches can leave fewer feasible patterns

[Protocol](assignment-prior.md) · [Counts](../reports/assignprior_counts.csv) · [Paired effects](../reports/assignprior_effects.csv) · [First failures](../reports/assignprior_stages.csv) · [Candidate ceiling](../reports/assignprior_pool.csv)

**Keep Role as the comparator.** In the primary comparison, Combined acquired ten complete geometric correspondences and lost six. Only one of the ten also recovered every instruction, and that case required more than 20 mm of motion in the linear model. Combined lost six feasible correct programs and acquired none. One loss followed from incomplete correspondence. The five others still recovered the commands but required more than 10 and at most 20 mm. The paired change in complete matches was +0.8 percentage points (95% interval −0.89 to +2.41). The change in feasible programs was −1.2 points (−2.22 to −0.39). The latter failed the development gate, so we did not expand to full post-projection scoring on all 500.

## Paired initial drawings

The Typed Sum planner (1212) generated the same masks, partners and commands in all rows. Adaptive replaces Free's learned vertex model with a model trained to separate panel assignments that violate sewing incidence. Both models use the same unlinked closure at inference. Role applies the [local covariance estimator](local-shape-prior-results.md) to Free, Combined applies it to Adaptive. This distinguishes the effect of the vertex head from the effect of regularizing its coordinates. It also explains why the earlier [Joint planner experiment](orbit-results.md) with a different closure gives different counts.

| Decoder | Complete /500 | All commands correct | Also feasible | Cutting failures | IoU | Stitch F1 | Complete /111 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 95 | 76 | 77 | .74219 | .76174 | 4 |
| Adaptive | 191 | 94 | 68 | 75 | .74073 | .76345 | 5 |
| Role | 185 | 94 | 85 | 32 | .74692 | .76134 | 5 |
| Combined | 189 | 94 | 79 | 33 | .74600 | .76531 | 6 |

All 500 generated successfully in each row. Feasibility refers to the hard linear inequalities on the emitted commands within a 10 mm maximum L1 movement from each initial drawing. This test omits cutting and reassignment. Changing decoders can move vertices considerably before this budget applies. Combined moved at least one vertex by over 10 mm relative to Free on 477 designs, with a largest displacement of 612.309 mm. These are independently decoded starting coordinates. They do not constitute small edits of Free.

Perfect per-design selection between Role and Combined would recover 195 complete matches but still only 85 feasible correct programs. With a choice of all four heads, 88 of 500 have a feasible correct candidate. Adding all 87 distinct secondary plans across the five occupancy policies raises complete coverage from 202 to 205, while feasible coverage remains 88. Each bound uses references for selection. None reports an inference-time gain.

## What happened to the six-panel contour?

[Trace](../reports/assignprior_trace.csv) · [Assignment costs](../reports/assignprior_maps.csv)

We enumerated the 720 panel permutations of the [shared structural hit](occupancy-execution-results.md) and allowed cyclic edge shifts without reversal. Exactly one panel permutation preserves all edge positions, directions and instructions. Each decoder's independent panel assignment differs from it on two panels. Fixing just their assignment and letting the normal geometric edge matcher select edges increases matching from 12 to 20 of 20 stitches in all four drawings. Imposing this assignment increases summed centered Chamfer cost by 3.669, 3.623, 4.581 and 4.679 mm respectively in table order. This eliminates a tie as the explanation. The two-panel exchange remains a failure under the unchanged independent metric.

## Projection on unfamiliar contours

[All controls](../reports/assignprior_transfer.csv) · [Execution](../scripts/transfer_assignment_prior.py)

Across the 111 unseen targets, seven images had a complete initial assignment under any of the twenty combinations of planner and decoder. We executed all 24 distinct complete inputs across those images using the same equality, training mode and predicted requests and checked raw geometry. An incomplete initial assignment precludes verification by definition. No design in the 42 novel graphs matched completely. No additional complete match from Adaptive or Combined relative to its corresponding control yielded a verified design.

On the original planner, Combined raised complete matching on the 111 from five to six versus Role. Four of six recovered the target commands and only one was feasible. That design passed T2 and cutting under the predicted requests but lost three stitches on rematching. The training mode verified the geometry there while failing one of its own requests. This is the difference between satisfying the independently transferred requirements and correctly generating them. With predicted requests there were zero joint passes across all twenty combinations. The [solver diagnostic](assignment-motion.md) tests whether a smaller displacement can preserve the initial match.

## Reproduction

Use the [Typed paths and twice function](typed-links-results.md#replay), the [Free weights](forest-results.md#reproduction), the [Adaptive weights](orbit-results.md#reproduction), the [local shape archive](local-shape-prior-results.md) and the [occupancy archive](occupancy-execution-results.md#replay). Use the project interpreter on one CPU thread. Keep all per-design files on the research server.

```bash
twice scripts/draw_assignment_prior.py "${d[@]}" "$transfer/full/relations" "$receiver/full" "$pool/vectors_81af82e1/full" "$paired" "$star"
twice scripts/grade_assignment_prior.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/report_assignment_prior.py "$star"
nice -n19 "$py" -B scripts/trace_assignment_prior.py "$star" "$paired" "$refs"
twice scripts/transfer_assignment_prior.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/audit_assignment_menu.py "$star"
nice -n19 "$py" -B scripts/audit_assignment_menu.py "$star" --published
nice -n19 "$py" -B scripts/report_assignment_prior.py "$star" --published
nice -n19 "$py" -B scripts/trace_assignment_prior.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/transfer_assignment_prior.py "$star" "$paired" "$refs" --published
```

The first two scripts support `--replay`. The first stage reproduces Free and Role for each primary image. The 16 pilot images also repeat their original independent geometric matches. The transfer pilot takes the first two unseen images with eligible drawings. The transfer archive stores the three projected solutions and their proof records. The transfer report counts T2 and all other intermediate outcomes only within complete initial assignments. Its verified and joint columns use the full denominators because the evaluator requires initial completeness for either success. Incomplete cases can still pass T2, so the conditional T2 counts cannot estimate overall T2.

The counts file sums measurements over designs. Divide the IoU and F1 totals by the group size and by one million. Vertex movements use the raw Free drawing as the origin. They cover the change of decoder before the 10 mm solver budget applies. Effects are means, with binary outcomes in percentage points and fidelity in parts per million. Up and down count positive and negative differences per design. Interaction equals (Combined − Role) − (Adaptive − Free). Intervals use the 2.5th and 97.5th percentiles of 10,000 resamples of whole reference contour groups. Only one fixed model fit is evaluated.

[The subsequent projection experiment](assignment-motion-results.md) tests the tradeoff on the same 24 complete outputs.
