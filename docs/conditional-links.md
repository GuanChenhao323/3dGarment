# Conditioning link choices on the occupied boundary

## Development plan

Of 111 development targets absent from the training set under the signed contour key, the earlier free image generator got 17 stitch counts and seven oriented orders right. We test a change to the [optional panel decoder](boundary-bundles.md). Its vocabulary covers observed local pieces and permits new combinations. This is a topology study within that vocabulary. It cannot establish that an arbitrary new outline can be generated. No reference part names, dimensions, masks, topology or declarations enter inference. We use the frozen image scores, without retraining. No reserved inputs are used.

The original Joint objective adds a logit for each panel mask and for each group of seams between a pair of panels. An exact-cover equation already makes every selected link position agree with its panel's mask. Both predictors can therefore contribute evidence about the same occupancy event. Test whether conditioning the link score on that occupancy improves the selected panel graph.

For panel p let M be the set of occupied positions. Consider every option of each incident pair group, including absence. Its local contribution is a set of positions on p. A loop contributes both ends. Give each option log weight equal to its link logit, doubled for a loop. Define Z(p,M) by summing exponentiated total weights over assignments that cover M once and leave all other positions free. This is a local sum. The opposite panels need not be compatible in this sum. Under the actual global assignment every chosen link must agree at both ends.

For a feasible drawing, give each panel its original mask logit plus half the conditional log probability of its incident choices given M. Thus non-loop link logits are counted at two panels and loop logits twice at one panel. The score is exactly the old sum minus half the sum of log Z(p,M). Group constants cancel. The correction only changes unary mask scores, so the old integer constraints still apply. Evaluate local sums by disjoint set union in log space. Use a brute-force test on small stars with loops, alternate orientations, gaps and distinct masks sharing the same occupied positions.

Compare three policies on the identical 500 images.

* Joint reuses the original score.
* Half multiplies every link logit by 0.5 while leaving panel logits alone.
* Conditional uses the formula above.

Keep all failures. Retain the existing 388-image comparison separately and require exact agreement with its archived Joint actions and structural scores. For the other 112 images generate Joint with the identical model. Use the first eight of each source range as a pilot and replay them before the full run. Records store the frozen image position, model and code hashes, scores, actions and status. Seal choices before independent scoring.

The primary endpoint is panel multigraph agreement on 500 images. Report paired gains and losses versus Joint and Half, panel count, stitch count, oriented sewing order, full contour graph and rejection counts. Also report the 111 unseen signed contour targets, the 62 unseen oriented orders and the earlier 34 unfamiliar multigraphs from the 388-image study. Distinguish graph agreement from faithful drawing, instruction execution and independent garment verification. If Conditional increases incidence over Joint without reducing oriented agreement on unseen targets, advance it to independent geometry and verification. Otherwise retain Joint and use the disagreements to locate the decision that fails. No threshold tuning on the development results.
