# S209. Which designs actually distinguish gather amounts?

[Initial construction](closure-localization-results.md) compared Predicted with Equal on 500 images using one Free-selected signed map. [Neutral projection](gather-opportunity-results.md) compared the same two command sequences applied after drawing, using independent geometry matching. The two net gains are similar. Their endpoints differ, so a shared win measures overlap, not successful transfer through a common pipeline. Use sealed inputs only and keep every design.

## Reference-defined demand

For a target gather of ratio r and fixed receiving length y, the allowable donor lengths form the interval [r(y − 3), r(y + 3)] intersected with nonnegative lengths. For another ratio c the intervals are disjoint exactly when |r − c| y > 3(r + c). Equality at the boundary permits a common length. A design demands a distinction from 1.10 when at least one reference gather has disjoint intervals with c = 1.10 at the target receiving length. This sufficient test of separation is independent of model output. It differs from checking whether a single proposed amount satisfies a 3 mm instruction tolerance. A generated receiver can have a different length.

Partition targets into no gather, at least one disjoint from 1.10, disjoint from equality on at least one gather but never disjoint from 1.10, and the rest. Disjointness from 1.10 takes precedence. This is a sensitivity analysis, not a redefinition of success.

## Paired comparisons

On all 500 and within each partition, count target signed-order matches, 20 mm Free location matches, Predicted location matches, simultaneous passes for each closure and Predicted wins and losses versus Equal. Keep the original 3 mm checks, cut test and 20 mm global RMS. On compatible maps separately count recovery of all gather sites, correct sides, and then acceptable amounts under the original instruction test. Include spurious gathers in the site test. For each Predicted win, recheck the very same measured lengths after replacing only reference gather ratios by 1.10 or equality. Record how often a win excludes those alternative labels, and whether Predicted also recovered every gather instruction. No regenerated drawing, optimization or rematching is allowed. Do not conflate this with the [construction intervention](closure-lookup-location.md).

Cross-tabulate paired wins, ties and losses with neutral signed verification on the same image. Recompute both contrasts with the same two cluster definitions. Full contour keeps free edges (325 groups). Signed sewn order removes them (262 groups). Report net-positive and net-negative groups, the largest contribution, effect when weighting groups equally, worst remaining net when omitting any one group, and 95% intervals with 10,000 cluster resamples and seed 1212. Reproduce the published primary effects before interpretation.

## Decision

For the subgroup separated from 1.10 report how many are lost at each of signed-order recovery, Predicted location, gather sites, sides, amounts, then combined checks. Scope is a sequential accounting with location before commands. If more are lost before command checks than in command checks, prioritize shape and address recovery over another scalar estimator. Otherwise identify the largest command loss. Do not claim that 1.10 is universally adequate from ties on designs whose references cannot separate the alternatives. All subgroup work is exploratory.
