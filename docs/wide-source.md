# S257. Does a longer list change what the image decoder selects?

The [depth audit](source-selection-results.md) used references to inspect coverage after the four-source run. This is a follow-up on the same development images. Freeze the decisions below before running the new decoder. No new fit, test split or statistical confirmation.

## Prediction

Replay S256 Height on the same 500 images with its 10,000 training rows. Extend the Greedy and Top policies to 64 distinct training rows. Check their first four indices against the sealed four-source generation for every image. Replay the four-source decoder on the first eight. For both new lists, preserve the S256 mask before pooling, exact cover, class medians, and first matching source copy alternative. Save lists, raw scores for a later conditional audit and complete decoder outputs in private storage. Do not read labels or the earlier depth analysis when generating. Run eight images, check replay, then seal all 500 before scoring.

## Scoring and decision

Reuse S256 grading, respecting renaming and cyclic order, for every attempted design, counting failures as misses. Report both list lengths for both policies and unrestricted Height across 500 / 111 / 42. Count signed orders, types, directed roles and programs including 3 mm amounts. Compare Greedy64 against all controls by paired gains and losses and the existing group bootstrap. Use medians for the decision. Report copy separately.

Advance Greedy64 to geometry only if on 42 new panel graphs it gains at least three signed orders over Height, beats Greedy4 and Top64 on signed order and beats Height and Greedy4 on complete directed roles, while losing at most five signed orders and two full programs on 500 relative to Height. Otherwise stop increasing list length if the main failures remain after candidate coverage. Do not tune the rule on this run.

## Label-assisted diagnosis

After sealing, match both lists exactly against the depth audit on the 42 new graphs. For the 24 Greedy64 cases with shared-scale support, count first losses at panel count, stitch count, incidence, signed order, type, donor and amount. Compare Height and Greedy4 on those same cases. Also force the exact named masks, edge partners and flips wherever supported on the 42. Among compatible storage orders select the highest pooled logit, then the highest available typed score, recompile and check against the fixed names. Report type, donor and median successes, including a separate denominator where the right directed role is offered. This uses the reference layout. It cannot be counted as image generation. If roles still fail under fixed layouts, inspect local role evidence before designing any continuous amount predictor. Otherwise prioritize layout selection.
