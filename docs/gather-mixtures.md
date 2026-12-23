# S89. Can any selector of the predicted gather ratios close the gap?

[S88](deleted-gathers-results.md) improved individual requests without improving whole designs. Before training any gate on these predictions, bound what it could achieve. This is a privileged development diagnostic on both frozen plans. Do not access E1 or generate new predictions.

## Three levels of selection

Use Original, Frequency, Point, Direct, Fitted and Deleted. Exclude Shift throughout. Preserve each first layout, all stitch partners, the directed roles and ease limits when choosing ratios. For each input compute the following nested sets.

1. Original is already correct.
2. Some one of the six lists is correct.
3. Some choice of one of the six values independently for every gather gives a correct whole program.
4. Some value between the minimum and maximum of the six, independently at every gather, gives a correct whole program. This covers all per-seam convex blends, even without catalog rounding.
5. Arbitrary exact ratios distinctly per gather suffice, still without editing any ease limit.
6. All roles and directions match when both ease limits and ratios are unrestricted.

Search a single consistent cyclic correspondence for the whole program at each level. Constrain the matching domain by feasible instructions at both ends. Permit renaming and rotation under the original S86 convention. No summing separate per-seam best matches. Reconstruct every successful mixed or relaxed list and pass it to the independent checker. Require zero unresolved searches and verify nesting. On the masked S87 alignment separately count the number of gathers with at least one hit, along with unique hits contributed by each reader. Retain the 500, 111 and 42 denominators and paired group intervals.

## Decision

Favor a selector only if independent discrete selection on Old/Old could recover at least half the additional designs that arbitrary gathers could recover over Original, while improving over Direct by ten or more on both generators. Use the same rule separately for interpolation if discrete selection fails. This threshold tests whether it is worth learning weights on these fixed candidates. If neither passes, stop blending these estimates. Prioritize new observation or representation capacity. The arbitrary-ratio comparison may exceed the single masked assignment used for the S87 operation swaps. None of these bounds are generation results.
