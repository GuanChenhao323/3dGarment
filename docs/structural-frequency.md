# A prior adjustment before enforcing exact cover

In the [native drawing audit](native-matching.md), count failures precede most assignment failures on unfamiliar contours. A [reference-assisted menu test](local-recombination-results.md) showed that all 42 novel graphs can be expressed by the local vocabulary. Investigate whether image evidence is overwhelmed by the prior on a panel's degree or on the number of stitches joining two selected slots.

Apply the post-training idea of [Menon et al.](https://arxiv.org/abs/2007.07314) to structural choices. A post hoc adjustment for a structured output under exact cover has no guarantee from a balanced single-label objective. We are testing its effect on a fixed natural split. In particular, overestimating rare panels could make generation worse.

## Blind decisions

Reuse the three Typed and three Marginal models. Recover structural logits by log-sum-exp over the operation classes. For each panel slot and each unordered pair, count occurrences of each available option in the original 10,000 training programs. Add half an occurrence per fine option. Pool smoothed counts by degree (number of sewn edges on this panel) and by multiplicity (number of parallel joins for this pair). A missing panel differs from a present panel with zero sewn edges. Score boosts are negative one-half log counts, up to a constant per group.

* Base retains the original exact cover.
* Count adds the pooled correction equally to each option in a bucket. This preserves all within-bucket orderings.
* Detail uses the correction for frequency conditional on that bucket. It changes choices of masks or specific connections including flips within the same count. Under exact cover this can also change the winning totals.
* Fine adds both, equivalent to a half-strength fine log-prior correction.

Keep absence eligible, use independent unchanged local operation logits or the original training modes after structural selection, and no new parameters or retuning. Replay each original plan's objective, commands and drawing actions. Verify the count identity and full vocabulary. The original solver limits and all failures remain in effect. Use train counts only, never reference degrees, test frequencies or target panel names during decoding. Start with the original 16 development ranks then all 500, sealing predictions separately from evaluation. No change to E1.

## Decision

Primary structural test is Count versus Base on the 42 novel multigraphs, with the original 111 unseen signed contours and full 500 as safeguards. Report all four policies on matched counts, multigraph, oriented sewn order, exact signed contour and correct operations at named addresses. Include signed count errors, rejections, paired graph gains and losses, and 10,000 paired and signed-contour bootstrap resamples after averaging over fits per image, separately by training family. The image sample unit remains one design.

Advance Count to geometry only if Typed improves the mean novel graph count by at least three, improves unseen graph recovery, loses no average graph, oriented or exact matches or named complete programs overall, and the novel graph direction repeats under Marginal. Detail and Fine diagnose where the effect arises. Do not pick a different correction based on these data alone. If the adjustment produces too many panels or stitches and fails the screen, distinguish the role of adding absent groups from the role of changing positive counts before designing another generator.
