# S455. Do changes shared across training designs transfer to a new panel graph?

[S454](count-challenge-results.md) could only propose a change if a single pair already favored it. Here we allow several counts to change together, even if every local change lowers the score. We test candidate availability before training a selector.

## Construct actions on training data only

Collapse the 10,000 training programs to distinct vectors of pair multiplicities within each set of panel names. For each ordered pair of different vectors on the same set, extract every changed pair with its before and after counts. **Whole** keeps that entire change. **Connected** splits it into components joined by a shared panel, including self seams. **Single** splits it into individual pair changes. Deduplicate each vocabulary globally. These are observed differences, with no claim that the garments arose through an editing sequence.

Apply each action to the same Height prediction. Every affected panel must be active and each before count must match exactly. All other counts and the predicted panel set are fixed. Rank by the sum of the changes in independent log count mass over affected pairs, with lexical ties on the ordered (slot, before, after) list. Keep up to three per vocabulary without replacing infeasible choices. Reoptimize masks, edge addresses and flips by the original image score and recompute instructions. Cache identical interventions across vocabularies. Retain failures, including any limit at 2,000 nodes. Seal the action lists and the resulting plans before grading.

## Decision

For each arm retain Height plus up to three proposals. Report per-metric reference choice on all 500 development designs and nested groups of 111, 42 and 26. Also measure whether the exact named count change appeared anywhere before truncation, in the top three and in the legal plans. A named hit requires the same panel set. Separate new graph matches absent from the entire S454 list and count how many new graph matches use a change of at least two pairs. Missing options and rejected actions add no successes.

Advance a vocabulary to a selector experiment only if it adds at least three graphs and two signed orders on the 42 relative to Height, with at least two graph gains beyond the S454 pool. Prefer a grouped vocabulary over Single only if it adds strictly more graphs on 42. Otherwise check the pre-truncation named support before investing in a ranker. These data cannot establish a blind improvement.

In [Learning to Search for Executable Patternmaking](https://arxiv.org/html/2610.21579v1), ranking is compared inside a common bounded search. We hold the attempt budget and compiler fixed while changing the allowed actions. The actions here operate on predicted multiplicities and have no access to a target pattern at generation time.
