# How many distinct sewing graphs can four plans cover?

The [Joint model](boundary-bundles.md) recovered 134 exact contour graphs on 388 development images, including two of the 34 new panel multigraphs. In 32 of the 34 cases the required local masks and link groups were available. We ask whether competing subdivisions of the same structure consume a limited search budget. This is a development study. Both the optional panel slots and the local vocabulary come from training.

## Frozen plan before scoring

Start from the exact stored Joint solution. Retain its scores, feasibility constraints and local vocabulary. Produce up to four candidates per design and search mode. Rejections or search limits stay in the denominator. Both modes solve up to three further discrete optimization problems, though solve times can differ. Enumeration removes choices exceeding a trial total cost threshold. Costs are nonnegative after subtracting each logit from its group maximum. A feasible optimum below the threshold therefore cannot be improved by any discarded option. Expand the threshold if that check fails.

* Ordinary excludes exactly the previously selected option vectors.
* Graphs excludes every option vector with the same presence bit per named panel and stitch count per named pair as any previous candidate. Changing orientation, contour subdivision or occupied addresses alone cannot satisfy this exclusion. Different named alternatives can still be isomorphic anonymously.

For each earlier candidate, sum the selected indicators of its equivalence classes over all groups. Require this sum to be strictly smaller than the number of groups. Exclusivity within each group makes this a single linear inequality. Every new drawing must still use each selected sewing address once.

**Primary diagnostic.** Compare coverage of the correct anonymous incidence graph among four Graphs and four Ordinary proposals, reporting the 34 unfamiliar graphs separately. Check exact oriented contour graphs and intermediate stages as well. A hit among the proposals is an upper bound with target access. The practical test is whether selection improves incidence over Joint and preserves exact matches. Report changes in both directions. Rank and score all 388 designs, the 76 unseen structures and the 34 unfamiliar panel graphs.

**Single-model selection.** For each candidate sum the log probabilities of its named presence and pair-count decisions. Each such probability sums the softmax probabilities of matching fine options in that group. Break ties by the original joint score and list order. This is a product of local marginals. It does not integrate over globally feasible configurations.

**Additional ranking models.** Compare two matched anonymous sequence networks, trained on measured lengths or on construction declarations. Both use exactly the same candidate actions. Score all actions including the end token using the unmasked training likelihood. The main additional score adds the log likelihood ratio for the current image versus the arithmetic mean likelihood on eight fixed training images to the original Joint logits. This tests whether image-specific evidence helps select rare combinations without counting common sequences twice. We choose the same eight images by seed 1215 before opening scores. A control adds the unadjusted sequence log likelihood. Ranking costs an extra model and extra forward passes. Its scores never use a reference pattern. The effect of procedural supervision can enter through shared training features. No predicted instruction is executed during ranking.

If proposal coverage improves but selected incidence or exact coverage stalls, address selection or continuous drawing evidence next. If both improve, send selected plans through the same contour predictor and compare independent verification with the original Joint results. A change confined to named rosters is insufficient. Keep the 2,000-image reserved comparison unchanged.
