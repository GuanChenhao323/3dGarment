# Blind recombination of spatial proposals

The [regional experiment](quadrant-plans.md) found 378 of 500 reference graphs somewhere among three whole drawings and 437 after reference-assisted recombination. The following development test asks if previously unselected correct structures can win without the reference. No new fits. Use only the three sets of per-image logits, choices and training menus. Do not read reachability flags, graph types, counts, declarations or the earlier diagnostic in the decoder.

## Comparisons

Normalize each model's logits separately within each panel or stitch group over the full training vocabulary. Use two costs. Product averages the three log probabilities. Mixture takes the logarithm of the arithmetic mean of the three probabilities. The latter allows one model to support a choice strongly even if another assigns negligible mass. Negate each score and subtract its group minimum. Candidates include absence. Preserve the chosen option of each model and both of its top two options in every group. Enforce original exact cover, length and topology constraints.

Under each cost, first choose the least costly of three actual complete proposals (tie order Mixed, Local, Principal). Then minimize over all consistent recombinations in the combined menu, with the original 2,000-node cap. Count timeouts and invalid plans as failures. Run the first 16 pilot ranks and reproduce them across all 500. Seal predictions before grading.

## Decision

Primary contrast is Mixture recombination against Mixture whole. For Product apply the same comparison as a diagnostic. Report signed contours, oriented order, correct counts and anonymous multigraph accuracy. Track how many gains use the 59 opportunities unreachable by selecting any original whole prediction, along with losses on the 378. Repeat for 42 novel graphs and 111 unseen contours. Use paired design and signed-contour 95% bootstrap intervals on 500 with seed 1212 and 10,000 draws. Advance Mixture only if both lower limits for the primary graph difference exceed zero, at least three of the 59 opportunities are recovered, and signed contours and novel graph totals do not fall below Mixture whole or Mixed. Also require more than the strongest individual graph total of 325. If it fails, retain these as structural controls and avoid further tuning of this pool on the development split.
