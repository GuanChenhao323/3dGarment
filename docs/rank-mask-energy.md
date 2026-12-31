# S431. Reweighting repeated evidence for free edges

Start from the frozen Height image model on all 500 development inputs, including 111 unseen contours and 42 unseen panel graphs. This is a discrete generation screen. No E1 queries, continuous coordinates or reference-conditioned predictions. Use the first eight inputs for implementation checks and replay before the inclusive full set. No refit.

## Question

One change to a panel mask can change the addresses predicted by several connection heads. Does counting all these scores at full weight hurt recovery of the complete boundary? Earlier [paired decisions](free-positions-results.md) used a different predictor and did not enforce the entire named bundle vocabulary. Here each active slot can take any training mask for that slot with the same number of sewn edges. Keep each partner, direction and flip at its original sewn rank. Each transported link bundle including loops must also occur at that named location in training. Allow combinations absent as a whole. Do not move the first sewn rank cyclically. The original assignment is feasible.

Form a discrete optimization with panel variables, unary mask logits and pair potentials from the transported bundles. A loop contributes once as a unary term. Use exact max-sum elimination with traceback. Resolve equal scores deterministically. Verify every returned assignment with the original decoder. Marginal link scores sum out all typed refinements in probability space. Peak takes the largest typed logit instead. Always read the highest scoring command vector at the chosen addresses.

* Height keeps the original optimum. Verify its marginal score by solving again at unit link weight.
* Mask retains legality and removes all link scores.
* Balanced assigns each link the mean of reciprocal numbers of active bundles incident to its two panels, counting a loop once. Keep all panel scores unchanged.
* Peak uses Balanced weights and commits to one command vector during optimization.

Grade only after sealing all proposals. Primary comparison is Balanced against Height. Advance to drawing only for at least five net gains in exact discrete contours on 500 with no loss of exact contours on 42 and no loss of complete named programs on 500. Report the Mask and Peak contrasts as secondary. Keep the original denominators and track paired gains and losses, collapsed free intervals, exact contours, complete address and rule matches. Check signed order invariance independently.

## Diagnostic with reference access

On signed hits, test if a compatible cyclic component correspondence exists under successively stricter conditions. Allow arbitrary free runs, then only same-degree training masks, then enforce all transported bundle choices as in generation. Use a single consistent correspondence across a connected component and a bijection of components. Verify positive witnesses by canonicalizing the reconstructed contour. Separate missing interval presence from incorrect positive subdivision. Repeat the diagnostic separately on the six reference-selected outputs of [S430](band-count-shortlist.md). They never enter the image-only comparison. If legal support is small relative to mask support, address encoding is the next target. If nearly all supported failures survive the additional check, prioritize the decision among alternatives.
