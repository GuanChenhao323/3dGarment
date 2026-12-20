# Placing a predicted value at a new seam

The [activation test](material-slot-acceptance-results.md) left seven potential complete programs unresolved. This exploratory test keeps the same 500 generated first proposals and two proposed values. Preserve Adaptive's roles and the existing default chosen by Select when possible. No additional numerical proposal, new role, deployment solver or reserved input.

## What would an ideal assignment change?

Grant the reference any signed cyclic mapping consistent with the graph. Score four sets of permissible choices at fixed roles.

* Default plus its assigned new amount, as in the individual activation test.
* Either compatible original plus the assigned new amount, without moving it.
* Default plus either new amount of the right type even at an unassigned stitch.
* Either compatible original plus any new amount of the right type.

The middle cases are alternatives. Report all four intersections among the seven unresolved designs, distinguishing the five newly supplied cases where relevant. Independently reproduce both endpoint counts for every image.

## Learned placement

For every directed stitch and each proposed value of that type, predict the change in the binary 3 mm label between default and candidate on the 2,000 internal training designs. The proposal and its existing uses on those designs come from the separate 8,000 fit. Give one vote per candidate and stitch. Use only the observable commands, their agreement with Frequency and independent-grid outputs, current binding and aggregate usage. Compare Local with a second model that additionally sees how often the candidate's other uses touch the same donor panel, receiver panel, panel pair or same original number, nearest boundary distances and degree information. Pad the local model with zeros at the same width. No design identifiers or raw panel names are features. Both networks use the same CPU seed 1212, two hidden layers of 48 and 24 SiLU units, 20 passes of AdamW at .003 with batch size 256 and mean squared error. Standardize features on the internal fit. Each instruction chooses the new amount with largest strictly positive predicted advantage, keeping the default otherwise. Also restrict the contextual model to previously allocated edges and their own value as a control. Keep failures. Run a small training check, seal eight predictions then all 500 before grading.

Advance Context to drawing if it reaches at least 118 programs, beats both Local and restricted Context, and loses no net full programs on either the 111 or 42 subsets against Adaptive. If fewer than three of the seven losses can be recovered through new placement alone, direct future work to the alternative original values or the proposal stage. If there are opportunities but no net benefit, distinguish missed placements from loss of prior successes. Treat every reference-selected result as diagnostic.
