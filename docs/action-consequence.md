# S235. Train role scores on the length consequences of each command

[S234](donor-transition-results.md) localized 19 of the 20 net reductions in false gathers to ease seams. Both readers still classify equality and directed ease together at construction. A gather request can fit a short ease seam within tolerance or badly violate a long one. Does conditioning the training penalty on the specific allowance and amount improve the decisions? [EASE, Eq. 8](https://arxiv.org/html/2606.29419v1#:~:text=Length%20compatibility) uses the squared difference between corresponding seam segment lengths in a garment design optimization. Here the desired relationship itself varies. Ease refers to a directed length allowance in our harvested labels, distinct from garment fit relative to the body.

## Three local alternatives during training only

Take the original arcs of each training stitch, with sum of lengths S in mm. Use the encoded training layout with anonymous addresses and the frozen Separate fractional medians at the two possible donors. For the equality action assign S/2 to both edges. For a gather with ratio r assign S r/(1+r) to the donor and S/(1+r) to its partner. These are hypothetical allocations for a single seam. They conserve its total length, ignoring shared vertices, motion limits and other constraints. No claim is made that the actual projector preserves S.

Evaluate each allocation against the independent training declaration using the same directed residual as the checker. For reference donor length D, receiver R and multiplier u this is |D/u − R| for a gather and max(0, D/u − R, R − D) for ease. For plain use the absolute length difference. For residual h set q = max(0,h − 3) / (3 + max(0,h − 3)). Penalize a decision by the positive excess of q over the value obtained by choosing the labelled role. Plain and ease use equality as their labelled construction role. The cost of a correct role is zero even if its median is inaccurate. Save only the training cost digest, summary and checkpoints. Compute the same arrays for all arms, without any validation geometry.

## Matched models

Reuse the S224 frozen inputs, three-logit equivariant correction, batches, initialization, 12 epochs and optimizer. Keep the per-design mean cross entropy. Add the mean over that design of the predicted categorical expectation of a fixed three-action cost. Use four arms.

- CE, zero additional cost. Require reproduction of the S224 CE model tensors.
- Flat, unit cost for choosing a different role.
- Permuted, shuffle the consequence vectors once within each of the five program codes (plain, two ease directions, two gather directions), seed 1212. This preserves role-specific cost distributions while breaking individual correspondence.
- Local, use the actual cost at each seam.

Pilot on 128 designs for two epochs, checking exact replay before fitting on the original 10,000. At inference use the same 500 Joint first plans, image features and frozen amount medians. Decode the largest logit, with the original tie rule. Seal all outputs before testing. Local, Flat and Permuted have no access to reference roles or arc lengths at inference.

## Decision on development images

Reuse both fixed transfers from S234. Compare Local to CE, Flat and Permuted. On the 10,158 geometrically matched addresses report false gathers on plain and ease, missed gathers and reversed donors, and matched correct roles. Keep unmatched addresses separate. Include all 500 images in complete geometric role, signed role and signed amount counts. Also report the 111 unfamiliar contours, 42 novel graphs and 296 separated cases. Compare paired gains and losses in complete roles and amounts, and paired differences in false ease gathers per image, resampling generated plans 10,000 times at seed 1212. Revisit the 73 extra and 66 useful gathers from S233 descriptively.

Send Local to a geometry replay only if it reduces matched false ease gathers compared with all three controls, has at least as many correct matched roles, complete geometric roles and complete signed amount programs as CE, loses no complete signed roles against any control, and keeps at least 63 of the 66 useful directions. Treat a cluster interval spanning zero as inconclusive. The two assignments are fixed diagnostics. They cannot establish execution or an independent T2 gain. Keep the original drawing model unless these tests and a subsequent redraw justify a change.
