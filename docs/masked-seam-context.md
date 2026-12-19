# Can the surrounding pattern identify the intended operation?

[Editing disagreements](locked-edge-results.md) revealed a reversal. The emitted role was often right on initially failing joins and often wrong on initially passing ones. A rule that keeps ratios when either declaration fits the raw lengths did not beat equal repair. We test a different source of evidence on **whole generated drawings**. Before acting on a length discrepancy, read the other boundaries around the two stitched edges. The candidate stitch's own lengths may encode both design and generation error.

## Learned comparison

Train on the same 10,000 program training patterns. One training case per stitch. Represent each side by a rooted cyclic boundary neighborhood extending three edges each way, retaining order. Use panel size and incidence, parallel and loop structure, flip, local edge kind, sewn/free and partner context. Length channels are log arc lengths for boundary edges and their mates. Mask **both** target addresses everywhere they occur in the neighborhood, including short cycles and self seams. No panel names, absolute edge indices, coordinates, reference correspondences or input images enter the classifier. The drawing was generated from the image. Other lengths may correlate with the missing ones, including through shared endpoints. This tests removal of the two scalar lengths.

Use the same two-hidden-layer MLP with 64 units per layer. Apply it in both side orders and average logits after swapping donor classes back. Predict equality, ease in either direction or gather in either direction. A tied top pair of opposite donors falls back to equality. Fit all models with identical initialization, batches, cross entropy, seed 1212, AdamW, batch size 2048 and 12 epochs. Pilot 128 patterns and two epochs. Do not tune on development grades.

- Context is the primary masked reader trained on procedure labels.
- Visible restores the two lengths at all occurrences.
- Structure suppresses every length channel.
- Measured uses Context inputs with labels inferred from training lengths by the frozen 1 mm equality and 1.1 ratio rules.

All four see the same training examples. The same frozen Contour estimator reads generated lengths to set a number **after** a directed role has been chosen. This includes Measured, isolating supervision at the role stage. The additional CPU reader is a downstream intervention, outside the reserved matched-adapter comparison.

## Execution and decision

Use both generated sets of 500 development designs and no reference geometry at inference. Geometry is primary because its adapter produces no instructions. Repeat on Program drawings after removing their commands from classifier inputs. Keep every original rejection. Freeze all role predictions and solve each distinct request under the original Contour and Tight execution and 10 mm budget. Pilot ranks 1–8 then seal all 500 before grading. Compare to the frozen lookup on the same drawing and the separate emitted or continued reader. Independently check the original address map, nonlinear requests, cuts and rematching. Keep the 111 unfamiliar contours and the original denominators. Report both directions of change and paired 95% design intervals with 10,000 draws and seed 1212.

Advance Context beyond this screen only if, on Geometry, it improves joint and verified designs over lookup, improves joint over Visible, Structure and Measured, loses no T2 passes, adds no cutting failures and loses less than .001 in mean IoU and stitch F1 against lookup. Require positive net joint change over lookup on Program for cross-source support. Distinguish policy effects on complete instruction recovery and geometric verification. If local hits improve without whole gains, separate the complete and incomplete inputs and inspect role errors and geometric failures before expanding the study. None of these analyses may modify the reserved inputs.
