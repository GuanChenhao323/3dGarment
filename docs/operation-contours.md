# S404. Do predicted seam operations help draw the panel before projection?

The [width exclusions](outline-width.md) show that copying or uniformly scaling the two 8B outputs leaves missing panel shapes. Change the continuous generator. [SewFusion](https://arxiv.org/abs/2609.23548) separates topology from continuous panel generation. [Panelformer](https://ericsujw.github.io/Panelformer/) models related panels under occlusion. Here the question is whether a seam operation attached to a particular position helps predict the outline there. This is a new development intervention on [Joint](boundary-to-geometry.md), which generates the panels and stitch addresses itself. It does not receive a target layout, names or declarations. This planner has a training-derived slot vocabulary. Its scores cannot replace the paired 8B test.

## Drawing rule

For every panel of the original Joint proposal take the ordered occupancy mask with its predicted slot name. Among training panels with that key, rank designs by cosine similarity on the same frozen image representation used for [contact voting](contact-votes.md). Keep the nearest 16 or all if fewer. Work in the original ordered vertex frame and subtract each vertex centroid. Never retrieve a whole new stitch graph or change the curve commands. Form a weighted mean of the candidate coordinates and average that centered mean equally with the Free head's centered coordinates, then restore the Free centroid. Missing keys retain Free. Do not clip this generation step to a solver budget. Measure the movement and do not treat the intervention as a bounded repair.

For a sewn edge compare the local labels equal, ease on this side, ease on the other side, gather on this side and gather on the other side. Each mismatch between candidate and requested labels divides its weight by four. A self stitch labels both ends. Do not use the numerical amount in this score. Use training declarations only inside the bank.

* Free retains the original generator.
* Image uses the same 16 candidates with uniform weights.
* Operation weights them by the frozen Aligned commands.
* Mode uses the frozen training lookup instead of Aligned for weighting.
* Displaced uses Aligned with the neighbor ranking of the image 250 ranks away.

In all cases preserve the model's predicted stitch graph, placements and Aligned commands for any later execution. The input to the image-only control is identical except for hiding the command labels from the weighting step. This changes the coordinates before any seam projection. Evaluate independence from the image source and from the simpler lookup separately.

## Checks and next action

Check the representation on a loop, both orientations, translation, missing keys and identical commands. Exercise training on 128 designs twice before loading all 10,000. Seal eight blind development drawings twice before all 500. Retain every rejection. Then grade eight and all with the original independent shape and stitch assignment, cutting checks and transferred reference requests. Cross-check the original Free results. Report original matching, matched seams, panel IoU, stitch F1, cutting and complete clean transfers. Aggregate by all 500, 111 unfamiliar contours, 42 unfamiliar multigraphs and 14 unfamiliar external graphs. Count paired gains and losses. Compare the 10 mm rigid width exclusion on the 42 for each candidate. Do not use it as a proxy for operation accuracy.

Advance Operation to bounded projection only if it adds at least three complete transfers over Free, beats both Image and Mode on complete transfers, matches or beats Displaced, loses no more than two clean designs or two cutting passes versus Free and has no loss of mean IoU or stitch F1 relative to Free. Otherwise retain Free and check if weighting actually changes the drawings compared to the two same-image controls before crediting any change to explicit instructions. If the local operation labels give no discrimination, prioritize a more informative source of continuous shape supervision. No E1 changes.
