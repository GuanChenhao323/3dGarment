# Can correct counts recover the missing jacket layout?

A controlled diagnosis on the 16 [external sleeveless jackets](external-fronts.md#raw-header-audit). Keep the existing hash order and the original neutral prompt and front render. The two frozen adapters decode the same two batches of eight. Re-decode the free control in this precise order, since the original run mixed families in each batch. Record any changes from the earlier run.

1. **Free** uses the standard greedy grammar with no target information.
2. **Panels** forces the value 3 and its following separator in the initial panel count field. The model chooses the stitch count.
3. **Both** also forces the value 4 and following separator in the stitch count field.

The latter two interventions use reference information. Neither supplies coordinates, seam addresses, panel names or sewing rules. Preserve all raw outputs including grammar dead ends and truncations. Each group keeps all 16 attempts per adapter. The same cap of 8,192 includes the forced tokens. Read scores only after both arms have finished.

The primary diagnostic is complete stitch recovery under the original geometric matching of raw generated drawings. Also report exact unsigned cyclic graph, matching panel adjacency with multiplicities independent of panel names, count recovery, cut checks, IoU, stitch F1 and the optimistic bound across tied assignments. Recount the complete matches after the original equality, lookup and emitted projections. The external data provide no independent seam intent. No T2 claim is possible.

If correct counts do not recover panel adjacency, investigate the generator's allocation of stitch partners. If adjacency is present but the unsigned cyclic graph is absent, inspect boundary subdivision and stitch addresses. When both agree, separate placement and edge matching from decoding errors. Only an image-conditioned predictor can support a deployment claim. This retrospective test cannot establish generalization outside these 16 images.
